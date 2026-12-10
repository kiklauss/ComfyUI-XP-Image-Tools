from __future__ import annotations

from contextvars import ContextVar

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image


# Per-request metadata override; reset by worker.main even after failures.
OUTPUT_DPI = ContextVar("output_dpi", default=None)


def output_dpi(source_info):
    value = OUTPUT_DPI.get()
    return (value, value) if value is not None else source_info.get("dpi")


METADATA_VERSION = 1
SUPPORTED_CURVES = {"cosine", "smoothstep", "linear"}
SUPPORTED_RESTORE_STRATEGIES = {"smart", "eraser"}
SUPPORTED_PREPARE_MODES = {"all_sides", "right_down"}
DEFAULT_CONTEXT_PERCENT = 25.0
DEFAULT_FEATHER_RATIO = 0.16
_LARGE_PREPARE_THRESHOLD_PIXELS = 80_000_000
_MAX_PREPARE_PIXELS = 300_000_000


class PeriodicTTPError(RuntimeError):
    """Raised when an input cannot safely complete a Periodic TTP operation."""


def _round_int(value: float) -> int:
    return max(1, int(round(float(value))))


def _curve(values: np.ndarray, mode: str) -> np.ndarray:
    if mode == "linear":
        return values
    if mode == "smoothstep":
        return values * values * (3.0 - 2.0 * values)
    return 0.5 - 0.5 * np.cos(math.pi * values)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata_path(image_path: Path) -> Path:
    return image_path.with_suffix(image_path.suffix + ".ttp.json")


def _save_rgb(
    image: Image.Image,
    path: Path,
    source_info: Dict[str, Any],
    png_compress_level: int = 4,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    options: Dict[str, Any] = {}
    icc_profile = source_info.get("icc_profile")
    dpi = output_dpi(source_info)
    if icc_profile:
        options["icc_profile"] = icc_profile
    if dpi:
        options["dpi"] = dpi
    if suffix in {".jpg", ".jpeg"}:
        options.update({"quality": 95, "subsampling": 0})
    elif suffix == ".png":
        options["compress_level"] = int(png_compress_level)
    elif suffix in {".tif", ".tiff"}:
        options["compression"] = "tiff_lzw"
    image.save(path, **options)


def _save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = np.clip(np.rint(mask * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(mask_u8, mode="L").save(path, compress_level=4)


def _load_rgb(path: Path) -> Tuple[Image.Image, Dict[str, Any]]:
    if not path.is_file():
        raise PeriodicTTPError(f"找不到图像文件：{path}")
    try:
        with Image.open(path) as opened:
            info = {
                "icc_profile": opened.info.get("icc_profile"),
                "dpi": opened.info.get("dpi"),
            }
            image = opened.convert("RGB")
            image.load()
    except Exception as exc:
        raise PeriodicTTPError(f"无法读取图像：{path}") from exc
    return image, info


def _prepare_size_message(
    label: str,
    width: int,
    height: int,
) -> str:
    pixels = int(width) * int(height)
    return (
        f"{label}尺寸过大：{width} × {height}，"
        f"共{pixels / 100_000_000:.2f}亿像素；"
        f"铺开最大支持{_MAX_PREPARE_PIXELS / 100_000_000:.2f}亿像素。"
    )


def _load_prepare_rgb(path: Path) -> Tuple[Image.Image, Dict[str, Any]]:
    """Load a trusted local source under the plugin's explicit prepare cap."""
    if not path.is_file():
        raise PeriodicTTPError(f"找不到图像文件：{path}")
    previous_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as opened:
            width, height = map(int, opened.size)
            if width * height > _MAX_PREPARE_PIXELS:
                raise PeriodicTTPError(
                    _prepare_size_message("输入图片", width, height)
                )
            info = {
                "icc_profile": opened.info.get("icc_profile"),
                "dpi": opened.info.get("dpi"),
            }
            image = opened.convert("RGB")
            image.load()
    except Exception as exc:
        if isinstance(exc, PeriodicTTPError):
            raise
        raise PeriodicTTPError(f"无法读取图像：{path}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
    return image, info


def _periodic_context(
    array: np.ndarray,
    context_x: int,
    context_y: int,
    mode: str = "all_sides",
) -> np.ndarray:
    """Create periodic context for either symmetric or right/down expansion.

    ``all_sides`` keeps the legacy behaviour: the source sits in the centre and
    context is added on left/right/top/bottom.

    ``right_down`` anchors the original source at (0, 0) and appends only the
    wrapped right strip, bottom strip and bottom-right corner.  This mirrors the
    manual Photoshop workflow used for later auto-restore comparisons.
    """
    if mode not in SUPPORTED_PREPARE_MODES:
        raise PeriodicTTPError(f"不支持的铺开方式：{mode}")
    height, width = array.shape[:2]
    if mode == "right_down":
        y_index = np.arange(0, height + context_y, dtype=np.int64) % height
        x_index = np.arange(0, width + context_x, dtype=np.int64) % width
    else:
        y_index = np.arange(-context_y, height + context_y, dtype=np.int64) % height
        x_index = np.arange(-context_x, width + context_x, dtype=np.int64) % width
    return array[y_index[:, None], x_index[None, :], :]


def _paste_crop(
    destination: Image.Image,
    source: Image.Image,
    box: tuple[int, int, int, int],
    position: tuple[int, int],
) -> None:
    tile = source.crop(box)
    try:
        destination.paste(tile, position)
    finally:
        tile.close()


def _periodic_context_image(
    source: Image.Image,
    context_x: int,
    context_y: int,
    mode: str = "all_sides",
) -> Image.Image:
    """Expand RGB sources using the selected periodic context layout."""
    if mode not in SUPPORTED_PREPARE_MODES:
        raise PeriodicTTPError(f"不支持的铺开方式：{mode}")

    width, height = source.size
    if mode == "right_down":
        prepared_width = width + context_x
        prepared_height = height + context_y
    else:
        prepared_width = width + 2 * context_x
        prepared_height = height + 2 * context_y

    prepared_pixels = prepared_width * prepared_height
    if prepared_pixels > _MAX_PREPARE_PIXELS:
        raise PeriodicTTPError(
            _prepare_size_message(
                "铺开后图片",
                prepared_width,
                prepared_height,
            )
        )

    if prepared_pixels < _LARGE_PREPARE_THRESHOLD_PIXELS:
        source_array = np.asarray(source, dtype=np.uint8)
        expanded_array = _periodic_context(
            source_array,
            context_x,
            context_y,
            mode=mode,
        )
        return Image.fromarray(expanded_array, mode="RGB")

    expanded = Image.new("RGB", (prepared_width, prepared_height))
    if mode == "right_down":
        # Anchor the untouched source at the top-left.  Only the periodic strips
        # needed on the right and bottom are appended.
        expanded.paste(source, (0, 0))
        _paste_crop(
            expanded,
            source,
            (0, 0, context_x, height),
            (width, 0),
        )
        _paste_crop(
            expanded,
            source,
            (0, 0, width, context_y),
            (0, height),
        )
        _paste_crop(
            expanded,
            source,
            (0, 0, context_x, context_y),
            (width, height),
        )
        return expanded

    # Legacy symmetric mode: source remains centred with periodic context on
    # all four sides and all four corners.
    expanded.paste(source, (context_x, context_y))
    _paste_crop(
        expanded, source, (width - context_x, 0, width, height), (0, context_y)
    )
    _paste_crop(
        expanded, source, (0, 0, context_x, height), (context_x + width, context_y)
    )
    _paste_crop(
        expanded, source, (0, height - context_y, width, height), (context_x, 0)
    )
    _paste_crop(
        expanded, source, (0, 0, width, context_y), (context_x, context_y + height)
    )
    corners = (
        ((width - context_x, height - context_y, width, height), (0, 0)),
        ((0, height - context_y, context_x, height), (context_x + width, 0)),
        ((width - context_x, 0, width, context_y), (0, context_y + height)),
        ((0, 0, context_x, context_y), (context_x + width, context_y + height)),
    )
    for box, position in corners:
        _paste_crop(expanded, source, box, position)
    return expanded


def prepare_image(
    input_path: str | Path,
    output_path: str | Path,
    context_percent: float = 25.0,
) -> Dict[str, Any]:
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    source_path = Path(input_path).resolve()
    prepared_path = Path(output_path).resolve()
    context_percent = float(context_percent)
    if not 1.0 <= context_percent <= 45.0:
        raise PeriodicTTPError("周期上下文必须在 1% 到 45% 之间。")

    source, source_info = _load_prepare_rgb(source_path)
    width, height = source.size
    ratio = context_percent / 100.0
    context_x = max(1, int(round(width * ratio)))
    context_y = max(1, int(round(height * ratio)))
    expanded = _periodic_context_image(source, context_x, context_y)
    compression = 1 if expanded.width * expanded.height >= (
        _LARGE_PREPARE_THRESHOLD_PIXELS
    ) else 4
    _save_rgb(
        expanded,
        prepared_path,
        source_info,
        png_compress_level=compression,
    )

    metadata = {
        "version": METADATA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path),
        "source_sha256": _sha256(source_path),
        "source_width": width,
        "source_height": height,
        "source_context_x": context_x,
        "source_context_y": context_y,
        "prepared_path": str(prepared_path),
        "prepared_width": expanded.width,
        "prepared_height": expanded.height,
        "context_percent": context_percent,
        "color_mode": "RGB",
    }
    metadata_path = _metadata_path(prepared_path)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        **metadata,
        "metadata_path": str(metadata_path),
    }


def prepare_image_without_metadata(
    input_path: str | Path,
    output_path: str | Path,
    context_percent: float = DEFAULT_CONTEXT_PERCENT,
    prepare_mode: str = "all_sides",
) -> Dict[str, Any]:
    """Create periodic context without writing task metadata."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    source_path = Path(input_path).resolve()
    prepared_path = Path(output_path).resolve()
    context_percent = float(context_percent)
    if not 1.0 <= context_percent <= 45.0:
        raise PeriodicTTPError("周期上下文必须在 1% 到 45% 之间。")

    source, source_info = _load_prepare_rgb(source_path)
    width, height = source.size
    ratio = context_percent / 100.0
    context_x = max(1, int(round(width * ratio)))
    context_y = max(1, int(round(height * ratio)))
    expanded = _periodic_context_image(
        source, context_x, context_y, mode=prepare_mode
    )
    compression = 1 if expanded.width * expanded.height >= (
        _LARGE_PREPARE_THRESHOLD_PIXELS
    ) else 4
    _save_rgb(
        expanded,
        prepared_path,
        source_info,
        png_compress_level=compression,
    )

    return {
        "source_path": str(source_path),
        "prepared_path": str(prepared_path),
        "source_width": width,
        "source_height": height,
        "prepared_width": expanded.width,
        "prepared_height": expanded.height,
        "context_percent": context_percent,
        "prepare_mode": prepare_mode,
        "color_mode": "RGB",
    }


def prepare_image_for_target(
    input_path: str | Path,
    output_path: str | Path,
    target_width: int,
    target_height: int,
    model_width: int,
    model_height: int,
) -> Dict[str, Any]:
    """Expand context so a model output can crop directly to a target size."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    source_path = Path(input_path).resolve()
    prepared_path = Path(output_path).resolve()
    target_width = int(target_width)
    target_height = int(target_height)
    model_width = int(model_width)
    model_height = int(model_height)

    dimensions = {
        "最终宽度": target_width,
        "最终高度": target_height,
        "模型输出宽度": model_width,
        "模型输出高度": model_height,
    }
    for label, value in dimensions.items():
        if value <= 0:
            raise PeriodicTTPError(f"{label}必须大于 0。")
    if model_width <= target_width or model_height <= target_height:
        raise PeriodicTTPError(
            "模型输出尺寸必须在宽度和高度上都大于最终尺寸，"
            "才能保留回位上下文。"
        )

    context_ratio_x = (model_width / float(target_width) - 1.0) / 2.0
    context_ratio_y = (model_height / float(target_height) - 1.0) / 2.0
    if context_ratio_x > 0.45 or context_ratio_y > 0.45:
        raise PeriodicTTPError(
            "自动计算的单边铺开比例超过 45%。"
            "请提高最终尺寸或降低模型输出尺寸。"
        )

    source, source_info = _load_prepare_rgb(source_path)
    width, height = source.size
    context_x = max(1, int(round(width * context_ratio_x)))
    context_y = max(1, int(round(height * context_ratio_y)))
    expanded = _periodic_context_image(source, context_x, context_y)
    compression = 1 if expanded.width * expanded.height >= (
        _LARGE_PREPARE_THRESHOLD_PIXELS
    ) else 4
    _save_rgb(
        expanded,
        prepared_path,
        source_info,
        png_compress_level=compression,
    )

    projected_width = model_width * width / float(expanded.width)
    projected_height = model_height * height / float(expanded.height)
    return {
        "source_path": str(source_path),
        "prepared_path": str(prepared_path),
        "source_width": width,
        "source_height": height,
        "prepared_width": expanded.width,
        "prepared_height": expanded.height,
        "target_width": target_width,
        "target_height": target_height,
        "model_width": model_width,
        "model_height": model_height,
        "context_x": context_x,
        "context_y": context_y,
        "context_percent_x": round(context_ratio_x * 100.0, 4),
        "context_percent_y": round(context_ratio_y * 100.0, 4),
        "projected_target_width": round(projected_width, 4),
        "projected_target_height": round(projected_height, 4),
        "color_mode": "RGB",
    }


def _load_metadata(path: str | Path) -> Dict[str, Any]:
    metadata_path = Path(path).resolve()
    if not metadata_path.is_file():
        raise PeriodicTTPError(f"找不到 TTP 元数据：{metadata_path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PeriodicTTPError(f"无法解析 TTP 元数据：{metadata_path}") from exc

    required = {
        "version",
        "source_width",
        "source_height",
        "source_context_x",
        "source_context_y",
        "prepared_width",
        "prepared_height",
    }
    missing = sorted(required.difference(metadata))
    if missing:
        raise PeriodicTTPError("TTP 元数据缺少字段：" + ", ".join(missing))
    if int(metadata["version"]) != METADATA_VERSION:
        raise PeriodicTTPError(
            f"不支持的 TTP 元数据版本：{metadata['version']}"
        )
    return metadata


def inspect_processed_image(
    processed_path: str | Path,
    metadata_path: str | Path,
) -> Dict[str, Any]:
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    metadata = _load_metadata(metadata_path)
    processed, _ = _load_rgb(Path(processed_path).resolve())
    scale_x = processed.width / float(metadata["prepared_width"])
    scale_y = processed.height / float(metadata["prepared_height"])
    delta = abs(scale_x - scale_y)
    suggested = (scale_x + scale_y) / 2.0
    return {
        "processed_width": processed.width,
        "processed_height": processed.height,
        "scale_x": round(scale_x, 6),
        "scale_y": round(scale_y, 6),
        "suggested_scale": round(suggested, 6),
        "uniform_scale": delta <= max(0.002, suggested * 0.002),
    }


def _transition_weight(length: int, padding: int, mode: str) -> np.ndarray:
    x = np.arange(length, dtype=np.float32) + 0.5
    midpoint = length / 2.0
    if padding <= 0:
        return (x >= midpoint).astype(np.float32)
    blend = max(1, min(int(padding), length))
    start = midpoint - blend / 2.0
    values = np.clip((x - start) / float(blend), 0.0, 1.0)
    return _curve(values, mode).astype(np.float32)


def _edge_alphas(overlap: int, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    values = np.linspace(0.0, 1.0, max(1, overlap), dtype=np.float32)
    shaped = _curve(values, mode).astype(np.float32)
    return 1.0 - shaped, shaped


def _periodic_horizontal_classic(
    image: np.ndarray,
    x0: int,
    target_width: int,
    overlap: int,
    curve: str,
) -> np.ndarray:
    center = image[:, x0 : x0 + target_width, :].copy()
    overlap = min(
        int(overlap),
        x0,
        image.shape[1] - (x0 + target_width),
        target_width // 2,
    )
    if overlap <= 0:
        return center

    left_context = image[:, x0 - overlap : x0, :]
    right_context = image[:, x0 + target_width : x0 + target_width + overlap, :]
    seam_from_left = np.concatenate(
        [left_context, center[:, :overlap, :]],
        axis=1,
    )
    seam_from_right = np.concatenate(
        [center[:, -overlap:, :], right_context],
        axis=1,
    )
    transition = _transition_weight(2 * overlap, overlap, curve)[None, :, None]
    seam = seam_from_right * (1.0 - transition) + seam_from_left * transition
    repaired_right = seam[:, :overlap, :]
    repaired_left = seam[:, overlap:, :]
    left_alpha, right_alpha = _edge_alphas(overlap, curve)
    left_alpha = left_alpha[None, :, None]
    right_alpha = right_alpha[None, :, None]
    center[:, :overlap, :] = (
        center[:, :overlap, :] * (1.0 - left_alpha)
        + repaired_left * left_alpha
    )
    center[:, -overlap:, :] = (
        center[:, -overlap:, :] * (1.0 - right_alpha)
        + repaired_right * right_alpha
    )
    return center


def _periodic_vertical_classic(
    image: np.ndarray,
    y0: int,
    target_height: int,
    overlap: int,
    curve: str,
) -> np.ndarray:
    center = image[y0 : y0 + target_height, :, :].copy()
    overlap = min(
        int(overlap),
        y0,
        image.shape[0] - (y0 + target_height),
        target_height // 2,
    )
    if overlap <= 0:
        return center

    top_context = image[y0 - overlap : y0, :, :]
    bottom_context = image[y0 + target_height : y0 + target_height + overlap, :, :]
    seam_from_top = np.concatenate(
        [top_context, center[:overlap, :, :]],
        axis=0,
    )
    seam_from_bottom = np.concatenate(
        [center[-overlap:, :, :], bottom_context],
        axis=0,
    )
    transition = _transition_weight(2 * overlap, overlap, curve)[:, None, None]
    seam = seam_from_bottom * (1.0 - transition) + seam_from_top * transition
    repaired_bottom = seam[:overlap, :, :]
    repaired_top = seam[overlap:, :, :]
    top_alpha, bottom_alpha = _edge_alphas(overlap, curve)
    top_alpha = top_alpha[:, None, None]
    bottom_alpha = bottom_alpha[:, None, None]
    center[:overlap, :, :] = (
        center[:overlap, :, :] * (1.0 - top_alpha)
        + repaired_top * top_alpha
    )
    center[-overlap:, :, :] = (
        center[-overlap:, :, :] * (1.0 - bottom_alpha)
        + repaired_bottom * bottom_alpha
    )
    return center


def _phase_offset(
    first: np.ndarray,
    second: np.ndarray,
    max_side: int = 512,
) -> Tuple[int, int, float]:
    """Estimate global translation and confidence on downsampled edge maps."""
    height, width = first.shape[:2]
    step_y = max(1, int(np.ceil(height / float(max_side))))
    step_x = max(1, int(np.ceil(width / float(max_side))))
    weights = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
    first_gray = np.tensordot(
        first[::step_y, ::step_x, :3],
        weights,
        axes=([2], [0]),
    )
    second_gray = np.tensordot(
        second[::step_y, ::step_x, :3],
        weights,
        axes=([2], [0]),
    )
    first_edge = np.hypot(
        np.gradient(first_gray, axis=0),
        np.gradient(first_gray, axis=1),
    )
    second_edge = np.hypot(
        np.gradient(second_gray, axis=0),
        np.gradient(second_gray, axis=1),
    )
    window = (
        np.hanning(first_edge.shape[0])[:, None]
        * np.hanning(first_edge.shape[1])[None, :]
    ).astype(np.float32)
    first_edge = (first_edge - first_edge.mean()) * window
    second_edge = (second_edge - second_edge.mean()) * window
    first_fft = np.fft.rfft2(first_edge)
    second_fft = np.fft.rfft2(second_edge)
    cross_power = first_fft * np.conj(second_fft)
    cross_power /= np.maximum(np.abs(cross_power), 1e-8)
    correlation = np.fft.irfft2(
        cross_power,
        s=first_edge.shape,
    )
    peak_index = np.unravel_index(
        int(np.argmax(correlation)),
        correlation.shape,
    )
    shift_y, shift_x = int(peak_index[0]), int(peak_index[1])
    if shift_y > correlation.shape[0] // 2:
        shift_y -= correlation.shape[0]
    if shift_x > correlation.shape[1] // 2:
        shift_x -= correlation.shape[1]
    flattened = correlation.ravel()
    peak = float(flattened.max())
    if flattened.size > 1:
        second_peak = float(np.partition(flattened, -2)[-2])
    else:
        second_peak = 0.0
    confidence = peak / max(second_peak, 1e-8)
    return (
        shift_y * step_y,
        shift_x * step_x,
        confidence,
    )


def _integer_difference_offset(
    first: np.ndarray,
    second: np.ndarray,
    max_shift: int = 32,
    max_side: int = 384,
) -> Tuple[int, int, float]:
    """Refine an integer translation by minimizing Difference-mode energy."""
    height, width = first.shape[:2]
    step_y = max(1, int(np.ceil(height / float(max_side))))
    step_x = max(1, int(np.ceil(width / float(max_side))))
    weights = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
    first_luma = np.tensordot(
        first[::step_y, ::step_x, :3],
        weights,
        axes=([2], [0]),
    )
    second_luma = np.tensordot(
        second[::step_y, ::step_x, :3],
        weights,
        axes=([2], [0]),
    )
    first_edge = np.hypot(
        np.gradient(first_luma, axis=0),
        np.gradient(first_luma, axis=1),
    )
    second_edge = np.hypot(
        np.gradient(second_luma, axis=0),
        np.gradient(second_luma, axis=1),
    )
    phase_y, phase_x, _ = _phase_offset(first, second, max_side=max_side)
    base_y = int(round(phase_y / float(step_y)))
    base_x = int(round(phase_x / float(step_x)))
    limit_y = max(1, int(round(max_shift / float(step_y))))
    limit_x = max(1, int(round(max_shift / float(step_x))))
    base_y = int(np.clip(base_y, -limit_y, limit_y))
    base_x = int(np.clip(base_x, -limit_x, limit_x))

    best_y = base_y
    best_x = base_x
    best_score = float("inf")
    for shift_y in range(
        max(-limit_y, base_y - 4),
        min(limit_y, base_y + 4) + 1,
    ):
        for shift_x in range(
            max(-limit_x, base_x - 4),
            min(limit_x, base_x + 4) + 1,
        ):
            first_y0 = max(0, shift_y)
            first_y1 = min(first_luma.shape[0], first_luma.shape[0] + shift_y)
            second_y0 = max(0, -shift_y)
            second_y1 = min(
                second_luma.shape[0],
                second_luma.shape[0] - shift_y,
            )
            first_x0 = max(0, shift_x)
            first_x1 = min(first_luma.shape[1], first_luma.shape[1] + shift_x)
            second_x0 = max(0, -shift_x)
            second_x1 = min(
                second_luma.shape[1],
                second_luma.shape[1] - shift_x,
            )
            if first_y1 - first_y0 < 8 or first_x1 - first_x0 < 8:
                continue
            luma_error = np.mean(
                np.abs(
                    first_luma[first_y0:first_y1, first_x0:first_x1]
                    - second_luma[
                        second_y0:second_y1,
                        second_x0:second_x1,
                    ]
                ),
                dtype=np.float32,
            )
            edge_error = np.mean(
                np.abs(
                    first_edge[first_y0:first_y1, first_x0:first_x1]
                    - second_edge[
                        second_y0:second_y1,
                        second_x0:second_x1,
                    ]
                ),
                dtype=np.float32,
            )
            score = float(0.25 * luma_error + 0.75 * edge_error)
            if score < best_score:
                best_score = score
                best_y = shift_y
                best_x = shift_x
    return best_y * step_y, best_x * step_x, best_score


def _minimum_error_seam(
    first: np.ndarray,
    second: np.ndarray,
    center: int,
    max_deviation: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find a vertically continuous, minimum-error seam near the center."""
    start = max(1, int(center) - int(max_deviation))
    stop = min(
        first.shape[1] - 1,
        int(center) + int(max_deviation) + 1,
    )
    if stop - start < 3:
        raise PeriodicTTPError("智能接缝搜索区域不足。")

    first_band = first[:, start:stop, :3]
    second_band = second[:, start:stop, :3]
    color_error = np.mean(
        np.abs(first_band - second_band),
        axis=2,
        dtype=np.float32,
    )
    weights = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
    first_luma = np.tensordot(
        first_band,
        weights,
        axes=([2], [0]),
    )
    second_luma = np.tensordot(
        second_band,
        weights,
        axes=([2], [0]),
    )
    first_dx = np.abs(
        np.diff(first_luma, axis=1, prepend=first_luma[:, :1])
    )
    second_dx = np.abs(
        np.diff(second_luma, axis=1, prepend=second_luma[:, :1])
    )
    first_dy = np.abs(
        np.diff(first_luma, axis=0, prepend=first_luma[:1, :])
    )
    second_dy = np.abs(
        np.diff(second_luma, axis=0, prepend=second_luma[:1, :])
    )
    cost = color_error + 0.35 * (
        np.abs(first_dx - second_dx)
        + np.abs(first_dy - second_dy)
    )
    cost = (
        np.roll(cost, 1, axis=1)
        + 2.0 * cost
        + np.roll(cost, -1, axis=1)
    ) / 4.0
    positions = np.arange(start, stop, dtype=np.float32)
    cost += (
        np.abs(positions - float(center))
        / max(1.0, float(max_deviation))
    )[None, :] * 0.25
    cost[:, 0] += 1000.0
    cost[:, -1] += 1000.0

    height, width = cost.shape
    accumulated = cost[0].copy()
    backtrack = np.zeros((height, width), dtype=np.int8)
    infinity = np.float32(1e20)
    for row in range(1, height):
        previous_left = np.concatenate(
            (np.asarray((infinity,), dtype=np.float32), accumulated[:-1])
        )
        previous_right = np.concatenate(
            (accumulated[1:], np.asarray((infinity,), dtype=np.float32))
        )
        candidates = np.stack(
            (previous_left, accumulated, previous_right),
            axis=0,
        )
        choice = np.argmin(candidates, axis=0)
        accumulated = cost[row] + np.take_along_axis(
            candidates,
            choice[None, :],
            axis=0,
        )[0]
        backtrack[row] = choice.astype(np.int8) - 1

    path = np.empty(height, dtype=np.int32)
    path[-1] = int(np.argmin(accumulated))
    for row in range(height - 1, 0, -1):
        path[row - 1] = (
            path[row] + int(backtrack[row, path[row]])
        )
    seam_error = cost[np.arange(height), path]
    return path + start, seam_error


def _seam_composite(
    first: np.ndarray,
    second: np.ndarray,
    seam: np.ndarray,
    seam_error: np.ndarray,
    phase_shift: Tuple[int, int, float],
    curve: str,
) -> np.ndarray:
    """Blend only in a narrow, adaptive band around the selected seam."""
    shift_y, shift_x, phase_confidence = phase_shift
    detected_offset = (
        np.hypot(float(shift_x), float(shift_y))
        if phase_confidence >= 1.25
        else 0.0
    )
    feather = 24.0 / (
        1.0
        + seam_error.astype(np.float32) / 6.0
        + detected_offset / 4.0
    )
    feather = np.clip(np.rint(feather), 4.0, 24.0)
    positions = np.arange(first.shape[1], dtype=np.float32)[None, :]
    values = (
        positions
        - (seam[:, None].astype(np.float32) - feather[:, None])
    ) / np.maximum(2.0 * feather[:, None], 1.0)
    transition = _curve(
        np.clip(values, 0.0, 1.0),
        curve,
    )[:, :, None]
    return first * (1.0 - transition) + second * transition


def _eraser_difference_seam(
    first: np.ndarray,
    second: np.ndarray,
    center: int,
    max_deviation: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find a curved soft-eraser path using edge-weighted difference."""
    start = max(1, int(center) - int(max_deviation))
    stop = min(
        first.shape[1] - 1,
        int(center) + int(max_deviation) + 1,
    )
    if stop - start < 3:
        raise PeriodicTTPError("橡皮擦接缝搜索区域不足。")

    first_band = first[:, start:stop, :3]
    second_band = second[:, start:stop, :3]
    weights = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
    first_luma = np.tensordot(first_band, weights, axes=([2], [0]))
    second_luma = np.tensordot(second_band, weights, axes=([2], [0]))
    first_dx = np.gradient(first_luma, axis=1)
    first_dy = np.gradient(first_luma, axis=0)
    second_dx = np.gradient(second_luma, axis=1)
    second_dy = np.gradient(second_luma, axis=0)
    first_edge = np.hypot(first_dx, first_dy)
    second_edge = np.hypot(second_dx, second_dy)

    color_difference = np.mean(
        np.abs(first_band - second_band),
        axis=2,
        dtype=np.float32,
    ) / 255.0
    luma_difference = np.abs(first_luma - second_luma) / 255.0
    edge_difference = (
        np.abs(first_dx - second_dx)
        + np.abs(first_dy - second_dy)
    ) / 510.0
    edge_protection = np.maximum(first_edge, second_edge) / 255.0

    # This mirrors Photoshop Difference: matching pixels approach black.
    # Edge mismatch dominates; strong contours are additionally avoided so
    # the eraser path prefers quiet background whenever one is available.
    cost = (
        0.10 * color_difference
        + 0.20 * luma_difference
        + 0.70 * edge_difference
        + 0.45 * edge_protection
    )
    cost = (
        np.roll(cost, 1, axis=1)
        + 2.0 * cost
        + np.roll(cost, -1, axis=1)
    ) / 4.0
    positions = np.arange(start, stop, dtype=np.float32)
    cost += (
        np.abs(positions - float(center))
        / max(1.0, float(max_deviation))
    )[None, :] * 0.04
    cost[:, 0] += 1000.0
    cost[:, -1] += 1000.0

    height, width = cost.shape
    accumulated = cost[0].copy()
    backtrack = np.zeros((height, width), dtype=np.int8)
    infinity = np.float32(1e20)
    for row in range(1, height):
        candidates = []
        for delta in (-2, -1, 0, 1, 2):
            shifted = np.full(width, infinity, dtype=np.float32)
            if delta < 0:
                shifted[-delta:] = accumulated[:delta]
            elif delta > 0:
                shifted[:-delta] = accumulated[delta:]
            else:
                shifted[:] = accumulated
            candidates.append(shifted)
        choices = np.stack(candidates, axis=0)
        choice = np.argmin(choices, axis=0)
        accumulated = cost[row] + np.take_along_axis(
            choices,
            choice[None, :],
            axis=0,
        )[0]
        backtrack[row] = choice.astype(np.int8) - 2

    path = np.empty(height, dtype=np.int32)
    path[-1] = int(np.argmin(accumulated))
    for row in range(height - 1, 0, -1):
        path[row - 1] = int(
            np.clip(
                path[row] + int(backtrack[row, path[row]]),
                0,
                width - 1,
            )
        )
    seam_error = cost[np.arange(height), path]
    return path + start, seam_error


def _eraser_composite(
    first: np.ndarray,
    second: np.ndarray,
    seam: np.ndarray,
    seam_error: np.ndarray,
    curve: str,
) -> np.ndarray:
    """Composite two copies like a soft eraser, without geometric warping."""
    alpha = _eraser_alpha(first, second, seam, seam_error, curve)
    return first * (1.0 - alpha) + second * alpha


def _eraser_alpha(
    first: np.ndarray,
    second: np.ndarray,
    seam: np.ndarray,
    seam_error: np.ndarray,
    curve: str,
) -> np.ndarray:
    """Build the editable soft-eraser alpha used by the composite."""
    weights = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
    first_luma = np.tensordot(first[:, :, :3], weights, axes=([2], [0]))
    second_luma = np.tensordot(second[:, :, :3], weights, axes=([2], [0]))
    edge = np.maximum(
        np.hypot(
            np.gradient(first_luma, axis=0),
            np.gradient(first_luma, axis=1),
        ),
        np.hypot(
            np.gradient(second_luma, axis=0),
            np.gradient(second_luma, axis=1),
        ),
    )
    rows = np.arange(first.shape[0], dtype=np.int32)
    seam_edge = edge[
        rows,
        np.clip(seam, 0, first.shape[1] - 1),
    ]
    feather = 8.0 / (
        1.0
        + seam_edge.astype(np.float32) / 18.0
        + seam_error.astype(np.float32) * 3.0
    )
    feather = np.clip(np.rint(feather), 1.0, 8.0)
    positions = np.arange(first.shape[1], dtype=np.float32)[None, :]
    values = (
        positions
        - (seam[:, None].astype(np.float32) - feather[:, None])
    ) / np.maximum(2.0 * feather[:, None], 1.0)
    return _curve(np.clip(values, 0.0, 1.0), curve)[:, :, None]


def _periodic_horizontal(
    image: np.ndarray,
    x0: int,
    target_width: int,
    overlap: int,
    curve: str,
) -> np.ndarray:
    center = image[:, x0 : x0 + target_width, :].copy()
    overlap = min(
        int(overlap),
        x0,
        image.shape[1] - (x0 + target_width),
        target_width // 2,
    )
    if overlap <= 0:
        return center

    left_context = image[:, x0 - overlap : x0, :]
    right_context = image[
        :,
        x0 + target_width : x0 + target_width + overlap,
        :,
    ]
    seam_from_right = np.concatenate(
        (center[:, -overlap:, :], right_context),
        axis=1,
    )
    seam_from_left = np.concatenate(
        (left_context, center[:, :overlap, :]),
        axis=1,
    )

    try:
        phase_shift = _phase_offset(
            seam_from_right,
            seam_from_left,
        )
        deviation = min(
            256,
            max(24, overlap // 2),
            max(24, overlap - 2),
        )
        seam, seam_error = _minimum_error_seam(
            seam_from_right,
            seam_from_left,
            overlap,
            deviation,
        )
        repaired = _seam_composite(
            seam_from_right,
            seam_from_left,
            seam,
            seam_error,
            phase_shift,
            curve,
        )
        center[:, :overlap, :] = repaired[:, overlap:, :]
        center[:, -overlap:, :] = repaired[:, :overlap, :]
        return center
    except Exception:
        return _periodic_horizontal_classic(
            image,
            x0,
            target_width,
            overlap,
            curve,
        )


def _periodic_vertical(
    image: np.ndarray,
    y0: int,
    target_height: int,
    overlap: int,
    curve: str,
) -> np.ndarray:
    transposed = np.transpose(image, (1, 0, 2))
    repaired = _periodic_horizontal(
        transposed,
        y0,
        target_height,
        overlap,
        curve,
    )
    return np.transpose(repaired, (1, 0, 2))


def _periodic_horizontal_eraser(
    image: np.ndarray,
    x0: int,
    target_width: int,
    overlap: int,
    curve: str,
) -> np.ndarray:
    return _periodic_horizontal_eraser_components(
        image,
        x0,
        target_width,
        overlap,
        curve,
    )[0]


def _periodic_horizontal_eraser_components(
    image: np.ndarray,
    x0: int,
    target_width: int,
    overlap: int,
    curve: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return composite, editable overlay pixels, and a real alpha mask."""
    center = image[:, x0 : x0 + target_width, :].copy()
    overlay_image = center.copy()
    overlay_mask = np.zeros(center.shape[:2], dtype=np.float32)
    overlap = min(
        int(overlap),
        x0,
        image.shape[1] - (x0 + target_width),
        target_width // 2,
    )
    if overlap <= 0:
        return center, overlay_image, overlay_mask

    left_context = image[:, x0 - overlap : x0, :]
    right_context = image[
        :,
        x0 + target_width : x0 + target_width + overlap,
        :,
    ]
    seam_from_right = np.concatenate(
        (center[:, -overlap:, :], right_context),
        axis=1,
    )
    seam_from_left = np.concatenate(
        (left_context, center[:, :overlap, :]),
        axis=1,
    )
    try:
        _, alignment_x, _ = _integer_difference_offset(
            seam_from_right,
            seam_from_left,
        )
        deviation = min(
            384,
            max(32, overlap - 2),
        )
        aligned_center = int(
            np.clip(
                overlap + int(round(alignment_x / 2.0)),
                2,
                2 * overlap - 3,
            )
        )
        seam, seam_error = _eraser_difference_seam(
            seam_from_right,
            seam_from_left,
            aligned_center,
            deviation,
        )
        alpha = _eraser_alpha(
            seam_from_right,
            seam_from_left,
            seam,
            seam_error,
            curve,
        )
        repaired = (
            seam_from_right * (1.0 - alpha)
            + seam_from_left * alpha
        )
        center[:, :overlap, :] = repaired[:, overlap:, :]
        center[:, -overlap:, :] = repaired[:, :overlap, :]
        overlay_image[:, :overlap, :] = seam_from_right[:, overlap:, :]
        overlay_mask[:, :overlap] = 1.0 - alpha[:, overlap:, 0]
        overlay_image[:, -overlap:, :] = seam_from_left[:, :overlap, :]
        overlay_mask[:, -overlap:] = alpha[:, :overlap, 0]
        return center, overlay_image, overlay_mask
    except Exception:
        fallback = _periodic_horizontal(
            image,
            x0,
            target_width,
            overlap,
            curve,
        )
        overlay_image[:, :overlap, :] = fallback[:, :overlap, :]
        overlay_image[:, -overlap:, :] = fallback[:, -overlap:, :]
        overlay_mask[:, :overlap] = 1.0
        overlay_mask[:, -overlap:] = 1.0
        return fallback, overlay_image, overlay_mask


def _periodic_vertical_eraser(
    image: np.ndarray,
    y0: int,
    target_height: int,
    overlap: int,
    curve: str,
) -> np.ndarray:
    transposed = np.transpose(image, (1, 0, 2))
    repaired = _periodic_horizontal_eraser(
        transposed,
        y0,
        target_height,
        overlap,
        curve,
    )
    return np.transpose(repaired, (1, 0, 2))


def _periodic_vertical_eraser_components(
    image: np.ndarray,
    y0: int,
    target_height: int,
    overlap: int,
    curve: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    transposed = np.transpose(image, (1, 0, 2))
    composite, overlay, mask = _periodic_horizontal_eraser_components(
        transposed,
        y0,
        target_height,
        overlap,
        curve,
    )
    return (
        np.transpose(composite, (1, 0, 2)),
        np.transpose(overlay, (1, 0, 2)),
        np.transpose(mask, (1, 0)),
    )


def _restore_axes(
    image: np.ndarray,
    context_x: int,
    context_y: int,
    target_width: int,
    target_height: int,
    blend_x: int,
    blend_y: int,
    curve: str,
    strategy: str,
) -> np.ndarray:
    if strategy not in SUPPORTED_RESTORE_STRATEGIES:
        raise PeriodicTTPError("回位方式必须是 smart 或 eraser。")
    horizontal_restore = (
        _periodic_horizontal_eraser
        if strategy == "eraser"
        else _periodic_horizontal
    )
    vertical_restore = (
        _periodic_vertical_eraser
        if strategy == "eraser"
        else _periodic_vertical
    )
    horizontal = horizontal_restore(
        image,
        context_x,
        target_width,
        blend_x,
        curve,
    )
    return vertical_restore(
        horizontal,
        context_y,
        target_height,
        blend_y,
        curve,
    )


def _preview_2x2(image: Image.Image, max_side: int) -> Image.Image:
    preview = Image.new("RGB", (image.width * 2, image.height * 2))
    preview.paste(image, (0, 0))
    preview.paste(image, (image.width, 0))
    preview.paste(image, (0, image.height))
    preview.paste(image, (image.width, image.height))
    longest = max(preview.size)
    if longest <= max_side:
        return preview
    scale = max_side / float(longest)
    size = (
        max(1, int(round(preview.width * scale))),
        max(1, int(round(preview.height * scale))),
    )
    return preview.resize(size, Image.Resampling.BILINEAR)


def restore_image(
    processed_path: str | Path,
    metadata_path: str | Path,
    output_path: str | Path,
    scale_factor: float,
    boundary_feather: int = 256,
    curve: str = "cosine",
    preview_path: str | Path | None = None,
    preview_max_side: int = 2048,
    dimension_tolerance: int = 2,
    strategy: str = "smart",
) -> Dict[str, Any]:
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    if curve not in SUPPORTED_CURVES:
        raise PeriodicTTPError(
            "回位曲线必须是 cosine、smoothstep 或 linear。"
        )
    scale_factor = float(scale_factor)
    if not 1.0 <= scale_factor <= 16.0:
        raise PeriodicTTPError("放大倍数必须在 1 到 16 之间。")
    if int(boundary_feather) < 0:
        raise PeriodicTTPError("边界羽化不能小于 0。")

    metadata = _load_metadata(metadata_path)
    processed_file = Path(processed_path).resolve()
    output_file = Path(output_path).resolve()
    processed, processed_info = _load_rgb(processed_file)

    expected_width = _round_int(metadata["prepared_width"] * scale_factor)
    expected_height = _round_int(metadata["prepared_height"] * scale_factor)
    width_error = abs(processed.width - expected_width)
    height_error = abs(processed.height - expected_height)
    if width_error > dimension_tolerance or height_error > dimension_tolerance:
        detected_x = processed.width / float(metadata["prepared_width"])
        detected_y = processed.height / float(metadata["prepared_height"])
        raise PeriodicTTPError(
            "处理后尺寸与填写倍数不匹配。"
            f" 预期约 {expected_width}×{expected_height}px，"
            f"实际 {processed.width}×{processed.height}px，"
            f"检测倍率 {detected_x:.4f}×{detected_y:.4f}。"
        )

    target_width = _round_int(metadata["source_width"] * scale_factor)
    target_height = _round_int(metadata["source_height"] * scale_factor)
    context_x = _round_int(metadata["source_context_x"] * scale_factor)
    context_y = _round_int(metadata["source_context_y"] * scale_factor)

    if context_x + target_width > processed.width:
        context_x = max(0, (processed.width - target_width) // 2)
    if context_y + target_height > processed.height:
        context_y = max(0, (processed.height - target_height) // 2)
    if target_width > processed.width or target_height > processed.height:
        raise PeriodicTTPError("处理后图像小于目标裁回尺寸。")

    processed_array = np.asarray(processed, dtype=np.float32)
    blend_x = min(
        int(boundary_feather),
        context_x,
        target_width // 2,
    )
    blend_y = min(
        int(boundary_feather),
        context_y,
        target_height // 2,
    )
    seamless = _restore_axes(
        processed_array,
        context_x,
        context_y,
        target_width,
        target_height,
        blend_x,
        blend_y,
        curve,
        strategy,
    )
    seamless_u8 = np.clip(np.rint(seamless), 0, 255).astype(np.uint8)
    output = Image.fromarray(seamless_u8, mode="RGB")
    _save_rgb(output, output_file, processed_info)

    if preview_path is None:
        preview_file = output_file.with_name(
            output_file.stem + "_preview_2x2.png"
        )
    else:
        preview_file = Path(preview_path).resolve()
    preview = _preview_2x2(output, int(preview_max_side))
    _save_rgb(preview, preview_file, processed_info)

    result_metadata = {
        "version": METADATA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "processed_path": str(processed_file),
        "source_metadata_path": str(Path(metadata_path).resolve()),
        "output_path": str(output_file),
        "preview_path": str(preview_file),
        "output_width": output.width,
        "output_height": output.height,
        "scale_factor": scale_factor,
        "boundary_feather": int(boundary_feather),
        "restore_strategy": strategy,
        "smart_restore": strategy == "smart",
        "adaptive_feather_min": 1 if strategy == "eraser" else 4,
        "adaptive_feather_max": 8 if strategy == "eraser" else 24,
        "curve": curve,
    }
    result_metadata_path = _metadata_path(output_file)
    result_metadata_path.write_text(
        json.dumps(result_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        **result_metadata,
        "metadata_path": str(result_metadata_path),
    }


def restore_image_by_ratio(
    processed_path: str | Path,
    output_path: str | Path,
    context_percent: float = DEFAULT_CONTEXT_PERCENT,
    feather_ratio: float = DEFAULT_FEATHER_RATIO,
    curve: str = "cosine",
    strategy: str = "smart",
) -> Dict[str, Any]:
    """Crop and restore a periodically expanded image using only its ratio."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    if curve not in SUPPORTED_CURVES:
        raise PeriodicTTPError(
            "回位曲线必须是 cosine、smoothstep 或 linear。"
        )
    context_percent = float(context_percent)
    if not 1.0 <= context_percent <= 45.0:
        raise PeriodicTTPError("周期上下文必须在 1% 到 45% 之间。")
    feather_ratio = float(feather_ratio)
    if not 0.0 <= feather_ratio <= 0.5:
        raise PeriodicTTPError("自动羽化比例必须在 0 到 0.5 之间。")

    processed_file = Path(processed_path).resolve()
    output_file = Path(output_path).resolve()
    processed, processed_info = _load_rgb(processed_file)

    expanded_ratio = 1.0 + 2.0 * (context_percent / 100.0)
    target_width = max(1, int(round(processed.width / expanded_ratio)))
    target_height = max(1, int(round(processed.height / expanded_ratio)))
    context_x = max(0, (processed.width - target_width) // 2)
    context_y = max(0, (processed.height - target_height) // 2)

    if context_x <= 0 or context_y <= 0:
        raise PeriodicTTPError("当前图像尺寸不足以按固定比例执行回位裁切。")

    blend_x = min(
        context_x,
        max(1, int(round(target_width * feather_ratio))),
        target_width // 2,
    )
    blend_y = min(
        context_y,
        max(1, int(round(target_height * feather_ratio))),
        target_height // 2,
    )

    processed_array = np.asarray(processed, dtype=np.float32)
    seamless = _restore_axes(
        processed_array,
        context_x,
        context_y,
        target_width,
        target_height,
        blend_x,
        blend_y,
        curve,
        strategy,
    )
    seamless_u8 = np.clip(np.rint(seamless), 0, 255).astype(np.uint8)
    output = Image.fromarray(seamless_u8, mode="RGB")
    _save_rgb(output, output_file, processed_info)

    return {
        "processed_path": str(processed_file),
        "output_path": str(output_file),
        "processed_width": processed.width,
        "processed_height": processed.height,
        "output_width": output.width,
        "output_height": output.height,
        "context_percent": context_percent,
        "crop_ratio": round(1.0 / expanded_ratio, 8),
        "boundary_feather_x": blend_x,
        "boundary_feather_y": blend_y,
        "restore_strategy": strategy,
        "smart_restore": strategy == "smart",
        "adaptive_feather_min": 1 if strategy == "eraser" else 4,
        "adaptive_feather_max": 8 if strategy == "eraser" else 24,
        "curve": curve,
    }


def restore_image_layered_by_ratio(
    processed_path: str | Path,
    output_directory: str | Path,
    context_percent: float = DEFAULT_CONTEXT_PERCENT,
    feather_ratio: float = DEFAULT_FEATHER_RATIO,
    curve: str = "cosine",
) -> Dict[str, Any]:
    """Create editable base/overlay/mask assets for Photoshop layers."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    if curve not in SUPPORTED_CURVES:
        raise PeriodicTTPError(
            "回位曲线必须是 cosine、smoothstep 或 linear。"
        )
    context_percent = float(context_percent)
    if not 1.0 <= context_percent <= 45.0:
        raise PeriodicTTPError("周期上下文必须在 1% 到 45% 之间。")
    feather_ratio = float(feather_ratio)
    if not 0.0 <= feather_ratio <= 0.5:
        raise PeriodicTTPError("自动羽化比例必须在 0 到 0.5 之间。")

    processed_file = Path(processed_path).resolve()
    output_dir = Path(output_directory).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    processed, processed_info = _load_rgb(processed_file)

    expanded_ratio = 1.0 + 2.0 * (context_percent / 100.0)
    target_width = max(1, int(round(processed.width / expanded_ratio)))
    target_height = max(1, int(round(processed.height / expanded_ratio)))
    context_x = max(0, (processed.width - target_width) // 2)
    context_y = max(0, (processed.height - target_height) // 2)
    if context_x <= 0 or context_y <= 0:
        raise PeriodicTTPError("当前图像尺寸不足以生成分层回位。")

    blend_x = min(
        context_x,
        max(1, int(round(target_width * feather_ratio))),
        target_width // 2,
    )
    blend_y = min(
        context_y,
        max(1, int(round(target_height * feather_ratio))),
        target_height // 2,
    )
    processed_array = np.asarray(processed, dtype=np.float32)
    horizontal, horizontal_overlay, horizontal_mask = (
        _periodic_horizontal_eraser_components(
            processed_array,
            context_x,
            target_width,
            blend_x,
            curve,
        )
    )
    final, vertical_overlay, vertical_mask = (
        _periodic_vertical_eraser_components(
            horizontal,
            context_y,
            target_height,
            blend_y,
            curve,
        )
    )
    base = processed_array[
        context_y : context_y + target_height,
        context_x : context_x + target_width,
        :,
    ]
    horizontal_overlay = horizontal_overlay[
        context_y : context_y + target_height,
        :,
        :,
    ]
    horizontal_mask = horizontal_mask[
        context_y : context_y + target_height,
        :,
    ]

    base_path = output_dir / "base.png"
    horizontal_path = output_dir / "horizontal_layer.png"
    horizontal_mask_path = output_dir / "horizontal_mask.png"
    vertical_path = output_dir / "vertical_layer.png"
    vertical_mask_path = output_dir / "vertical_mask.png"
    flattened_path = output_dir / "flattened_preview.png"

    for array, destination in (
        (base, base_path),
        (horizontal_overlay, horizontal_path),
        (vertical_overlay, vertical_path),
        (final, flattened_path),
    ):
        image_u8 = np.clip(np.rint(array), 0, 255).astype(np.uint8)
        _save_rgb(
            Image.fromarray(image_u8, mode="RGB"),
            destination,
            processed_info,
        )
    _save_mask(horizontal_mask, horizontal_mask_path)
    _save_mask(vertical_mask, vertical_mask_path)

    return {
        "processed_path": str(processed_file),
        "output_directory": str(output_dir),
        "base_path": str(base_path),
        "horizontal_layer_path": str(horizontal_path),
        "horizontal_mask_path": str(horizontal_mask_path),
        "vertical_layer_path": str(vertical_path),
        "vertical_mask_path": str(vertical_mask_path),
        "flattened_preview_path": str(flattened_path),
        "processed_width": processed.width,
        "processed_height": processed.height,
        "output_width": target_width,
        "output_height": target_height,
        "context_percent": context_percent,
        "restore_strategy": "layered_eraser",
        "adaptive_feather_min": 1,
        "adaptive_feather_max": 8,
        "curve": curve,
    }


def _infer_source_dimension(
    prepared_dimension: int,
    context_percent: float,
) -> int:
    ratio = context_percent / 100.0
    approximate = prepared_dimension / (1.0 + 2.0 * ratio)
    start = max(1, int(round(approximate)) - 4)
    stop = int(round(approximate)) + 5
    for source_dimension in range(start, stop + 1):
        context = max(1, int(round(source_dimension * ratio)))
        if source_dimension + 2 * context == prepared_dimension:
            return source_dimension
    raise PeriodicTTPError(
        "当前图像尺寸与所选整数倍率、固定铺开比例不匹配。"
    )


def restore_image_by_integer_scale(
    processed_path: str | Path,
    output_path: str | Path,
    scale_factor: int,
    context_percent: float = DEFAULT_CONTEXT_PERCENT,
    curve: str = "cosine",
    strategy: str = "smart",
) -> Dict[str, Any]:
    """Restore an expanded model result using only its integer model scale."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    numeric_scale = float(scale_factor)
    if not numeric_scale.is_integer() or not 1 <= numeric_scale <= 16:
        raise PeriodicTTPError("外部模型倍率必须是 1 到 16 的整数。")
    scale_factor = int(numeric_scale)

    processed_file = Path(processed_path).resolve()
    processed, _ = _load_rgb(processed_file)
    if (
        processed.width % scale_factor != 0
        or processed.height % scale_factor != 0
    ):
        raise PeriodicTTPError(
            f"当前图像尺寸不能被 {scale_factor}× 整除，"
            "请确认外部模型使用了所选整数倍率。"
        )

    prepared_width = processed.width // scale_factor
    prepared_height = processed.height // scale_factor
    source_width = _infer_source_dimension(
        prepared_width,
        float(context_percent),
    )
    source_height = _infer_source_dimension(
        prepared_height,
        float(context_percent),
    )
    target_width = source_width * scale_factor
    target_height = source_height * scale_factor
    result = restore_image_to_target(
        processed_file,
        output_path,
        target_width,
        target_height,
        processed.width,
        processed.height,
        curve=curve,
        strategy=strategy,
    )
    return {
        **result,
        "scale_factor": scale_factor,
        "inferred_source_width": source_width,
        "inferred_source_height": source_height,
        "prepared_width": prepared_width,
        "prepared_height": prepared_height,
        "context_percent": float(context_percent),
    }


def restore_image_to_target(
    processed_path: str | Path,
    output_path: str | Path,
    target_width: int,
    target_height: int,
    expected_model_width: int,
    expected_model_height: int,
    feather_ratio: float = DEFAULT_FEATHER_RATIO,
    curve: str = "cosine",
    strategy: str = "smart",
) -> Dict[str, Any]:
    """Restore directly to an exact crop size without resampling."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    if curve not in SUPPORTED_CURVES:
        raise PeriodicTTPError(
            "回位曲线必须是 cosine、smoothstep 或 linear。"
        )
    target_width = int(target_width)
    target_height = int(target_height)
    expected_model_width = int(expected_model_width)
    expected_model_height = int(expected_model_height)
    feather_ratio = float(feather_ratio)
    if target_width <= 0 or target_height <= 0:
        raise PeriodicTTPError("最终尺寸必须大于 0。")
    if expected_model_width <= 0 or expected_model_height <= 0:
        raise PeriodicTTPError("预计模型输出尺寸必须大于 0。")
    if not 0.0 <= feather_ratio <= 0.5:
        raise PeriodicTTPError("自动羽化比例必须在 0 到 0.5 之间。")

    processed_file = Path(processed_path).resolve()
    output_file = Path(output_path).resolve()
    processed, processed_info = _load_rgb(processed_file)
    if (
        processed.width != expected_model_width
        or processed.height != expected_model_height
    ):
        raise PeriodicTTPError(
            "当前处理图尺寸与铺开时填写的模型输出尺寸不一致。"
            f" 预计 {expected_model_width}×{expected_model_height}px，"
            f"实际 {processed.width}×{processed.height}px。"
        )
    if target_width >= processed.width or target_height >= processed.height:
        raise PeriodicTTPError(
            "最终尺寸必须在宽度和高度上都小于当前处理图尺寸。"
        )

    context_x = (processed.width - target_width) // 2
    context_y = (processed.height - target_height) // 2
    if context_x <= 0 or context_y <= 0:
        raise PeriodicTTPError("当前处理图没有足够的回位上下文。")

    blend_x = min(
        context_x,
        max(1, int(round(target_width * feather_ratio))),
        target_width // 2,
    )
    blend_y = min(
        context_y,
        max(1, int(round(target_height * feather_ratio))),
        target_height // 2,
    )

    processed_array = np.asarray(processed, dtype=np.float32)
    seamless = _restore_axes(
        processed_array,
        context_x,
        context_y,
        target_width,
        target_height,
        blend_x,
        blend_y,
        curve,
        strategy,
    )
    seamless_u8 = np.clip(np.rint(seamless), 0, 255).astype(np.uint8)
    output = Image.fromarray(seamless_u8, mode="RGB")
    _save_rgb(output, output_file, processed_info)

    return {
        "processed_path": str(processed_file),
        "output_path": str(output_file),
        "processed_width": processed.width,
        "processed_height": processed.height,
        "output_width": output.width,
        "output_height": output.height,
        "context_x": context_x,
        "context_y": context_y,
        "boundary_feather_x": blend_x,
        "boundary_feather_y": blend_y,
        "restore_strategy": strategy,
        "smart_restore": strategy == "smart",
        "adaptive_feather_min": 1 if strategy == "eraser" else 4,
        "adaptive_feather_max": 8 if strategy == "eraser" else 24,
        "curve": curve,
        "resampled": False,
    }
