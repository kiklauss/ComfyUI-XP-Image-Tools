"""Automatic restoration for manually expanded periodic images.

The expanded field is a tiling of one motif in which the generating model may
have redrawn each copy slightly differently. Recovering a seamless tile follows the same one-sided Photoshop workflow
used by the author:

1. Detect the horizontal and vertical repeat displacement, then choose the
   outermost still-near-black Difference join so the original top-left layout
   and as much untouched artwork as possible are preserved.
2. Bring the copy one repeat to the right onto the left band and erase only up
   to the darkest Difference path.  The two copies are never geometrically
   warped and never averaged across a subject.
3. Repeat the same operation vertically on the already horizontally repaired
   image.  This second pass naturally rechecks the lower-left corner where the
   two wrap operations intersect.
4. Crop the top-left rectangle at the two detected guide lines.  The result is
   never cyclically shifted, so the output layout matches the visible source.

No expansion ratio, previous task, or metadata is required.
"""

from __future__ import annotations
from .acceleration import AccelerationError

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image

from .core import PeriodicTTPError


Axis = Literal["x", "y"]
ProgressCallback = Callable[[int, str, str], None]

_LUMA_WEIGHTS = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
_MAX_COARSE_SIDE = 448
_MAX_FINE_ROWS = 640
_MIN_PERIOD_FRACTION = 0.08
_MIN_OVERLAP_FRACTION = 0.02
_MAX_ACCEPTED_DIFFERENCE = 0.22

# Period refinement. The Difference minimum locates the period to within a few
# pixels, but an overlap-wide average cannot resolve the last few: a crop a few
# pixels short still averages well yet tiles with a hard line. The join band
# compares only what actually meets at the tiling seam.
_JOIN_BAND_FRACTION = 0.07
_JOIN_BAND_MIN = 24
_JOIN_BAND_MAX = 96
_JOIN_REFINE_RADIUS = 8
_JOIN_REFINE_MAX_STEPS = 12
# A hand-made Difference join does not necessarily use the single mathematical
# minimum.  When several adjacent guide positions are visually equally black,
# the author stops at the outermost one so less of the original top-left field
# is replaced.  This also prevents pale, redrawn artwork from being cropped a
# few pixels too short.
_JOIN_PLATEAU_RELATIVE_TOLERANCE = 0.13
_JOIN_PLATEAU_ABSOLUTE_FLOOR = 1e-6

# Seam placement and softness. The seam searches the whole overlap band with
# no preferred centre; a fixed centre either cut through the middle of the
# artwork or was pinned against the crop edge with nowhere to bend.
_SEAM_MARGIN_FRACTION = 0.005
_SEAM_MARGIN_MIN = 2
_FEATHER_MAX = 8.0

# Edge preference. Everything the seam leaves outside itself comes from the
# moved copy, so a seam far inside the band hands a wide strip of the crop to
# whichever way the model redrew that copy — usually a visible colour change.
# A mild preference for the crop edge keeps that strip narrow while still
# letting the path travel when the edge genuinely cannot match.
#
# The preference is additive on the Difference cost, so it has to be expressed
# in that cost's own units: measured band medians span more than an order of
# magnitude between a pale wash and a high-contrast pattern, and one constant
# would dominate the first while vanishing on the second. Scaling by the band's
# own median makes the ramp mean "walking this many pixels inward costs one
# typical seam pixel" on every image, and the distance is absolute rather than a
# fraction of the band so a narrow band — where the strip handed over is small
# anyway — leaves the path free. The scale is a median over the whole band, so a
# band whose outer columns were genuinely redrawn raises the price of the edge
# along with the price of travelling, and the path still travels.
# The old implementation used one fixed 0.0003 cost per pixel.  That value was
# far too strong on pale artwork and too weak on high-contrast patterns.  Keep a
# tiny floor for completely flat bands, but otherwise derive the preference from
# the current band's own mismatch scale.
_EDGE_PIXEL_PENALTY = 0.00003
_EDGE_PIXEL_PENALTY_MAX = 0.0003
_EDGE_TARGET_TRAVEL_PIXELS = 32.0

# Subject-aware seam protection.  Difference alone can cut through the middle
# of two differently redrawn copies of the same motif, producing a half-object.
# A background/structure risk map makes the seam travel through quiet space
# whenever the image offers one.  This is deliberately geometric rather than
# semantic, so it works for balls, leaves, lettering and arbitrary motifs.
_STRUCTURE_COST_WEIGHT = 0.11
_DOMINANT_COLOUR_BIN = 32
_DOMINANT_COLOUR_MIN_FRACTION = 0.055

# Historical local seam registration helpers remain below for backward test
# compatibility, but the manual-workflow path deliberately never calls them.
# The user's Photoshop process erases one copy up to the Difference seam; it
# does not bend either copy.  Geometric registration was the direct cause of
# thin branches being softened, doubled or kinked.

_LOCAL_ALIGN_STEP = 8
_LOCAL_ALIGN_PATCH_RADIUS = 14
_LOCAL_ALIGN_MAX_SHIFT = 6
_LOCAL_ALIGN_MIN_STRUCTURE = 0.08
_LOCAL_ALIGN_MIN_IMPROVEMENT = 0.035
_LOCAL_ALIGN_ACCEPT_GLOBAL_IMPROVEMENT = 0.025
_LOCAL_ALIGN_ACCEPT_CONFLICT_IMPROVEMENT = 0.08
_LOCAL_ALIGN_SMOOTH_RADIUS = 8

# Historical phase-selection helpers remain available for old callers, but
# automatic crop-back no longer invokes them.  A cyclic roll changes the flower
# layout even though it remains mathematically seamless; the required output is
# the top-left layout visible in the source.

_PHASE_PREVIEW_MAX_SIDE = 1200
_PHASE_FULL_RESOLUTION_MAX_PIXELS = 60_000_000
_PHASE_MIN_RELATIVE_IMPROVEMENT = 0.28
_PHASE_MIN_ROBUST_IMPROVEMENT = 0.12
_PHASE_GOOD_BAND_FRACTION = 0.10

# Large-file path. Pillow's default decompression-bomb error starts at roughly
# 179 MP, while a full float32 RGB copy of such an image already needs more
# than 2 GB. Trusted local files therefore use our own explicit 400 MP ceiling
# and switch to preview-guided, uint8 full-resolution processing at 80 MP.
_LARGE_IMAGE_THRESHOLD_PIXELS = 80_000_000
_MAX_TRUSTED_IMAGE_PIXELS = 400_000_000
_LARGE_PREVIEW_MAX_SIDE = 2400
_LARGE_SEAM_REFINE_RADIUS = 20


def _oversized_image_message(width: int, height: int) -> str:
    pixels = int(width) * int(height)
    return (
        f"图片尺寸过大：{width} × {height}，共{pixels / 100_000_000:.2f}亿像素；"
        f"插件最大支持{_MAX_TRUSTED_IMAGE_PIXELS / 100_000_000:.2f}亿像素。"
    )


def _raise_missing_periods(failed_axes: set[Axis]) -> None:
    if failed_axes == {"x", "y"}:
        raise PeriodicTTPError(
            "左右、上下都没有回位：图片中未检测到可用于裁回的重复区域。"
        )
    if "x" in failed_axes:
        raise PeriodicTTPError(
            "左右没有回位：未找到可靠的左右重复区域。"
        )
    if "y" in failed_axes:
        raise PeriodicTTPError(
            "上下没有回位：未找到可靠的上下重复区域。"
        )


# Offset diffusion. The residual colour step is pushed into the band's interior,
# away from the crop edge, and fades to exactly nothing at the far end so it
# leaks past neither boundary.
def _report_progress(
    callback: ProgressCallback | None,
    percent: int,
    stage: str,
    message: str,
) -> None:
    if callback is not None:
        callback(int(percent), stage, message)


@dataclass(frozen=True)
class PeriodDetection:
    axis: Axis
    period: int
    overlap: int
    score: float
    confidence: float
    best_raw_period: int
    best_raw_score: float
    search_min: int
    search_max: int
    join_cost: float


def _load_rgb(path: Path) -> tuple[Image.Image, dict[str, Any]]:
    if not path.is_file():
        raise PeriodicTTPError(f"找不到输入图像：{path}")
    try:
        with Image.open(path) as opened:
            source_info = dict(opened.info)
            return opened.convert("RGB"), source_info
    except Exception as exc:
        raise PeriodicTTPError(f"无法读取输入图像：{path}") from exc


def _open_trusted_rgb(path: Path) -> tuple[Image.Image, dict[str, Any]]:
    """Open a user-selected local image under the plugin's own 400 MP cap."""
    if not path.is_file():
        raise PeriodicTTPError(f"找不到输入图像：{path}")
    previous_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as opened:
            pixels = int(opened.width) * int(opened.height)
            if pixels > _MAX_TRUSTED_IMAGE_PIXELS:
                raise PeriodicTTPError(
                    _oversized_image_message(opened.width, opened.height)
                )
            info = dict(opened.info)
            return opened.convert("RGB"), info
    except Exception as exc:
        if isinstance(exc, PeriodicTTPError):
            raise
        raise PeriodicTTPError(f"无法读取输入图像：{path}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit


def _inspect_image(path: Path) -> tuple[int, int, dict[str, Any]]:
    previous_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as opened:
            width, height = map(int, opened.size)
            if width * height > _MAX_TRUSTED_IMAGE_PIXELS:
                raise PeriodicTTPError(
                    _oversized_image_message(width, height)
                )
            return width, height, dict(opened.info)
    except Exception as exc:
        if isinstance(exc, PeriodicTTPError):
            raise
        raise PeriodicTTPError(f"无法读取输入图像：{path}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit


def _load_large_preview(path: Path) -> np.ndarray:
    image, _ = _open_trusted_rgb(path)
    image.thumbnail(
        (_LARGE_PREVIEW_MAX_SIDE, _LARGE_PREVIEW_MAX_SIDE),
        Image.Resampling.LANCZOS,
    )
    return np.asarray(image, dtype=np.float32)


def _save_rgb(
    image: Image.Image,
    path: Path,
    source_info: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    options: dict[str, Any] = {"compress_level": 1}
    from .core import output_dpi
    dpi = output_dpi(source_info)
    if dpi:
        options["dpi"] = dpi
    if source_info.get("icc_profile"):
        options["icc_profile"] = source_info["icc_profile"]
    image.save(path, format="PNG", **options)


def _oriented(image: np.ndarray, axis: Axis) -> np.ndarray:
    if axis == "x":
        return image
    return np.transpose(image, (1, 0, 2))


def _features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = np.tensordot(
        image[:, :, :3],
        _LUMA_WEIGHTS,
        axes=([2], [0]),
    ).astype(np.float32)
    gradient_y, gradient_x = np.gradient(gray)
    edge = np.hypot(gradient_x, gradient_y).astype(np.float32)
    return gray, edge


def _sample_rgb(image: np.ndarray, maximum: int = 60_000) -> np.ndarray:
    """Return an evenly strided RGB sample without allocating a huge copy."""
    height, width = image.shape[:2]
    total = max(1, int(height) * int(width))
    step = max(1, int(np.ceil(np.sqrt(total / float(maximum)))))
    return image[::step, ::step, :3].reshape(-1, 3).astype(np.float32)


def _dominant_colour(
    first: np.ndarray,
    second: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Estimate a dominant background colour and confidence.

    The estimator is intentionally conservative.  When no colour owns a useful
    part of the image (photographs, dense textures), confidence falls to zero
    and subject protection relies on edges only.
    """
    samples = [_sample_rgb(first)]
    if second is not None:
        samples.append(_sample_rgb(second))
    pixels = np.concatenate(samples, axis=0)
    if pixels.size == 0:
        return np.zeros(3, dtype=np.float32), 0.0

    quantized = np.clip(
        np.floor(pixels / float(_DOMINANT_COLOUR_BIN)),
        0,
        7,
    ).astype(np.int32)
    codes = (
        quantized[:, 0] * 64
        + quantized[:, 1] * 8
        + quantized[:, 2]
    )
    counts = np.bincount(codes, minlength=512)
    chosen = int(np.argmax(counts))
    fraction = float(counts[chosen]) / float(max(1, pixels.shape[0]))
    mask = codes == chosen
    colour = (
        np.mean(pixels[mask], axis=0, dtype=np.float32)
        if np.any(mask)
        else np.median(pixels, axis=0).astype(np.float32)
    )
    confidence = float(
        np.clip(
            (fraction - _DOMINANT_COLOUR_MIN_FRACTION) / 0.20,
            0.0,
            1.0,
        )
    )
    return colour.astype(np.float32), confidence


def _structure_risk_map(
    first: np.ndarray,
    second: np.ndarray | None = None,
    *,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    background_estimate: tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    """Return a 0..1 map of pixels that are risky to cut through."""
    if edges is not None:
        first_edge, second_edge = edges
    else:
        _, first_edge = _features(first)
        if second is None:
            second_edge = first_edge
        else:
            _, second_edge = _features(second)
    edge = np.maximum(first_edge, second_edge)
    edge_scale = max(float(np.percentile(edge, 90.0)), 8.0)
    edge_risk = np.clip(edge / edge_scale, 0.0, 1.0)

    background, confidence = (background_estimate if background_estimate is not None
                              else _dominant_colour(first, second))
    colour_first = np.linalg.norm(
        first[:, :, :3].astype(np.float32) - background[None, None, :],
        axis=2,
    )
    if second is None:
        colour_distance = colour_first
    else:
        colour_second = np.linalg.norm(
            second[:, :, :3].astype(np.float32)
            - background[None, None, :],
            axis=2,
        )
        colour_distance = np.maximum(colour_first, colour_second)
    colour_risk = np.clip(colour_distance / 72.0, 0.0, 1.0)

    risk = np.maximum(edge_risk, colour_risk * confidence)
    # Spread contour protection by a few pixels so a path cannot shave directly
    # along an anti-aliased outline.  Maximum rolls avoid blurring the map and
    # require only small temporary arrays.
    spread = risk
    for offset in (1, 2, 3):
        spread = np.maximum(spread, np.roll(risk, offset, axis=1))
        spread = np.maximum(spread, np.roll(risk, -offset, axis=1))
    spread[:, :3] = np.maximum(spread[:, :3], risk[:, :3])
    spread[:, -3:] = np.maximum(spread[:, -3:], risk[:, -3:])
    return np.clip(spread, 0.0, 1.0).astype(np.float32)


def _edge_preference_per_pixel(cost_scale: float) -> float:
    return float(
        np.clip(
            max(float(cost_scale), 0.0) / _EDGE_TARGET_TRAVEL_PIXELS,
            _EDGE_PIXEL_PENALTY,
            _EDGE_PIXEL_PENALTY_MAX,
        )
    )


def _edge_preference_scale(mismatch: np.ndarray) -> float:
    """Keep an edge preference even when most of a band matches exactly."""
    median = float(np.median(mismatch))
    upper = float(np.percentile(mismatch, 75.0))
    return max(median, upper * 0.25)


def _structure_cost_weight(
    first: np.ndarray,
    second: np.ndarray,
    *,
    background_estimate: tuple[np.ndarray, float] | None = None,
) -> float:
    """Use strong subject protection only when a background is identifiable."""
    _, confidence = (background_estimate if background_estimate is not None
                     else _dominant_colour(first, second))
    return float(_STRUCTURE_COST_WEIGHT * (0.05 + 0.95 * confidence))


def _seam_diagnostic_values(
    first: np.ndarray,
    second: np.ndarray,
    seam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the unchanged full-band diagnostics only where they are read.

    The global edge percentile and background sample remain full-band values.
    Structure spreading reads seven columns per row, including the original
    wraparound at the band's sides. No search score or source pixel changes.
    """
    _, first_edge = _features(first)
    _, second_edge = _features(second)
    edge = np.maximum(first_edge, second_edge)
    edge_scale = max(float(np.percentile(edge, 90.0)), 8.0)
    background, confidence = _dominant_colour(first, second)
    rows = np.arange(first.shape[0], dtype=np.int32)[:, None]
    centers = np.clip(seam, 0, first.shape[1] - 1)
    offsets = np.asarray((0, -1, 1, -2, 2, -3, 3), dtype=np.int32)
    columns = (centers[:, None] + offsets) % first.shape[1]
    edge_risk = np.clip(edge[rows, columns] / edge_scale, 0.0, 1.0)
    first_distance = np.linalg.norm(
        first[rows, columns, :3].astype(np.float32) - background[None, None, :], axis=2,
    )
    second_distance = np.linalg.norm(
        second[rows, columns, :3].astype(np.float32) - background[None, None, :], axis=2,
    )
    colour_risk = np.clip(np.maximum(first_distance, second_distance) / 72.0, 0.0, 1.0)
    risk = np.maximum(edge_risk, colour_risk * confidence)
    spread = risk[:, 0]
    for index in range(1, len(offsets)):
        spread = np.maximum(spread, risk[:, index])
    return (np.clip(spread, 0.0, 1.0).astype(np.float32),
            edge[np.arange(first.shape[0]), centers])


def _adaptive_feather(
    seam_error: np.ndarray,
    seam_edge: np.ndarray,
    seam_structure: np.ndarray,
    cost_scale: float,
    room: np.ndarray,
) -> np.ndarray:
    """Choose a wide blend in quiet space and a hard ownership cut on motifs."""
    robust_scale = max(float(cost_scale), 0.0015)
    mismatch_ratio = seam_error.astype(np.float32) / robust_scale
    edge_ratio = seam_edge.astype(np.float32) / 24.0
    feather = _FEATHER_MAX / (
        1.0
        + 0.75 * mismatch_ratio
        + 0.90 * edge_ratio
        + 1.35 * seam_structure.astype(np.float32)
    )
    hard = (
        (mismatch_ratio >= 3.0)
        | (seam_structure >= 0.82)
        | (seam_edge >= 52.0)
    )
    feather[hard] = 0.0
    return np.clip(
        np.rint(np.minimum(feather, room * 0.5)),
        0.0,
        _FEATHER_MAX,
    ).astype(np.int32)


def _linear_box_smooth(values: np.ndarray, radius: int) -> np.ndarray:
    """Smooth a 1-D signal without wrapping its endpoints."""
    values = np.asarray(values, dtype=np.float32)
    if radius <= 0 or values.size < 3:
        return values.copy()
    radius = min(int(radius), max(1, values.size // 4))
    padded = np.pad(values, (radius, radius), mode="edge")
    cumulative = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(padded, dtype=np.float64))
    )
    width = 2 * radius + 1
    return (
        (cumulative[width:] - cumulative[:-width]) / float(width)
    ).astype(np.float32)


def _estimate_local_seam_translation(
    first: np.ndarray,
    second: np.ndarray,
    seam: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate a conservative row-wise translation around a provisional seam.

    The returned displacement follows the sampling convention used by
    ``_warp_first_toward_second``: at destination ``(y, x)`` sample the moved
    copy from ``(y + dy, x + dx)``.  Estimates are made on small edge-weighted
    patches, accepted only when a non-zero translation improves the local match,
    interpolated between confident anchors, and finally smoothed along rows.
    """
    if first.shape != second.shape or first.shape[0] != seam.size:
        raise PeriodicTTPError("局部对齐候选区域尺寸不一致。")

    first_gray, first_edge = _features(first)
    second_gray, second_edge = _features(second)
    height, width = first_gray.shape
    step = max(4, int(_LOCAL_ALIGN_STEP))
    patch_radius = max(8, int(_LOCAL_ALIGN_PATCH_RADIUS))
    maximum_shift = max(1, int(_LOCAL_ALIGN_MAX_SHIFT))
    anchors = np.arange(0, height, step, dtype=np.int32)
    anchor_shifts = np.zeros((anchors.size, 2), dtype=np.float32)
    anchor_confidence = np.zeros(anchors.size, dtype=np.float32)
    anchor_improvement = np.zeros(anchors.size, dtype=np.float32)

    shifts = range(-maximum_shift, maximum_shift + 1)
    for index, center_y in enumerate(anchors):
        y0 = max(maximum_shift, int(center_y) - patch_radius)
        y1 = min(height - maximum_shift, int(center_y) + patch_radius + 1)
        if y1 - y0 < 10:
            continue
        center_x = int(np.median(seam[y0:y1]))
        x0 = max(maximum_shift, center_x - patch_radius)
        x1 = min(width - maximum_shift, center_x + patch_radius + 1)
        if x1 - x0 < 10:
            continue

        target_gray = second_gray[y0:y1, x0:x1]
        target_edge = second_edge[y0:y1, x0:x1]
        reference_edge = first_edge[y0:y1, x0:x1]
        edge_peak = max(
            float(np.percentile(np.maximum(target_edge, reference_edge), 85.0)),
            3.0,
        )
        structure = np.clip(
            np.maximum(target_edge, reference_edge) / edge_peak,
            0.0,
            1.0,
        )
        structure_energy = float(np.mean(structure, dtype=np.float32))
        if structure_energy < _LOCAL_ALIGN_MIN_STRUCTURE:
            continue
        weights = 0.15 + 0.85 * structure

        candidates: list[tuple[float, int, int]] = []
        for dy in shifts:
            for dx in shifts:
                source_gray = first_gray[
                    y0 + dy : y1 + dy,
                    x0 + dx : x1 + dx,
                ]
                source_edge = first_edge[
                    y0 + dy : y1 + dy,
                    x0 + dx : x1 + dx,
                ]
                feature_cost = np.mean(
                    weights
                    * (
                        0.30 * np.abs(source_gray - target_gray) / 255.0
                        + 0.70
                        * np.abs(source_edge - target_edge)
                        / max(edge_peak, 8.0)
                    ),
                    dtype=np.float32,
                )
                # Prefer the smallest translation when two candidates match
                # almost equally well; this suppresses wandering in soft wash.
                feature_cost += 0.0002 * float(dx * dx + dy * dy)
                candidates.append((float(feature_cost), int(dy), int(dx)))

        candidates.sort(key=lambda item: item[0])
        best = candidates[0]
        zero = next(
            item for item in candidates if item[1] == 0 and item[2] == 0
        )
        second_best = next(
            (
                item
                for item in candidates[1:]
                if abs(item[1] - best[1]) + abs(item[2] - best[2]) >= 2
            ),
            candidates[1],
        )
        improvement = (zero[0] - best[0]) / max(zero[0], 1e-6)
        distinctness = (second_best[0] - best[0]) / max(second_best[0], 1e-6)
        if (
            improvement < _LOCAL_ALIGN_MIN_IMPROVEMENT
            or (best[1] == 0 and best[2] == 0)
        ):
            continue
        confidence = max(0.0, improvement) * max(0.20, distinctness)
        anchor_shifts[index] = (best[1], best[2])
        anchor_confidence[index] = float(confidence)
        anchor_improvement[index] = float(improvement)

    rows = np.arange(height, dtype=np.float32)
    displacement = np.zeros((height, 2), dtype=np.float32)
    valid = anchor_confidence > 0.0
    if np.any(valid):
        valid_rows = anchors[valid].astype(np.float32)
        for component in range(2):
            valid_values = anchor_shifts[valid, component]
            displacement[:, component] = np.interp(
                rows,
                valid_rows,
                valid_values,
                left=float(valid_values[0]),
                right=float(valid_values[-1]),
            )
        # Confidence is interpolated through every anchor, including rejected
        # zero-confidence anchors, so alignment fades out around blank regions.
        confidence_rows = np.interp(
            rows,
            anchors.astype(np.float32),
            anchor_confidence,
            left=0.0,
            right=0.0,
        )
        confidence_weight = np.clip(confidence_rows / 0.08, 0.0, 1.0)
        displacement *= confidence_weight[:, None]
        for component in range(2):
            displacement[:, component] = _linear_box_smooth(
                displacement[:, component],
                _LOCAL_ALIGN_SMOOTH_RADIUS,
            )
    displacement = np.clip(
        displacement,
        -float(maximum_shift),
        float(maximum_shift),
    ).astype(np.float32)
    magnitudes = np.hypot(displacement[:, 0], displacement[:, 1])
    detail = {
        "local_alignment_anchor_count": int(np.count_nonzero(valid)),
        "local_alignment_max_shift": float(np.max(magnitudes, initial=0.0)),
        "local_alignment_mean_shift": float(np.mean(magnitudes, dtype=np.float32)),
        "local_alignment_anchor_improvement": float(
            np.mean(anchor_improvement[valid], dtype=np.float32)
            if np.any(valid)
            else 0.0
        ),
    }
    return displacement, detail


def _warp_first_toward_second(
    first: np.ndarray,
    seam: np.ndarray,
    displacement: np.ndarray,
) -> np.ndarray:
    """Bilinearly bend the moved copy near the seam while locking column zero."""
    if first.shape[0] != seam.size or displacement.shape != (first.shape[0], 2):
        raise PeriodicTTPError("局部对齐位移尺寸不一致。")
    if not np.any(np.abs(displacement) >= 0.05):
        return first

    height, width = map(int, first.shape[:2])
    columns = np.arange(width, dtype=np.float32)[None, :]
    rows = np.arange(height, dtype=np.float32)[:, None]
    edge_guard = 1.0
    reach = np.maximum(seam.astype(np.float32)[:, None] - edge_guard, 6.0)
    strength = np.clip((columns - edge_guard) / reach, 0.0, 1.0)
    strength = strength * strength * (3.0 - 2.0 * strength)
    sample_x = columns + displacement[:, 1, None] * strength
    sample_y = rows + displacement[:, 0, None] * strength
    sample_x = np.clip(sample_x, 0.0, float(width - 1))
    sample_y = np.clip(sample_y, 0.0, float(height - 1))

    x0 = np.floor(sample_x).astype(np.int32)
    y0 = np.floor(sample_y).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (sample_x - x0)[:, :, None]
    wy = (sample_y - y0)[:, :, None]
    top = first[y0, x0] * (1.0 - wx) + first[y0, x1] * wx
    bottom = first[y1, x0] * (1.0 - wx) + first[y1, x1] * wx
    warped = top * (1.0 - wy) + bottom * wy
    # Preserve the exact periodic continuation at the crop edge.  This also
    # removes any sub-pixel round-off in the locked column.
    warped[:, 0, :] = first[:, 0, :]
    return warped.astype(np.float32)


def _try_local_seam_alignment(
    first: np.ndarray,
    second: np.ndarray,
    seam: np.ndarray,
    seam_error: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Align a small mismatch only when it demonstrably improves the join."""
    displacement, detail = _estimate_local_seam_translation(first, second, seam)
    detail["local_alignment_applied"] = False
    if detail["local_alignment_anchor_count"] <= 0:
        return first, seam, seam_error, float(np.median(seam_error)), detail

    aligned = _warp_first_toward_second(first, seam, displacement)
    aligned_seam, aligned_error, aligned_scale = _difference_seam(aligned, second)
    before_mean = float(np.mean(seam_error, dtype=np.float32))
    after_mean = float(np.mean(aligned_error, dtype=np.float32))
    global_improvement = (before_mean - after_mean) / max(before_mean, 1e-6)

    threshold = max(float(np.percentile(seam_error, 90.0)), before_mean * 2.0)
    conflict = seam_error >= threshold
    if np.any(conflict):
        before_conflict = float(np.mean(seam_error[conflict], dtype=np.float32))
        after_conflict = float(np.mean(aligned_error[conflict], dtype=np.float32))
        conflict_improvement = (
            (before_conflict - after_conflict) / max(before_conflict, 1e-6)
        )
    else:
        before_conflict = before_mean
        after_conflict = after_mean
        conflict_improvement = global_improvement

    accepted = bool(
        global_improvement >= _LOCAL_ALIGN_ACCEPT_GLOBAL_IMPROVEMENT
        or (
            conflict_improvement >= _LOCAL_ALIGN_ACCEPT_CONFLICT_IMPROVEMENT
            and after_mean <= before_mean * 1.01
        )
    )
    detail.update(
        {
            "local_alignment_applied": accepted,
            "local_alignment_error_before": before_mean,
            "local_alignment_error_after": after_mean,
            "local_alignment_global_improvement": float(global_improvement),
            "local_alignment_conflict_before": before_conflict,
            "local_alignment_conflict_after": after_conflict,
            "local_alignment_conflict_improvement": float(conflict_improvement),
        }
    )
    if not accepted:
        return first, seam, seam_error, float(np.median(seam_error)), detail
    return aligned, aligned_seam, aligned_error, aligned_scale, detail


def _circular_smooth(values: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or values.size < 3:
        return values.astype(np.float32, copy=True)
    radius = min(int(radius), max(1, values.size // 4))
    padded = np.concatenate((values[-radius:], values, values[:radius]))
    cumulative = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(padded, dtype=np.float64))
    )
    width = 2 * radius + 1
    smoothed = (cumulative[width:] - cumulative[:-width]) / float(width)
    return smoothed.astype(np.float32)


def _best_phase_from_risk(risk: np.ndarray) -> tuple[int, float, float, bool]:
    """Choose the nearest genuinely quieter circular cut position."""
    if risk.size < 8:
        value = float(risk[0]) if risk.size else 0.0
        return 0, value, value, False
    baseline = float(risk[0])
    minimum = float(np.min(risk))
    median = float(np.median(risk))
    robust_span = max(median - minimum, 1e-6)
    relative = (baseline - minimum) / max(abs(baseline), 1e-6)
    robust = (baseline - minimum) / robust_span
    if (
        relative < _PHASE_MIN_RELATIVE_IMPROVEMENT
        or robust < _PHASE_MIN_ROBUST_IMPROVEMENT
    ):
        return 0, baseline, baseline, False

    good_limit = minimum + _PHASE_GOOD_BAND_FRACTION * robust_span
    good = np.flatnonzero(risk <= good_limit)
    if good.size == 0:
        chosen = int(np.argmin(risk))
    else:
        circular_distance = np.minimum(good, risk.size - good)
        chosen = int(good[int(np.argmin(circular_distance))])
    return chosen, baseline, float(risk[chosen]), chosen != 0


def _optimize_tile_phase(
    image: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cyclically move output boundaries into the quietest available space."""
    height, width = map(int, image.shape[:2])
    if min(height, width) < 16:
        return image, {
            "phase_optimized": False,
            "phase_shift_x": 0,
            "phase_shift_y": 0,
        }

    stride = max(
        1,
        int(np.floor(max(height, width) / float(_PHASE_PREVIEW_MAX_SIDE))),
    )
    preview_source = image[::stride, ::stride, :3]
    preview_image = Image.fromarray(
        np.clip(np.rint(preview_source), 0, 255).astype(np.uint8),
        mode="RGB",
    )
    preview_image.thumbnail(
        (_PHASE_PREVIEW_MAX_SIDE, _PHASE_PREVIEW_MAX_SIDE),
        Image.Resampling.BILINEAR,
    )
    preview = np.asarray(preview_image, dtype=np.float32)
    risk_map = _structure_risk_map(preview)
    preview_h, preview_w = risk_map.shape
    radius_x = max(1, int(round(preview_w * 0.004)))
    radius_y = max(1, int(round(preview_h * 0.004)))
    risk_x = _circular_smooth(
        np.mean(risk_map, axis=0, dtype=np.float32),
        radius_x,
    )
    risk_y = _circular_smooth(
        np.mean(risk_map, axis=1, dtype=np.float32),
        radius_y,
    )
    cut_x_preview, before_x, after_x, changed_x = _best_phase_from_risk(risk_x)
    cut_y_preview, before_y, after_y, changed_y = _best_phase_from_risk(risk_y)
    cut_x = int(round(cut_x_preview * width / float(preview_w))) % width
    cut_y = int(round(cut_y_preview * height / float(preview_h))) % height
    if not changed_x:
        cut_x = 0
    if not changed_y:
        cut_y = 0

    optimized = image
    if cut_x:
        optimized = np.roll(optimized, -cut_x, axis=1)
    if cut_y:
        optimized = np.roll(optimized, -cut_y, axis=0)
    return optimized, {
        "phase_optimized": bool(cut_x or cut_y),
        "phase_shift_x": int(-cut_x),
        "phase_shift_y": int(-cut_y),
        "phase_cut_x": int(cut_x),
        "phase_cut_y": int(cut_y),
        "phase_risk_x_before": before_x,
        "phase_risk_x_after": after_x,
        "phase_risk_y_before": before_y,
        "phase_risk_y_after": after_y,
        "phase_preview_width": int(preview_w),
        "phase_preview_height": int(preview_h),
    }

def _difference_score(
    gray: np.ndarray,
    edge: np.ndarray,
    shift: int,
) -> float:
    overlap = gray.shape[1] - int(shift)
    if overlap < 8:
        return float("inf")

    first_luma = gray[:, :overlap]
    second_luma = gray[:, shift : shift + overlap]
    first_edge = edge[:, :overlap]
    second_edge = edge[:, shift : shift + overlap]

    luma_difference = np.minimum(
        np.abs(first_luma - second_luma) / 255.0,
        0.5,
    )
    edge_difference = np.minimum(
        np.abs(first_edge - second_edge) / 64.0,
        1.0,
    )
    score = float(
        0.35 * np.mean(luma_difference, dtype=np.float32)
        + 0.65 * np.mean(edge_difference, dtype=np.float32)
    )

    # Very small overlaps can look deceptively good by chance. This is a
    # gentle reliability penalty, not a fixed expansion-ratio assumption.
    coverage = overlap / float(gray.shape[1])
    if coverage < 0.20:
        score *= 1.0 + (0.20 - coverage) * 0.75
    return score


def _search_bounds(length: int) -> tuple[int, int]:
    minimum_period = max(8, int(round(length * _MIN_PERIOD_FRACTION)))
    minimum_overlap = max(8, int(round(length * _MIN_OVERLAP_FRACTION)))
    maximum_period = length - minimum_overlap
    if maximum_period <= minimum_period:
        raise PeriodicTTPError("图像尺寸不足，无法检测周期重叠。")
    return minimum_period, maximum_period


def _select_distinct_candidates(
    scores: list[tuple[float, int]],
    count: int,
    separation: int,
) -> list[int]:
    selected: list[int] = []
    for _, period in sorted(scores):
        if all(abs(period - item) >= separation for item in selected):
            selected.append(period)
        if len(selected) >= count:
            break
    return selected


def _directional_information(view: np.ndarray) -> np.ndarray:
    """Measure useful RGB transitions along the displacement axis only."""
    energy = np.zeros(view.shape[1] - 1, dtype=np.float64)
    for start in range(0, len(view), 128):
        block = view[start:start + 128, :, :3].astype(np.float32)
        energy += np.abs(np.diff(block, axis=1)).sum(axis=(0, 2))
    energy /= max(1, len(view) * 3)
    threshold = max(0.02, float(energy.max(initial=0)) * 0.03)
    energy[energy < threshold] = 0
    return energy


def _informative_periods(view: np.ndarray, periods: np.ndarray,
                         information: np.ndarray | None = None) -> np.ndarray:
    """Require directional evidence in both copies, excluding empty margins.

    Orthogonal stripes and tiny vectorization noise cannot establish a repeat.
    Keep the flat-axis behaviour when the entire axis has no useful variation.
    """
    energy = _directional_information(view) if information is None else information
    useful = energy > 0
    total = float(energy.sum())
    if total <= 1e-8:
        return np.ones(len(periods), dtype=bool)
    cumulative = np.r_[0., np.cumsum(energy)]
    # Antialiasing can spread one edge over several pixels. Count transition
    # groups, not pixels, so a single blue/white border cannot prove a repeat.
    transitions = useful & ~np.r_[False, useful[:-1]]
    counts = np.r_[0, np.cumsum(transitions)]
    active = np.r_[0, np.cumsum(useful)]
    overlap_end = view.shape[1] - periods - 1
    # Two transitions distinguish a repeated feature from a single flat edge.
    support = total * 0.01
    dense_minimum = np.maximum(4, np.ceil((overlap_end + 1) * 0.10))
    left_rich = (counts[overlap_end] >= 2) | (active[overlap_end] >= dense_minimum)
    right_rich = ((counts[-1] - counts[periods] >= 2)
                  | (active[-1] - active[periods] >= dense_minimum))
    return ((cumulative[overlap_end] >= support)
            & (cumulative[-1] - cumulative[periods] >= support)
            & left_rich & right_rich)


def _join_band_width(length: int) -> int:
    return int(
        np.clip(
            round(length * _JOIN_BAND_FRACTION),
            _JOIN_BAND_MIN,
            _JOIN_BAND_MAX,
        )
    )


def _feature_difference_map(
    first: np.ndarray,
    second: np.ndarray,
    *,
    avoid_edges: bool,
    first_features: tuple[np.ndarray, np.ndarray] | None = None,
    second_features: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Return a normalized Photoshop-Difference-like cost for two bands."""
    first_luma, first_edge = _features(first) if first_features is None else first_features
    second_luma, second_edge = _features(second) if second_features is None else second_features
    colour_difference = np.mean(
        np.abs(first[:, :, :3].astype(np.float32, copy=False)
               - second[:, :, :3].astype(np.float32, copy=False)),
        axis=2,
        dtype=np.float32,
    ) / 255.0
    difference = (
        0.30 * colour_difference
        + 0.25 * np.abs(first_luma - second_luma) / 255.0
        + 0.45 * np.abs(first_edge - second_edge) / 64.0
    )
    if avoid_edges:
        difference = (
            difference
            + 0.35 * np.maximum(first_edge, second_edge) / 255.0
        )
    return (
        np.roll(difference, 1, axis=1)
        + 2.0 * difference
        + np.roll(difference, -1, axis=1)
    ) / 4.0


def _minimum_cost_path(cost: np.ndarray) -> np.ndarray:
    from .fast_grid import monotone_path
    return monotone_path(np.ascontiguousarray(cost,dtype=np.float32))


def _reference_minimum_cost_path(cost: np.ndarray) -> np.ndarray:
    """Find a top-to-bottom path whose horizontal step is at most two pixels."""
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
    return path


def _join_cost(
    oriented: np.ndarray,
    period: int,
    band: int,
) -> float:
    """Cost of butting the crop's leading band against its trailing edge.

    Tiling places column ``period`` immediately after column ``period - 1``, so
    the band starting at ``period`` is exactly what the leading band must
    continue into. Comparing only those two bands resolves the period to the
    pixel, which an overlap-wide average cannot do.
    """
    if period < 8 or period + band > oriented.shape[1]:
        return float("inf")
    leading = oriented[:, :band, :]
    following = oriented[:, period : period + band, :]
    leading_luma, leading_edge = _features(leading)
    following_luma, following_edge = _features(following)
    return float(
        0.4
        * np.mean(np.abs(leading_luma - following_luma), dtype=np.float32)
        / 255.0
        + 0.6
        * np.mean(np.abs(leading_edge - following_edge), dtype=np.float32)
        / 64.0
    )


def _refine_period(
    oriented: np.ndarray,
    raw_period: int,
    search_min: int,
    search_max: int,
) -> tuple[int, float]:
    """Choose the manual guide line around the darkest Difference join.

    First find the true local minimum, widening the search when that minimum is
    still sitting on a window edge.  A human eraser does not then jump back to
    the single darkest pixel if the next few guide positions look equally
    black: it keeps moving outward and stops at the last position on that dark
    plateau.  Choosing the rightmost contiguous near-minimum preserves more of
    the visible top-left artwork and reproduces the author's manual crop layout.
    """
    band = min(_join_band_width(int(oriented.shape[1])),
               max(8,int(oriented.shape[1])-raw_period-_JOIN_REFINE_RADIUS))
    low = raw_period - _JOIN_REFINE_RADIUS
    high = raw_period + _JOIN_REFINE_RADIUS
    candidates: list[int] = []
    costs: list[float] = []
    minimum_index = 0
    leading_luma, leading_edge = _features(oriented[:, :band, :])
    cached_costs: dict[int, float] = {}

    def join(period):
        if period not in cached_costs:
            luma, edge = _features(oriented[:, period:period+band, :])
            cached_costs[period] = float(
                .4 * np.mean(np.abs(leading_luma-luma), dtype=np.float32)/255.
                + .6 * np.mean(np.abs(leading_edge-edge), dtype=np.float32)/64.)
        return cached_costs[period]

    for _ in range(_JOIN_REFINE_MAX_STEPS):
        low = max(search_min, low)
        high = min(search_max, high)
        candidates = [
            period
            for period in range(low, high + 1)
            if period + band <= oriented.shape[1]
        ]
        if not candidates:
            raise PeriodicTTPError(
                "检测到的周期重叠过窄，无法可靠细化裁回边界。"
            )
        costs = [join(period) for period in candidates]
        minimum_index = int(np.argmin(costs))
        minimum_period = int(candidates[minimum_index])
        if candidates[0] < minimum_period < candidates[-1]:
            break
        if minimum_period <= candidates[0] and low > search_min:
            low -= _JOIN_REFINE_RADIUS
        elif minimum_period >= candidates[-1] and high < search_max:
            high += _JOIN_REFINE_RADIUS
        else:
            break

    minimum_cost = float(costs[minimum_index])
    tolerance = max(
        _JOIN_PLATEAU_ABSOLUTE_FLOOR,
        abs(minimum_cost) * _JOIN_PLATEAU_RELATIVE_TOLERANCE,
    )
    plateau_limit = minimum_cost + tolerance

    # Only walk through the contiguous dark plateau to the right.  A second,
    # unrelated low-cost valley must not drag the crop line across the image.
    chosen_index = minimum_index
    for index in range(minimum_index + 1, len(candidates)):
        if float(costs[index]) > plateau_limit:
            break
        chosen_index = index

    return int(candidates[chosen_index]), float(costs[chosen_index])

def detect_period(
    image: np.ndarray,
    axis: Axis,
) -> PeriodDetection:
    """Detect one periodic displacement without using an expansion ratio."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    return measure_period(image, axis)


def measure_period(image: np.ndarray, axis: Axis) -> PeriodDetection:
    """Measure a period using batched difference scores and join refinement."""
    if image.ndim != 3 or image.shape[2] < 3:
        raise PeriodicTTPError("周期检测需要 RGB 图像。")

    oriented = _oriented(image, axis)
    full_length = int(oriented.shape[1])
    search_min, search_max = _search_bounds(full_length)

    coarse_step = max(
        1,
        int(np.ceil(max(oriented.shape[:2]) / _MAX_COARSE_SIDE)),
    )
    coarse = oriented[::coarse_step, ::coarse_step, :]
    coarse_gray, coarse_edge = _features(coarse)
    coarse_min = max(2, int(np.floor(search_min / coarse_step)))
    coarse_max = min(
        coarse_gray.shape[1] - 2,
        int(np.ceil(search_max / coarse_step)),
    )
    from .acceleration import difference_scores
    coarse_periods = np.arange(coarse_min, coarse_max+1, dtype=np.int32)
    coarse_scores = list(zip(difference_scores(coarse_gray,coarse_edge,coarse_periods,minimum_overlap=2).tolist(),
                            coarse_periods.tolist()))
    coarse_candidates = _select_distinct_candidates(
        coarse_scores,
        count=8,
        separation=max(2, int(round(coarse_gray.shape[1] * 0.015))),
    )
    # Smooth artwork can crowd all global candidates into short, visually
    # similar shifts. Retain one candidate from every part of the search range
    # as well; the fine full-width Difference score still chooses the winner.
    bin_count = 12
    bin_span = max(1, coarse_max - coarse_min + 1)
    for index in range(bin_count):
        low = coarse_min + (bin_span * index) // bin_count
        high = coarse_min + (bin_span * (index + 1)) // bin_count
        candidates_in_bin = [
            item for item in coarse_scores if low <= item[1] < high
        ]
        if candidates_in_bin:
            candidate = min(candidates_in_bin)[1]
            if candidate not in coarse_candidates:
                coarse_candidates.append(candidate)
    if not coarse_candidates:
        raise PeriodicTTPError("没有找到可比较的周期重叠区域。")

    row_step = max(
        1,
        int(np.ceil(oriented.shape[0] / _MAX_FINE_ROWS)),
    )
    fine_view = oriented[::row_step, :, :]
    fine_gray, fine_edge = _features(fine_view)
    fine_scores: dict[int, float] = {}
    radius = max(4, coarse_step * 3)
    for coarse_period in coarse_candidates:
        approximate = coarse_period * coarse_step
        start = max(search_min, approximate - radius)
        stop = min(search_max, approximate + radius)
        for period in range(start, stop + 1):
            if period not in fine_scores:
                fine_scores[period] = 0.

    fine_periods = np.array(list(fine_scores), dtype=np.int32)
    information = _directional_information(fine_view)
    fine_periods = fine_periods[_informative_periods(fine_view, fine_periods, information)]
    fine_scores = dict(zip(fine_periods.tolist(),
                          difference_scores(fine_gray,fine_edge,fine_periods).tolist()))

    if not fine_scores:
        raise PeriodicTTPError("周期差值细化失败。")
    minimum_score = min(fine_scores.values())
    # A multiple of a true repeat is also a repeat. Resolve numerically tied
    # hypotheses toward the fundamental rather than a 2x/3x output rectangle.
    equivalent_limit = minimum_score + max(1e-7, minimum_score * 0.02)
    best_raw_period = min(p for p, score in fine_scores.items()
                          if score <= equivalent_limit)
    best_raw_score = float(fine_scores[best_raw_period])

    distinct_distance = max(5, int(round(full_length * 0.025)))
    alternatives = [
        score
        for candidate, score in fine_scores.items()
        if abs(candidate - best_raw_period) >= distinct_distance
    ]
    second_score = min(alternatives) if alternatives else 1.0
    confidence = float(
        np.clip(
            (second_score - best_raw_score) / max(second_score, 1e-8),
            0.0,
            1.0,
        )
    )

    if best_raw_score > _MAX_ACCEPTED_DIFFERENCE:
        direction = "水平" if axis == "x" else "垂直"
        raise PeriodicTTPError(
            f"{direction}方向没有检测到可靠的重复重叠区域。"
        )
    if best_raw_score > 0.08 and confidence < 0.04:
        direction = "水平" if axis == "x" else "垂直"
        raise PeriodicTTPError(
            f"{direction}周期存在多个近似结果，无法可靠自动回位。"
        )

    # The Difference minimum is close but not exact; settle the last few
    # pixels against the join the tiling actually makes.
    band = min(_join_band_width(full_length), full_length - best_raw_period)
    leading = information[:max(0, band - 1)]
    leading_useful = leading > 0
    leading_transitions = leading_useful & ~np.r_[False, leading_useful[:-1]]
    leading_rich = (np.count_nonzero(leading_transitions) >= 2
                    or np.count_nonzero(leading_useful) >= max(4, np.ceil(band * .10)))
    if (not leading_rich
            or float(leading.sum()) < float(information.sum()) * 0.01):
        # A flat leading band has an arbitrary dark plateau: it cannot refine
        # a measured repeat. Retain the full-overlap answer instead of drifting
        # the crop guide into that empty space.
        period = best_raw_period
        join_cost = _join_cost(oriented, period, band)
    else:
        period, join_cost = _refine_period(
            oriented,
            best_raw_period,
            search_min,
            search_max,
        )
    selected_score = float(
        fine_scores.get(
            period,
            _difference_score(fine_gray, fine_edge, period),
        )
    )

    return PeriodDetection(
        axis=axis,
        period=int(period),
        overlap=int(full_length - period),
        score=selected_score,
        confidence=confidence,
        best_raw_period=int(best_raw_period),
        best_raw_score=best_raw_score,
        search_min=search_min,
        search_max=search_max,
        join_cost=join_cost,
    )

def _difference_seam(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find the darkest Difference path, mildly preferring the crop edge.

    Earlier versions forced the path towards a fixed column: the band centre,
    which cut straight through the artwork, or the outer 5%, which pinned the
    path against the crop edge with no room to bend around a motif. Here the
    Difference cost still decides where the path goes, with an added ramp
    scaled by the band's own cost so the same preference applies to any image.
    Everything outside the path is the moved copy, so a path that wanders deep
    into the band silently replaces a wide strip of the crop.
    """
    if first.shape != second.shape:
        raise PeriodicTTPError("差值接缝候选区域尺寸不一致。")
    width = int(first.shape[1])
    if width < 8:
        raise PeriodicTTPError("差值接缝候选区域过窄。")

    margin = max(
        _SEAM_MARGIN_MIN,
        int(round(width * _SEAM_MARGIN_FRACTION)),
    )
    start = max(1, margin)
    stop = min(width - 1, width - margin)
    if stop - start < 3:
        start, stop = 1, width - 1

    first_band = first[:, start:stop, :3]
    second_band = second[:, start:stop, :3]
    first_features = _features(first_band)
    second_features = _features(second_band)
    background_estimate = _dominant_colour(first_band, second_band)
    mismatch = _feature_difference_map(
        first_band,
        second_band,
        avoid_edges=False,
        first_features=first_features,
        second_features=second_features,
    )
    structure = _structure_risk_map(
        first_band, second_band,
        edges=(first_features[1], second_features[1]),
        background_estimate=background_estimate,
    )
    del first_features, second_features
    structure_weight = _structure_cost_weight(
        first_band, second_band, background_estimate=background_estimate,
    )
    path_energy = mismatch + structure_weight * structure

    height, band_width = mismatch.shape
    cost_scale = float(np.median(mismatch))
    preference_scale = _edge_preference_scale(mismatch)
    edge_penalty = _edge_preference_per_pixel(preference_scale)
    ramp = np.arange(band_width, dtype=np.float32) * edge_penalty
    cost = path_energy + ramp[None, :]
    cost[:, 0] += 1000.0
    cost[:, -1] += 1000.0
    path = _minimum_cost_path(cost)
    # The reported error is the Difference cost alone: the preference steered
    # the path but must not inflate how badly the two copies are judged to
    # disagree, because the feather width is derived from that judgement.
    seam_error = mismatch[np.arange(height), path]
    return path + start, seam_error, cost_scale


def _difference_guided_composite(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Erase ``first`` up to the darkest Difference path, then stop.

    ``first`` is the wrapped copy and remains authoritative from the outer crop
    edge up to the path.  ``second`` is the original visible field and remains
    authoritative after the path.  There is deliberately no optical flow,
    geometric warp, colour diffusion or cross-subject averaging: this is the
    pixel equivalent of the author's Photoshop Difference-mode eraser workflow.
    """
    if first.shape != second.shape:
        raise PeriodicTTPError("差值接缝候选区域尺寸不一致。")

    width = int(first.shape[1])
    seam, seam_error, cost_scale = _difference_seam(first, second)
    positions = np.arange(width, dtype=np.int32)[None, :]

    # The manual operation erases one layer and stops on the black Difference
    # corridor.  Keep the crossing pixel from the wrapped copy; everything
    # strictly after it comes from the base.  A hard ownership boundary avoids
    # the half-branch, double-line and half-ball artefacts caused by blending two
    # independently redrawn copies.
    composite = np.where((positions > seam[:, None])[:, :, None], second, first)

    seam_structure, seam_edge = _seam_diagnostic_values(first, second, seam)

    detail = {
        "seam_min": int(np.min(seam)),
        "seam_max": int(np.max(seam)),
        "seam_mean": float(np.mean(seam, dtype=np.float32)),
        "difference_mean": float(np.mean(seam_error, dtype=np.float32)),
        "cost_scale": cost_scale,
        "edge_preference_per_pixel": _edge_preference_per_pixel(cost_scale),
        "structure_mean": float(np.mean(seam_structure, dtype=np.float32)),
        "edge_mean": float(np.mean(seam_edge, dtype=np.float32)),
        "hard_cut_rows": int(first.shape[0]),
        "feather_min": 0,
        "feather_max": 0,
        "offset_mean": 0.0,
        "band_width": width,
        "local_alignment_applied": False,
        "local_alignment_anchor_count": 0,
        "manual_one_sided_erase": True,
    }
    return composite, detail

def _wrap_horizontal_difference(
    image: np.ndarray,
    period: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bring the copy one period right onto the left band of the crop."""
    copy_width = min(int(image.shape[1] - period), int(period))
    if copy_width < 8:
        raise PeriodicTTPError("水平重叠区域过窄，无法回卷修复。")
    moved = image[:, period : period + copy_width, :]
    base = image[:, :copy_width, :]
    repaired, detail = _difference_guided_composite(moved, base)

    wrapped = image.copy()
    wrapped[:, :copy_width, :] = repaired
    return wrapped, detail


def _wrap_vertical_difference(
    image: np.ndarray,
    period: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bring the copy one period below onto the top band of the crop."""
    copy_height = min(int(image.shape[0] - period), int(period))
    if copy_height < 8:
        raise PeriodicTTPError("垂直重叠区域过窄，无法回卷修复。")
    moved = image[period : period + copy_height, :, :]
    base = image[:copy_height, :, :]
    repaired, detail = _difference_guided_composite(
        np.transpose(moved, (1, 0, 2)),
        np.transpose(base, (1, 0, 2)),
    )

    wrapped = image.copy()
    wrapped[:copy_height, :, :] = np.transpose(repaired, (1, 0, 2))
    return wrapped, detail


def _project_period_to_full(
    detection: PeriodDetection,
    preview_length: int,
    oriented_full: np.ndarray,
) -> PeriodDetection:
    """Map a preview period to full pixels and settle it at the real join."""
    full_length = int(oriented_full.shape[1])
    scale = full_length / float(preview_length)
    predicted = int(round(detection.period * scale))
    search_min, search_max = _search_bounds(full_length)
    radius = max(_JOIN_REFINE_RADIUS, int(np.ceil(scale * 2.0)))
    band = _join_band_width(full_length)
    low = max(search_min, predicted - radius)
    high = min(search_max, predicted + radius)
    candidates = [
        value
        for value in range(low, high + 1)
        if value + band <= full_length
    ]
    if not candidates:
        raise PeriodicTTPError("大图周期映射后没有可比较的重叠区域。")
    costs = [_join_cost(oriented_full, value, band) for value in candidates]
    chosen = int(np.argmin(costs))
    period = int(candidates[chosen])
    return PeriodDetection(
        axis=detection.axis,
        period=period,
        overlap=full_length - period,
        score=float(detection.score),
        confidence=float(detection.confidence),
        best_raw_period=predicted,
        best_raw_score=float(detection.best_raw_score),
        search_min=search_min,
        search_max=search_max,
        join_cost=float(costs[chosen]),
    )


def _map_preview_seam(
    preview_seam: np.ndarray,
    full_rows: int,
    row_scale: float,
    column_scale: float,
) -> np.ndarray:
    full_positions = (
        (np.arange(full_rows, dtype=np.float32) + 0.5) / row_scale - 0.5
    )
    mapped = np.interp(
        full_positions,
        np.arange(preview_seam.size, dtype=np.float32),
        preview_seam.astype(np.float32),
    )
    return np.rint((mapped + 0.5) * column_scale - 0.5).astype(np.int32)


def _refine_large_seam(
    first: np.ndarray,
    second: np.ndarray,
    mapped_seam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Refine a preview seam in a narrow full-resolution corridor."""
    if first.shape != second.shape or first.shape[0] != mapped_seam.size:
        raise PeriodicTTPError("大图差值接缝候选区域尺寸不一致。")
    height, width = map(int, first.shape[:2])
    radius = min(
        _LARGE_SEAM_REFINE_RADIUS,
        max(2, (width - 4) // 2),
    )
    if width < 8 or radius < 2:
        raise PeriodicTTPError("大图差值接缝候选区域过窄。")

    centers = np.clip(mapped_seam, radius + 1, width - radius - 2)
    offsets = np.arange(-radius, radius + 1, dtype=np.int32)
    columns = centers[:, None] + offsets[None, :]
    rows = np.arange(height, dtype=np.int32)[:, None]
    first_samples = first[rows, columns, :3].astype(np.float32)
    second_samples = second[rows, columns, :3].astype(np.float32)
    first_luma = np.tensordot(
        first_samples,
        _LUMA_WEIGHTS,
        axes=([2], [0]),
    ).astype(np.float32)
    second_luma = np.tensordot(
        second_samples,
        _LUMA_WEIGHTS,
        axes=([2], [0]),
    ).astype(np.float32)
    first_gy, first_gx = np.gradient(first_luma)
    second_gy, second_gx = np.gradient(second_luma)
    first_edge = np.hypot(first_gx, first_gy).astype(np.float32)
    second_edge = np.hypot(second_gx, second_gy).astype(np.float32)
    colour = np.mean(
        np.abs(first_samples - second_samples),
        axis=2,
        dtype=np.float32,
    ) / 255.0
    mismatch = (
        0.30 * colour
        + 0.25 * np.abs(first_luma - second_luma) / 255.0
        + 0.45 * np.abs(first_edge - second_edge) / 64.0
    ).astype(np.float32)
    mismatch = (
        np.roll(mismatch, 1, axis=1)
        + 2.0 * mismatch
        + np.roll(mismatch, -1, axis=1)
    ) / 4.0
    background_estimate = _dominant_colour(first_samples, second_samples)
    structure = _structure_risk_map(
        first_samples, second_samples, edges=(first_edge, second_edge),
        background_estimate=background_estimate,
    )
    structure_weight = _structure_cost_weight(
        first_samples, second_samples, background_estimate=background_estimate,
    )
    cost_scale = float(np.median(mismatch))
    preference_scale = _edge_preference_scale(mismatch)
    edge_penalty = _edge_preference_per_pixel(preference_scale)
    local_ramp = (
        np.arange(mismatch.shape[1], dtype=np.float32)
        * edge_penalty
    )
    path_energy = mismatch + structure_weight * structure
    path_energy = path_energy + local_ramp[None, :]
    path_energy[:, 0] += 1000.0
    path_energy[:, -1] += 1000.0
    local_path = _minimum_cost_path(path_energy)
    seam = columns[np.arange(height), local_path]
    seam_error = mismatch[np.arange(height), local_path]
    seam_edge = np.maximum(first_edge, second_edge)[
        np.arange(height), local_path
    ]
    seam_structure = structure[np.arange(height), local_path]
    # Large files use the same one-sided eraser semantics as the regular path.
    # No interpolation is performed across structure.
    feather = np.zeros(height, dtype=np.int32)
    detail = {
        "seam_min": int(np.min(seam)),
        "seam_max": int(np.max(seam)),
        "seam_mean": float(np.mean(seam, dtype=np.float32)),
        "difference_mean": float(np.mean(seam_error, dtype=np.float32)),
        "cost_scale": cost_scale,
        "edge_preference_per_pixel": edge_penalty,
        "structure_mean": float(np.mean(seam_structure, dtype=np.float32)),
        "hard_cut_rows": int(np.count_nonzero(feather == 0)),
        "feather_min": int(np.min(feather)),
        "feather_max": int(np.max(feather)),
        "offset_mean": 0.0,
        "band_width": width,
        "full_resolution_refine_radius": radius,
    }
    return seam.astype(np.int32), feather, detail


def _apply_large_seam(
    target: np.ndarray,
    moved: np.ndarray,
    seam: np.ndarray,
    feather: np.ndarray,
) -> None:
    """Composite directly into a uint8 target without a full float32 band."""
    width = int(target.shape[1])
    for row in range(target.shape[0]):
        center = int(seam[row])
        radius = int(feather[row])
        if radius <= 0:
            split = min(width, max(0, center + 1))
            if split:
                target[row, :split, :] = moved[row, :split, :]
            continue
        low = max(0, center - radius)
        high = min(width, center + radius + 1)
        if low:
            target[row, :low, :] = moved[row, :low, :]
        if high > low:
            positions = np.arange(low, high, dtype=np.float32)
            values = np.clip(
                (positions - float(center - radius)) / max(2.0 * radius, 1.0),
                0.0,
                1.0,
            )
            alpha = (0.5 - 0.5 * np.cos(np.pi * values))[:, None]
            mixed = (
                moved[row, low:high, :].astype(np.float32) * (1.0 - alpha)
                + target[row, low:high, :].astype(np.float32) * alpha
            )
            target[row, low:high, :] = np.clip(
                np.rint(mixed), 0, 255
            ).astype(np.uint8)


def _large_preview_seam(
    first: np.ndarray,
    second: np.ndarray,
    full_rows: int,
    row_scale: float,
    column_scale: float,
) -> np.ndarray:
    preview_seam, _, _ = _difference_seam(first, second)
    return _map_preview_seam(
        preview_seam,
        full_rows,
        row_scale,
        column_scale,
    )


def _restore_large_uint8(
    source: np.ndarray,
    preview: np.ndarray,
    progress_callback: ProgressCallback | None = None, workspace=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Restore a large image with preview analysis and uint8 full-res output."""
    full_height, full_width = map(int, source.shape[:2])
    preview_height, preview_width = map(int, preview.shape[:2])
    scale_x = full_width / float(preview_width)
    scale_y = full_height / float(preview_height)

    _report_progress(progress_callback, 15, "horizontal_detection", "正在检测大图水平周期…")
    failed_axes: set[Axis] = set()
    horizontal: PeriodDetection | None = None
    vertical: PeriodDetection | None = None
    try:
        preview_x = detect_period(preview, "x")
        horizontal = _project_period_to_full(
            preview_x,
            preview_width,
            source,
        )
    except AccelerationError:
        raise
    except PeriodicTTPError:
        failed_axes.add("x")
    _report_progress(progress_callback, 35, "vertical_detection", "正在检测大图垂直周期…")
    try:
        preview_y = detect_period(preview, "y")
        vertical = _project_period_to_full(
            preview_y,
            preview_height,
            np.transpose(source, (1, 0, 2)),
        )
    except AccelerationError:
        raise
    except PeriodicTTPError:
        failed_axes.add("y")
    if failed_axes:
        _raise_missing_periods(failed_axes)
    assert horizontal is not None and vertical is not None

    preview_period_x = int(np.clip(
        round(horizontal.period / scale_x), 8, preview_width - 8
    ))
    preview_copy_width = min(
        preview_width - preview_period_x,
        preview_period_x,
    )
    copy_width = min(full_width - horizontal.period, horizontal.period)
    if preview_copy_width < 8 or copy_width < 8:
        raise PeriodicTTPError("水平重叠区域过窄，无法进行大图回卷。")
    preview_moved_x = preview[
        :, preview_period_x : preview_period_x + preview_copy_width, :
    ]
    preview_base_x = preview[:, :preview_copy_width, :]
    mapped_x = _large_preview_seam(
        preview_moved_x,
        preview_base_x,
        full_height,
        scale_y,
        copy_width / float(preview_copy_width),
    )

    _report_progress(progress_callback, 58, "horizontal_wrap", "正在细化并合成全分辨率水平接缝…")
    moved_x = source[
        :, horizontal.period : horizontal.period + copy_width, :3
    ]
    base_x = source[:, :copy_width, :3]
    seam_x, feather_x, detail_x = _refine_large_seam(
        moved_x, base_x, mapped_x
    )
    repaired_horizontal = (source[:, : horizontal.period, :3].copy() if workspace is None
                           else workspace.copy(source[:, :horizontal.period, :3]))
    _apply_large_seam(
        repaired_horizontal[:, :copy_width, :],
        moved_x,
        seam_x,
        feather_x,
    )

    # Measure the vertical seam on the same horizontally repaired preview that
    # the full-resolution vertical pass receives.
    preview_horizontal, _ = _wrap_horizontal_difference(
        preview,
        preview_period_x,
    )
    preview_period_y = int(np.clip(
        round(vertical.period / scale_y), 8, preview_height - 8
    ))
    preview_copy_height = min(
        preview_height - preview_period_y,
        preview_period_y,
    )
    copy_height = min(full_height - vertical.period, vertical.period)
    if preview_copy_height < 8 or copy_height < 8:
        raise PeriodicTTPError("垂直重叠区域过窄，无法进行大图回卷。")
    preview_moved_y = np.transpose(
        preview_horizontal[
            preview_period_y : preview_period_y + preview_copy_height,
            :preview_period_x,
            :,
        ],
        (1, 0, 2),
    )
    preview_base_y = np.transpose(
        preview_horizontal[:preview_copy_height, :preview_period_x, :],
        (1, 0, 2),
    )
    mapped_y = _large_preview_seam(
        preview_moved_y,
        preview_base_y,
        horizontal.period,
        scale_x,
        copy_height / float(preview_copy_height),
    )

    _report_progress(progress_callback, 78, "vertical_wrap", "正在细化并合成全分辨率垂直接缝…")
    moved_y = np.transpose(
        repaired_horizontal[
            vertical.period : vertical.period + copy_height,
            : horizontal.period,
            :,
        ],
        (1, 0, 2),
    )
    cut=repaired_horizontal[:vertical.period,:horizontal.period,:]
    output=cut.copy() if workspace is None else workspace.copy(cut)
    target_y = np.transpose(output[:copy_height, :, :], (1, 0, 2))
    seam_y, feather_y, detail_y = _refine_large_seam(
        moved_y,
        target_y,
        mapped_y,
    )
    _apply_large_seam(target_y, moved_y, seam_y, feather_y)
    _report_progress(progress_callback, 90, "crop", "正在完成全分辨率周期裁切…")

    phase_detail = {
        "phase_optimized": False,
        "phase_shift_x": 0,
        "phase_shift_y": 0,
        "phase_skipped_reason": "preserve_visible_top_left_layout",
    }

    metadata = {
        "source_width": full_width,
        "source_height": full_height,
        "output_width": int(horizontal.period),
        "output_height": int(vertical.period),
        "period_x": int(horizontal.period),
        "period_y": int(vertical.period),
        "overlap_x": int(horizontal.overlap),
        "overlap_y": int(vertical.overlap),
        "feather_x": int(detail_x["feather_max"]),
        "feather_y": int(detail_y["feather_max"]),
        "wrap_feather_x": int(detail_x["feather_max"]),
        "wrap_feather_y": int(detail_y["feather_max"]),
        "eraser_hardness": 30,
        "horizontal_seam": detail_x,
        "vertical_seam": detail_y,
        "horizontal_wrap_seam": detail_x,
        "vertical_wrap_seam": detail_y,
        "horizontal_detection": asdict(horizontal),
        "vertical_detection": asdict(vertical),
        "workflow": "manual_difference_erase_wrap_crop",
        "large_image_mode": True,
        "preview_width": preview_width,
        "preview_height": preview_height,
        "preview_scale_x": scale_x,
        "preview_scale_y": scale_y,
        **phase_detail,
    }
    return output, metadata

def restore_array_auto(
    image: np.ndarray,
    progress_callback: ProgressCallback | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect both periods, repair the two wrap joins, and crop."""
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    if image.ndim != 3 or image.shape[2] < 3:
        raise PeriodicTTPError("自动回位需要 RGB 图像。")
    if min(image.shape[:2]) < 32:
        raise PeriodicTTPError("当前图像过小，无法自动检测四方周期。")

    source = (image[:, :, :3] if image.dtype == np.uint8
              else image[:, :, :3].astype(np.float32, copy=False))

    _report_progress(
        progress_callback,
        15,
        "horizontal_detection",
        "正在检测水平周期…",
    )
    failed_axes: set[Axis] = set()
    horizontal_detection: PeriodDetection | None = None
    vertical_detection: PeriodDetection | None = None
    try:
        horizontal_detection = detect_period(source, "x")
    except AccelerationError:
        raise
    except PeriodicTTPError:
        failed_axes.add("x")

    _report_progress(
        progress_callback,
        35,
        "vertical_detection",
        "正在检测垂直周期…",
    )
    # Both periods are measured on the untouched field. Earlier versions
    # flattened the horizontal join first, which shifted the vertical
    # measurement and stacked every error onto one seam.
    try:
        vertical_detection = detect_period(source, "y")
    except AccelerationError:
        raise
    except PeriodicTTPError:
        failed_axes.add("y")
    if failed_axes:
        _raise_missing_periods(failed_axes)
    assert horizontal_detection is not None and vertical_detection is not None

    _report_progress(
        progress_callback,
        58,
        "horizontal_wrap",
        "正在沿差值最低路径回卷右侧内容…",
    )
    wrapped_horizontal, horizontal_seam = _wrap_horizontal_difference(
        source,
        horizontal_detection.period,
    )

    _report_progress(
        progress_callback,
        78,
        "vertical_wrap",
        "正在沿差值最低路径回卷下方内容…",
    )
    wrapped_vertical, vertical_seam = _wrap_vertical_difference(
        wrapped_horizontal,
        vertical_detection.period,
    )

    _report_progress(
        progress_callback,
        90,
        "crop",
        "正在裁切到检测周期…",
    )
    output = wrapped_vertical[
        : vertical_detection.period,
        : horizontal_detection.period,
        :,
    ]
    phase_detail = {
        "phase_optimized": False,
        "phase_shift_x": 0,
        "phase_shift_y": 0,
        "phase_skipped_reason": "preserve_visible_top_left_layout",
    }
    metadata = {
        "source_width": int(image.shape[1]),
        "source_height": int(image.shape[0]),
        "output_width": int(horizontal_detection.period),
        "output_height": int(vertical_detection.period),
        "period_x": int(horizontal_detection.period),
        "period_y": int(vertical_detection.period),
        "overlap_x": int(horizontal_detection.overlap),
        "overlap_y": int(vertical_detection.overlap),
        "feather_x": int(horizontal_seam["feather_max"]),
        "feather_y": int(vertical_seam["feather_max"]),
        "wrap_feather_x": int(horizontal_seam["feather_max"]),
        "wrap_feather_y": int(vertical_seam["feather_max"]),
        "eraser_hardness": 30,
        "horizontal_seam": horizontal_seam,
        "vertical_seam": vertical_seam,
        "horizontal_wrap_seam": horizontal_seam,
        "vertical_wrap_seam": vertical_seam,
        "horizontal_detection": asdict(horizontal_detection),
        "vertical_detection": asdict(vertical_detection),
        "workflow": "manual_difference_erase_wrap_crop",
        **phase_detail,
    }
    return output, metadata


def _detect_horizontal_large(image, preview):
    """Shared 05 preview/project detector, using caller-owned decoded pixels."""
    try:detection=detect_period(preview,'x')
    except AccelerationError:
        raise
    except PeriodicTTPError:_raise_missing_periods({'x'})
    return _project_period_to_full(detection,preview.shape[1],image)


def detect_horizontal_image(
    input_path: str | Path,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Detect placement for Photoshop's horizontal comparison, without repair.

    Reuse the existing period detector (including its large-image path). A
    vertical period is deliberately not required for this one-axis experiment.
    """
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    source_path = Path(input_path).resolve()
    _report_progress(progress_callback, 10, "load", "正在读取图像…")
    width, height, _ = _inspect_image(source_path)
    if min(width, height) < 32:
        raise PeriodicTTPError("图片过小：宽度和高度至少需要 32 像素。")
    large_image_mode = width * height >= _LARGE_IMAGE_THRESHOLD_PIXELS
    _report_progress(progress_callback, 20, "detect_x", "正在检测左右周期…")
    if large_image_mode:
        import tempfile
        from .large_workspace import LargeWorkspace
        with LargeWorkspace(Path(tempfile.gettempdir()),width*height) as workspace:
            image=workspace.load(source_path,width,height)
            preview=workspace.preview(image)
            detection=_detect_horizontal_large(image,preview)
    else:
        image, _ = _load_rgb(source_path)
        try:
            detection = detect_period(np.asarray(image, dtype=np.float32), "x")
        except AccelerationError:
            raise
        except PeriodicTTPError:
            _raise_missing_periods({"x"})
        finally:
            image.close()
    _report_progress(progress_callback, 65, "placed", "左右周期已确定，准备交给 Photoshop…")
    return {
        "input_path": str(source_path),
        "source_width": width,
        "source_height": height,
        "period_x": detection.period,
        "overlap_x": detection.overlap,
        "horizontal_detection": asdict(detection),
        "large_image_mode": large_image_mode,
    }


def _auto_restore_image_impl(
    input_path: str | Path,
    output_path: str | Path,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Restore one expanded image and save a flattened period-sized PNG."""
    source_path = Path(input_path).resolve()
    destination = Path(output_path).resolve()
    _report_progress(
        progress_callback,
        10,
        "load",
        "正在读取图像…",
    )
    width, height, inspected_info = _inspect_image(source_path)
    if width * height >= _LARGE_IMAGE_THRESHOLD_PIXELS:
        from .large_workspace import LargeWorkspace
        with LargeWorkspace(destination.parent,width*height) as workspace:
            image=workspace.load(source_path,width,height)
            preview=workspace.preview(image)
            output_u8,metadata=_restore_large_uint8(image,preview,progress_callback,workspace)
            _report_progress(progress_callback,94,'save','正在分块保存全分辨率裁回结果…')
            workspace.save(output_u8,destination,inspected_info)
            metadata['large_io']=dict(workspace.metadata)
        return {'input_path':str(source_path),'output_path':str(destination),**metadata}
    else:
        image, source_info = _load_rgb(source_path)
        output_array, metadata = restore_array_auto(
            np.asarray(image, dtype=np.uint8),
            progress_callback=progress_callback,
        )
        output_u8 = (output_array if output_array.dtype == np.uint8
                     else np.clip(np.rint(output_array), 0, 255).astype(np.uint8))
    if not source_info:
        source_info = inspected_info
    _report_progress(
        progress_callback,
        94,
        "save",
        "正在保存裁回结果…",
    )
    _save_rgb(
        Image.fromarray(output_u8, mode="RGB"),
        destination,
        source_info,
    )
    return {
        "input_path": str(source_path),
        "output_path": str(destination),
        **metadata,
    }


def auto_restore_image(input_path, output_path, progress_callback=None, backend='auto'):
    # LICENSE_ENTRY_GUARD
    from license_guard import require_license
    require_license()
    from .acceleration import acceleration_session
    with acceleration_session(backend) as acceleration:
        result = _auto_restore_image_impl(input_path,output_path,progress_callback)
        result['acceleration'] = dict(acceleration.info)
        return result
