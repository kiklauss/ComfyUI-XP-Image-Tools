"""Automatic restoration for manually expanded periodic images.

The expanded field is a tiling of one motif in which the generating model may
have redrawn each copy slightly differently. Recovering a seamless tile needs
only three steps:

1. Find the horizontal and vertical period from Difference-mode energy, then
   refine each against the real tiling join so the crop is exactly one period
   wide and tall.
2. Bring the copy one period to the right onto the left band, and the copy one
   period below onto the top band, each along the darkest Difference path, so
   the crop's leading edge continues from its own trailing edge.
3. Crop to the detected horizontal and vertical period.

No expansion ratio, previous task, or metadata is required.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image


class PeriodicTTPError(ValueError):
    """Raised when a reliable horizontal or vertical period cannot be restored."""

    pass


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
_EDGE_PIXEL_PENALTY = 0.0003

# Large-file path. Pillow's default decompression-bomb error starts at roughly
# 179 MP, while a full float32 RGB copy of such an image already needs more
# than 2 GB. Trusted local files therefore use our own explicit 300 MP ceiling
# and switch to preview-guided, uint8 full-resolution processing at 80 MP.
_LARGE_IMAGE_THRESHOLD_PIXELS = 80_000_000
_MAX_TRUSTED_IMAGE_PIXELS = 300_000_000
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
    """Open a user-selected local image under the plugin's own 300 MP cap."""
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
    options: dict[str, Any] = {"compress_level": 6}
    if source_info.get("dpi"):
        options["dpi"] = source_info["dpi"]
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
) -> np.ndarray:
    """Return a normalized Photoshop-Difference-like cost for two bands."""
    first_luma, first_edge = _features(first)
    second_luma, second_edge = _features(second)
    colour_difference = np.mean(
        np.abs(first[:, :, :3] - second[:, :, :3]),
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
    """Pick the nearby period that tiles cleanest at the real join.

    The window keeps widening while the best candidate sits on its boundary. A
    minimum found on the edge only means the search stopped too early: the
    Difference argmin can be a dozen pixels off, and a period a few pixels wrong
    tiles with a straight line across the whole result.
    """
    band = _join_band_width(int(oriented.shape[1]))
    low = raw_period - _JOIN_REFINE_RADIUS
    high = raw_period + _JOIN_REFINE_RADIUS
    best = int(raw_period)
    best_cost = float("inf")
    for _ in range(_JOIN_REFINE_MAX_STEPS):
        low = max(search_min, low)
        high = min(search_max, high)
        candidates = [
            period
            for period in range(low, high + 1)
            if period + band <= oriented.shape[1]
        ]
        if not candidates:
            return int(raw_period), float("inf")
        costs = [_join_cost(oriented, period, band) for period in candidates]
        chosen = int(np.argmin(costs))
        best = int(candidates[chosen])
        best_cost = float(costs[chosen])
        if candidates[0] < best < candidates[-1]:
            break
        if best <= candidates[0] and low > search_min:
            low -= _JOIN_REFINE_RADIUS
        elif best >= candidates[-1] and high < search_max:
            high += _JOIN_REFINE_RADIUS
        else:
            break
    return best, best_cost

def detect_period(
    image: np.ndarray,
    axis: Axis,
) -> PeriodDetection:
    """Detect one periodic displacement without using an expansion ratio."""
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
    coarse_scores = [
        (
            _difference_score(coarse_gray, coarse_edge, shift),
            shift,
        )
        for shift in range(coarse_min, coarse_max + 1)
    ]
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
                fine_scores[period] = _difference_score(
                    fine_gray,
                    fine_edge,
                    period,
                )

    if not fine_scores:
        raise PeriodicTTPError("周期差值细化失败。")
    best_raw_period = min(fine_scores, key=fine_scores.get)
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
    difference = _feature_difference_map(
        first_band,
        second_band,
        avoid_edges=True,
    )

    height, band_width = difference.shape
    cost_scale = float(np.median(difference))
    ramp = np.arange(band_width, dtype=np.float32) * _EDGE_PIXEL_PENALTY
    cost = difference + ramp[None, :]
    cost[:, 0] += 1000.0
    cost[:, -1] += 1000.0
    path = _minimum_cost_path(cost)
    # The reported error is the Difference cost alone: the preference steered
    # the path but must not inflate how badly the two copies are judged to
    # disagree, because the feather width is derived from that judgement.
    seam_error = difference[np.arange(height), path]
    return path + start, seam_error, cost_scale


def _difference_guided_composite(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Composite ``first`` over ``second`` along the darkest Difference path.

    Two repairs happen at once. The residual colour step across the seam is
    diffused into ``second`` — the band's interior, away from the crop edge — so
    it decays to nothing before either boundary, which removes the visible 断层
    between copies the model redrew differently while leaving the crop's leading
    column exactly as the moved copy drew it. On top of that a soft-eraser alpha
    crosses the path, widened where the surroundings are quiet and kept narrow
    across strong contours.

    2.1.1 pushed the same step outward, into the moved copy, which is why a seam
    near the crop edge then had nowhere to fade and produced a 断层 beside it.
    """
    if first.shape != second.shape:
        raise PeriodicTTPError("差值接缝候选区域尺寸不一致。")
    width = int(first.shape[1])
    seam, seam_error, cost_scale = _difference_seam(first, second)
    rows = np.arange(first.shape[0], dtype=np.int32)

    room_outward = seam.astype(np.float32)
    room_inward = (width - 1 - seam).astype(np.float32)
    room = np.minimum(room_outward, room_inward)
    positions = np.arange(width, dtype=np.float32)[None, :]

    _, first_edge = _features(first)
    _, second_edge = _features(second)
    seam_edge = np.maximum(first_edge, second_edge)[
        rows,
        np.clip(seam, 0, width - 1),
    ]
    feather = _FEATHER_MAX / (
        1.0
        + seam_edge.astype(np.float32) / 26.0
        + seam_error.astype(np.float32) * 2.0
    )
    feather = np.clip(
        np.rint(np.minimum(feather, room * 0.5)),
        1.0,
        _FEATHER_MAX,
    )

    # The offset is carried inward only, and only locally. Column 0 continues
    # directly from the crop's trailing edge and must stay untouched; the far
    # end of the band must stay the untouched base, because the columns past it
    # are base too and residue there would move the step outward instead of
    # removing it. Halving the room inside the seam keeps a clean zero margin at
    # that end while leaving wide bands — where the local reach is the binding
    # limit anyway — unaffected.
    values = (
        positions
        - (seam[:, None].astype(np.float32) - feather[:, None])
    ) / np.maximum(2.0 * feather[:, None], 1.0)
    values = np.clip(values, 0.0, 1.0)
    alpha = (
        0.5 - 0.5 * np.cos(np.pi * values)
    )[:, :, None].astype(np.float32)
    composite = first * (1.0 - alpha) + second * alpha

    detail = {
        "seam_min": int(np.min(seam)),
        "seam_max": int(np.max(seam)),
        "seam_mean": float(np.mean(seam, dtype=np.float32)),
        "difference_mean": float(np.mean(seam_error, dtype=np.float32)),
        "cost_scale": cost_scale,
        "feather_min": int(np.min(feather)),
        "feather_max": int(np.max(feather)),
        "offset_mean": 0.0,
        "band_width": width,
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
    difference = (
        0.30 * colour
        + 0.25 * np.abs(first_luma - second_luma) / 255.0
        + 0.45 * np.abs(first_edge - second_edge) / 64.0
        + 0.35 * np.maximum(first_edge, second_edge) / 255.0
    ).astype(np.float32)
    difference = (
        np.roll(difference, 1, axis=1)
        + 2.0 * difference
        + np.roll(difference, -1, axis=1)
    ) / 4.0
    difference[:, 0] += 1000.0
    difference[:, -1] += 1000.0
    local_path = _minimum_cost_path(difference)
    seam = columns[np.arange(height), local_path]
    seam_error = difference[np.arange(height), local_path]
    seam_edge = np.maximum(first_edge, second_edge)[
        np.arange(height), local_path
    ]
    room = np.minimum(seam, width - 1 - seam).astype(np.float32)
    feather = _FEATHER_MAX / (
        1.0 + seam_edge / 26.0 + seam_error * 2.0
    )
    feather = np.clip(
        np.rint(np.minimum(feather, room * 0.5)),
        1.0,
        _FEATHER_MAX,
    ).astype(np.int32)
    detail = {
        "seam_min": int(np.min(seam)),
        "seam_max": int(np.max(seam)),
        "seam_mean": float(np.mean(seam, dtype=np.float32)),
        "difference_mean": float(np.mean(seam_error, dtype=np.float32)),
        "cost_scale": float(np.median(difference)),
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
    progress_callback: ProgressCallback | None = None,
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
    repaired_horizontal = source[:, : horizontal.period, :3].copy()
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
    output = repaired_horizontal[
        : vertical.period, : horizontal.period, :
    ].copy()
    target_y = np.transpose(output[:copy_height, :, :], (1, 0, 2))
    seam_y, feather_y, detail_y = _refine_large_seam(
        moved_y,
        target_y,
        mapped_y,
    )
    _apply_large_seam(target_y, moved_y, seam_y, feather_y)
    _report_progress(progress_callback, 90, "crop", "正在完成全分辨率周期裁切…")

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
        "workflow": "preview_guided_full_resolution_uint8_wrap_crop",
        "large_image_mode": True,
        "preview_width": preview_width,
        "preview_height": preview_height,
        "preview_scale_x": scale_x,
        "preview_scale_y": scale_y,
    }
    return output, metadata

def restore_array_auto(
    image: np.ndarray,
    progress_callback: ProgressCallback | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect both periods, repair the two wrap joins, and crop."""
    if image.ndim != 3 or image.shape[2] < 3:
        raise PeriodicTTPError("自动回位需要 RGB 图像。")
    if min(image.shape[:2]) < 32:
        raise PeriodicTTPError("当前图像过小，无法自动检测四方周期。")

    if int(image.shape[0]) * int(image.shape[1]) >= _LARGE_IMAGE_THRESHOLD_PIXELS:
        if image.dtype == np.uint8:
            source_u8 = np.ascontiguousarray(image[:, :, :3])
        else:
            source_u8 = np.clip(
                np.rint(image[:, :, :3]),
                0,
                255,
            ).astype(np.uint8)
        preview_image = Image.fromarray(source_u8, mode="RGB")
        preview_image.thumbnail(
            (_LARGE_PREVIEW_MAX_SIDE, _LARGE_PREVIEW_MAX_SIDE),
            Image.Resampling.LANCZOS,
        )
        preview = np.asarray(preview_image, dtype=np.float32)
        return _restore_large_uint8(
            source_u8,
            preview,
            progress_callback=progress_callback,
        )

    source = image[:, :, :3].astype(np.float32, copy=False)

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
        "workflow": "adaptive_edge_local_eraser_wrap_crop",
    }
    return output, metadata


def auto_restore_image(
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
        preview = _load_large_preview(source_path)
        image, source_info = _open_trusted_rgb(source_path)
        output_u8, metadata = _restore_large_uint8(
            np.asarray(image, dtype=np.uint8),
            preview,
            progress_callback=progress_callback,
        )
    else:
        image, source_info = _load_rgb(source_path)
        output_array, metadata = restore_array_auto(
            np.asarray(image, dtype=np.float32),
            progress_callback=progress_callback,
        )
        output_u8 = np.clip(np.rint(output_array), 0, 255).astype(np.uint8)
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
