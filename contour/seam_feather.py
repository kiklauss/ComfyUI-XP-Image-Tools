"""Optional mask feathering after periods and hard seam paths are frozen."""
import numpy as np
from time import perf_counter

FEATHER_RADIUS = 8


def ownership_weights(path, width, start, stop, radius, *, periodic=False):
    """Blur layer ownership, never the artwork; use bounded halo strips."""
    import cv2 as cv
    rows = np.arange(start - radius, stop + radius)
    # The closed solver duplicates its first endpoint at the last pixel.
    # Use that same closed domain so the two ports receive equal soft weights.
    rows = rows % max(1, len(path) - 1) if periodic else np.clip(rows, 0, len(path) - 1)
    hard = (np.arange(width)[None, :] < path[rows, None]).astype(np.float32)
    soft = cv.GaussianBlur(hard, (radius * 2 + 1, radius * 2 + 1),
                          radius / 3., borderType=cv.BORDER_REPLICATE)
    soft = soft[radius:radius + stop - start].copy()
    # Copy ownership stays exact across the two crop ports. This retains the
    # original adjacent source patch at the four tile corners.
    soft[:, 0] = 1.
    soft[:, -1] = 0.
    return soft[:, :, None]


def apply_seam_feather(source, geometry, *, final_image=None, protected=None,
                       workspace=None):
    """Blend the same legal copies at the same paths, keeping all other pixels.

    For the advanced mode, retain its local colour correction by adding only
    the soft-minus-hard source contribution. Recovered whole motifs stay intact.
    """
    from .enhanced_restore import _compose_horizontal, _compose_vertical
    from .resources import check_working_memory
    began = perf_counter()
    px, py = geometry.metadata['period_x'], geometry.metadata['period_y']
    radius = min(FEATHER_RADIUS, max(1, min(px, py) // 8))
    overlap = max(min(source.shape[1] - px, px), min(source.shape[0] - py, py))
    scratch = (128 + 2 * radius) * overlap * 48 + 32 * 1024**2
    additional = scratch if workspace is not None else scratch + (source.shape[0] + py) * px * 3
    resources = check_working_memory(additional, '接缝羽化', 'optional_seam_feather_buffers')
    horizontal = _compose_horizontal(source, px, geometry.horizontal_path,
                                     workspace, feather_radius=radius)
    softened = _compose_vertical(horizontal, py, geometry.vertical_path,
                                 workspace, feather_radius=radius)
    if workspace is not None:
        workspace.release(horizontal)
    del horizontal
    output = geometry.image if final_image is None else final_image
    changed = 0
    for start in range(0, py, 128):
        stop = min(py, start + 128)
        delta = softened[start:stop].astype(np.int16) - geometry.image[start:stop]
        if protected is not None:
            delta[protected[start:stop]] = 0
        result = np.clip(output[start:stop].astype(np.int16) + delta, 0, 255).astype(np.uint8)
        changed += int(np.count_nonzero(np.any(result != output[start:stop], axis=2)))
        output[start:stop] = result
    if workspace is not None:
        workspace.release(softened)
    return {'enabled': True, 'radius_px': radius, 'changed_pixels': changed,
            'method': 'gaussian_layer_ownership_mask', 'periods_and_paths_unchanged': True,
            'closed_ports_consistent': True, 'four_corner_source_patch_unchanged': True,
            'artwork_blurred': False, 'resources': resources,
            'processing_seconds': perf_counter() - began}
