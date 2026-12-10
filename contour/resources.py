"""Preflight budgets for trusted local images; limits are not quality claims."""
from .core import PeriodicTTPError

MAX_INPUT_PIXELS = 400_000_000
MAX_OVERLAP_PIXELS = 200_000_000


def check_working_memory(estimate, operation, scope):
    """Check additional live allocations for one sequential processing stage."""
    import psutil
    available = int(psutil.virtual_memory().available)
    estimate = int(estimate)
    if estimate > available * .70:
        raise PeriodicTTPError(
            f'{operation}预计还需约{estimate / 1024**3:.2f} GiB工作内存，'
            f'当前可用{available / 1024**3:.2f} GiB（保留30%余量）。'
            '内存不足，请关闭其他大图后重试；本次未缩小图片。')
    return {'estimated_additional_work_bytes': estimate,
            'available_memory_bytes': available, 'estimate_scope': scope,
            'reserve_fraction': .30, 'estimate_is_measurement': False,
            'disk_backed_arrays': False}


def check_memory(source_pixels, overlap_pixels, canvas_pixels=0, streamed=False):
    import psutil
    available = int(psutil.virtual_memory().available)
    # Called AFTER decoding and period detection. Those live allocations are
    # already excluded from 'available'; do not count the input/runtime again.
    # Budget the greater of one grid search (cost, 17-byte state, route slack)
    # and RGB results/colour copies plus the two editable canvas masks.
    # A second simultaneous search has its own live budget in seam_graph.py.
    estimate = int(max(overlap_pixels*30,
                       source_pixels*6+overlap_pixels*4+canvas_pixels*2)+256*1024**2)
    if streamed:
        # RGB/cost/canvas arrays are file-backed; reserve the full exact search
        # state, two ownership masks, frontier growth, and strip buffers.
        estimate=int(overlap_pixels*11+640*1024**2)
    if estimate > available*.70:
        raise PeriodicTTPError(
            f'预计还需要约 {estimate/1024**3:.1f} GiB 工作内存，当前可用 {available/1024**3:.1f} GiB；'
            '请关闭其他大图或减小铺开范围后重试。结果未降采样。')
    return {'estimated_additional_work_bytes':estimate, 'available_memory_bytes':available,
            'estimate_scope':'remaining_sequential_work_after_detection',
            'disk_backed_arrays':bool(streamed),
            'estimate_is_measurement':False}


def overlap_advice(width,height,px,py=None):
    ox=width-px
    ratios={'x':ox/width}
    if py is not None:
        ratios['y']=(height-py)/height
    warnings=[]
    if min(ratios.values()) < .10:
        warnings.append('重叠不足铺开后尺寸的 10%，绕开错位轮廓的空间较少，请重点检查接缝。')
    return {'fractions_of_expanded_input':ratios,
            'equivalent_all_sides_percent_x':100*ox/(2*px),
            'equivalent_right_down_percent_x':100*ox/px,
            'quality_guaranteed':False, 'warnings':warnings}
