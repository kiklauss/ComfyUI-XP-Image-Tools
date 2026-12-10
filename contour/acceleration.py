"""Batched Difference scoring, optional CUDA, and explicit fallback reports.

GPU accelerates the measured period-detection bottleneck. The exact grid
search stays on the compiled CPU backend. Never claims end-to-end GPU.
"""
from __future__ import annotations
from contextvars import ContextVar
from contextlib import contextmanager
import warnings
import numpy as np
from numba import njit, prange
from .core import PeriodicTTPError

_active = ContextVar('ttp_acceleration', default=None)


class AccelerationError(PeriodicTTPError):
    """A backend failure must not be relabelled as missing image repeats."""


@njit(cache=True, nogil=True, parallel=True)
def _cpu_scores(gray, edge, periods, minimum_overlap=8):
    h, w = gray.shape
    scores = np.empty(len(periods), np.float64)
    for k in prange(len(periods)):
        p = periods[k]
        overlap = w - p
        if overlap < minimum_overlap:
            scores[k] = np.inf
            continue
        lum, grad = 0., 0.
        for y in range(h):
            for x in range(overlap):
                lum += min(np.float32(abs(gray[y,x]-gray[y,x+p]) / np.float32(255.)), np.float32(.5))
                grad += min(np.float32(abs(edge[y,x]-edge[y,x+p]) / np.float32(64.)), np.float32(1.))
        score = .35 * (lum/(h*overlap)) + .65 * (grad/(h*overlap))
        coverage = overlap / w
        if coverage < .20:
            score *= 1. + (.20-coverage)*.75
        scores[k] = score
    return scores


_SCORE_KERNEL = r'''
extern "C" __global__ void score_shifts(
    const float* g, const float* e, const int* ps, float* out, int h, int w, int tiles) {
    int k=blockIdx.x, tile=blockIdx.y, tid=threadIdx.x;
    int p=ps[k], overlap=w-p, n=h*overlap;
    float a=0.f, b=0.f;
    for(int i=tile*blockDim.x+tid; i<n; i+=tiles*blockDim.x) {
        int row=i/overlap, col=i-row*overlap, j=row*w+col;
        a += fminf(fabsf(g[j]-g[j+p])/255.f, .5f);
        b += fminf(fabsf(e[j]-e[j+p])/64.f, 1.f);
    }
    __shared__ float la[256]; __shared__ float lb[256];
    la[tid]=a; lb[tid]=b; __syncthreads();
    for(int d=128; d>0; d>>=1) {
        if(tid<d) { la[tid]+=la[tid+d]; lb[tid]+=lb[tid+d]; }
        __syncthreads();
    }
    if(tid==0) {
        out[(k*tiles+tile)*2]=la[0]; out[(k*tiles+tile)*2+1]=lb[0];
    }
}
'''


class Acceleration:
    def __init__(self, mode='auto'):
        if mode not in {'auto','cpu','gpu'}:
            raise PeriodicTTPError('加速模式应为 auto、cpu 或 gpu。')
        self.mode = mode
        self.cp = None
        self.checked = False
        self.info = {'requested':mode, 'detection_backend':'cpu_numba',
                     'search_backend':'cpu_numba', 'gpu_used':False, 'fallback_reason':None}

    def _gpu(self, needed):
        if self.mode == 'cpu':
            return None
        if not self.checked:
            self.checked = True
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='CUDA path could not be detected.*',category=UserWarning)
                    import cupy as cp
                if cp.cuda.runtime.getDeviceCount() == 0:
                    raise RuntimeError('未检测到 CUDA 显卡')
                self.cp = cp
                self.kernel = cp.RawKernel(_SCORE_KERNEL, 'score_shifts', options=('--fmad=false',))
            except Exception as exc:
                self.cp = None
                self.info['fallback_reason'] = str(exc)
        if self.cp is not None:
            try:
                free, total = self.cp.cuda.runtime.memGetInfo()
                if needed <= min(512*1024**2, free//4):
                    return self.cp
                self.info['fallback_reason'] = 'GPU 可用显存不足，使用 CPU'
            except Exception as exc:
                self.info['fallback_reason'] = str(exc)
                self.cp = None
        if self.mode == 'gpu':
            raise AccelerationError('GPU 辅助不可用：'+str(self.info['fallback_reason'])+
                '。请重新运行安装插件.bat 自动检查 GPU 组件，或切换自动/CPU。')
        return None

    def scores(self, gray, edge, periods, minimum_overlap=8):
        periods = np.ascontiguousarray(periods,dtype=np.int32)
        g,e = np.ascontiguousarray(gray), np.ascontiguousarray(edge)
        cp = self._gpu(g.nbytes+e.nbytes+len(periods)*128*8)
        if cp is not None:
            try:
                # A task-owned allocator: do not empty ComfyUI/other libraries'
                # global pools. Every batch has a 512 MiB working-space budget.
                pool = cp.cuda.MemoryPool()
                with cp.cuda.using_allocator(pool.malloc):
                    gg,ee,pp = cp.asarray(g),cp.asarray(e),cp.asarray(periods)
                    tiles = min(128,max(1,(g.size+1023)//1024))
                    output = cp.empty((len(periods),tiles,2),cp.float32)
                    self.kernel((len(periods),tiles),(256,),
                        (gg,ee,pp,output,np.int32(g.shape[0]),np.int32(g.shape[1]),np.int32(tiles)))
                    # Tiny final reduction on CPU avoids NVRTC include-path
                    # failures in Windows environments with Chinese paths.
                    sums = cp.asnumpy(output).sum(axis=1,dtype=np.float64)
                    del gg,ee,pp,output
                pool.free_all_blocks()
                overlap = g.shape[1]-periods
                score = (sums[:,0]*.35+sums[:,1]*.65)/(g.shape[0]*overlap)
                coverage = overlap/g.shape[1]
                score *= np.where(coverage<.2,1.+(.2-coverage)*.75,1.)
                score[overlap<minimum_overlap] = np.inf
                self.info.update(detection_backend='cuda_cupy',gpu_used=True,
                                 gpu_version=cp.__version__,gpu_scope='period_difference_scores')
                return score
            except Exception as exc:
                self.info['fallback_reason'] = str(exc)
                self.cp = None
                if self.mode == 'gpu':
                    raise AccelerationError('GPU 计算失败：'+str(exc)+'。请切换自动/CPU重试。') from exc
        return _cpu_scores(g,e,periods,minimum_overlap)


@contextmanager
def acceleration_session(mode='auto'):
    current = _active.get()
    if current is not None:
        yield current
        return
    session = Acceleration(mode)
    token = _active.set(session)
    try:
        yield session
    finally:
        _active.reset(token)


def difference_scores(gray, edge, periods, minimum_overlap=8):
    return (_active.get() or Acceleration('cpu')).scores(gray,edge,periods,minimum_overlap)


def warmup():
    from .fast_grid import grid_path, rasterize
    from .sparse_frontier import grid_path as compact_path
    from .enhanced_restore import _choose_path
    from .coherent_reference import _palette_assign
    g=np.ones((8,8),np.float32)
    _cpu_scores(g,g,np.array([2],np.int32))
    points,_,_=grid_path(g)
    grid_path(g,2)
    rasterize(points,8,8)
    compact_path(g)
    compact_path(g,2,8_000_000,float('inf'))
    _choose_path(g, closed=True)
    _palette_assign(np.zeros((8,8,3),np.float32),np.zeros((6,3),np.float32))
