"""Fast source-selecting restoration with row-monotone, lateral-sweep seams.

The search never walks backwards along its main axis. Within a row it may
travel sideways; every crossed boundary contributes to its energy. This is
linear-time dynamic programming per candidate, not the four-direction graph
cut. RGB pixels are selected without feathering, warping, or colour synthesis.
"""
from __future__ import annotations
from .acceleration import AccelerationError
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from numba import njit
from PIL import Image
from .core import PeriodicTTPError
from .auto_restore import measure_period as detect_period
from .auto_restore import ( _report_progress, _raise_missing_periods,
                           _inspect_image, _open_trusted_rgb, _save_rgb,
                           _project_period_to_full)
from .acceleration import acceleration_session
from .large_workspace import LargeWorkspace, STREAM_THRESHOLD
from .resources import MAX_INPUT_PIXELS, MAX_OVERLAP_PIXELS, overlap_advice


@njit(cache=True, nogil=True)
def _row_sweep(cost, back, anchor=-1):
    """Shortest down/left/right dual-lattice path; horizontal ports are closed."""
    h,w=cost.shape;stride=w-1
    margin=min(16,max(1,w//10))
    distance=np.full(stride,np.inf,np.float64)
    if anchor<0:
        for x in range(margin-1,w-margin):distance[x]=0.
    else:distance[anchor-1]=0.
    back[0,:]=0
    for y in range(1,h+1):
        for x in range(stride):
            distance[x]+=np.float64(np.float32((cost[y-1,x]+cost[y-1,x+1])*.5))
            back[y,x]=1
        if y<h:
            for x in range(1,stride):
                candidate=distance[x-1]+np.float64(np.float32((cost[y-1,x]+cost[y,x])*.5))
                if candidate<distance[x]:distance[x]=candidate;back[y,x]=2
            for x in range(stride-2,-1,-1):
                candidate=distance[x+1]+np.float64(np.float32((cost[y-1,x+1]+cost[y,x+1])*.5))
                if candidate<distance[x]:distance[x]=candidate;back[y,x]=3
    end=anchor-1
    if anchor<0:
        end=margin-1
        for x in range(margin,w-margin):
            if distance[x]<distance[end]:end=x
    energy=distance[end]
    path=np.empty(h,np.int32)
    y=h;x=end;lateral=0
    while y>0:
        direction=back[y,x]
        if direction==1:path[y-1]=x+1;y-=1
        elif direction==2:x-=1;lateral+=1
        else:x+=1;lateral+=1
    return path,energy,lateral


def _difference_cost(first, second, periodic_rows=False, workspace=None):
    import cv2 as cv
    h,w=first.shape[:2]
    out=np.empty((h,w),np.float32) if workspace is None else workspace.empty((h,w),np.float32)
    rows=max(8,min(256,262144//max(w,1)))
    for start in range(0,h,rows):
        end=min(h,start+rows)
        if periodic_rows:
            indices=np.arange(start-3,end+3)%h
            a=first[indices].astype(np.float32);b=second[indices].astype(np.float32);offset=3
        else:
            lo=max(0,start-3);hi=min(h,end+3)
            a=first[lo:hi].astype(np.float32);b=second[lo:hi].astype(np.float32);offset=start-lo
        a=cv.GaussianBlur(a,(7,7),.65);b=cv.GaussianBlur(b,(7,7),.65)
        np.subtract(a,b,out=a);np.abs(a,out=a)
        difference=a[offset:offset+end-start].mean(axis=2)
        out[start:end]=.02+difference*difference
    return out


def _choose_path(cost, closed=False, workspace=None):
    if cost.ndim!=2 or min(cost.shape)<2:
        raise PeriodicTTPError('增强接缝的重叠区域过窄。')
    # Strip validation avoids a second full-band boolean temporary on large files.
    for start in range(0,len(cost),256):
        block=cost[start:start+256]
        if not np.all(np.isfinite(block)) or np.any(block<=0):
            raise PeriodicTTPError('增强接缝代价必须为有限正数。')
    h,w=cost.shape
    back=(np.empty((h+1,w-1),np.uint8) if workspace is None
          else workspace.empty((h+1,w-1),np.uint8))
    path,lower,lateral=_row_sweep(cost,back)
    candidates=[];chosen=None;searches=1;energy=lower
    if closed:
        first,last=int(path[0]),int(path[-1]);margin=min(16,max(1,w//10))
        straight=np.zeros(w-1,np.float64)
        for start in range(0,h,256):
            block=cost[start:start+256]
            straight+=((block[:,:-1]+block[:,1:])*.5).sum(axis=0,dtype=np.float64)
        candidates=list(dict.fromkeys((first,last,(first+last)//2,
                                      int(np.argmin(straight[margin-1:w-margin]))+margin)))
        if first==last:chosen=first
        else:
            energy=float('inf')
            for anchor in candidates:
                candidate,value,sideways=_row_sweep(cost,back,anchor);searches+=1
                if value<energy:path,energy,lateral,chosen=candidate,value,sideways,anchor
                if energy<=lower+1e-9:break
        if path[0]!=path[-1]:raise PeriodicTTPError('增强上下接缝未闭合，已停止输出。')
    if workspace is not None:workspace.release(back)
    return path,{'solver':'numba_row_monotone_lateral_sweeps','resolution':'full',
                 'closed':bool(closed),'endpoint_candidates':candidates,'chosen_endpoint':chosen,
                 'candidate_searches':searches,'cut_energy':float(energy),'open_lower_bound':float(lower),
                 'lateral_steps':int(lateral),'seam_min':int(path.min()),'seam_max':int(path.max()),
                 'backward_main_axis_travel':False,'global_cylinder_optimum_claimed':False,
                 'boundary_ownership_equal':bool(path[0]==path[-1]) if closed else None}


def _compose_horizontal(source,period,path,workspace=None,*,feather_radius=0):
    h,w=source.shape[:2];overlap=min(w-period,period)
    out=source[:,:period].copy() if workspace is None else workspace.copy(source[:,:period])
    positions=np.arange(overlap)[None,:]
    for start in range(0,h,128):
        stop=min(h,start+128);mask=positions<path[start:stop,None]
        if feather_radius:
            from .seam_feather import ownership_weights
            alpha=ownership_weights(path,overlap,start,stop,feather_radius)
            moved=source[start:stop,period:period+overlap].astype(np.float32)
            original=source[start:stop,:overlap].astype(np.float32)
            out[start:stop,:overlap]=np.clip(np.rint(moved*alpha+original*(1-alpha)),0,255).astype(np.uint8)
        else:
            out[start:stop,:overlap]=np.where(mask[:,:,None],source[start:stop,period:period+overlap],source[start:stop,:overlap])
    return out


def _compose_vertical(source,period,path,workspace=None,*,feather_radius=0):
    h,w=source.shape[:2];overlap=min(h-period,period)
    out=source[:period].copy() if workspace is None else workspace.copy(source[:period])
    if feather_radius:
        from .seam_feather import ownership_weights
        for left in range(0,w,128):
            right=min(w,left+128)
            alpha=ownership_weights(path,overlap,left,right,feather_radius,periodic=True).transpose(1,0,2)
            for start in range(0,overlap,128):
                stop=min(overlap,start+128);weights=alpha[start:stop]
                moved=source[period+start:period+stop,left:right].astype(np.float32)
                original=source[start:stop,left:right].astype(np.float32)
                out[start:stop,left:right]=np.clip(np.rint(moved*weights+original*(1-weights)),0,255).astype(np.uint8)
        return out
    for start in range(0,overlap,128):
        stop=min(overlap,start+128);mask=np.arange(start,stop)[:,None]<path[None,:]
        out[start:stop]=np.where(mask[:,:,None],source[period+start:period+stop],source[start:stop])
    return out


@dataclass
class EnhancedResult:
    image:np.ndarray
    horizontal_path:np.ndarray
    vertical_path:np.ndarray
    metadata:dict


def _restore(source,period_x=None,period_y=None,progress_callback=None,workspace=None,preview=None,*,cost_builder=None):
    if not isinstance(source,np.ndarray) or source.ndim!=3 or source.shape[2]!=3 or source.dtype!=np.uint8 or min(source.shape[:2])<32:
        raise PeriodicTTPError('原算法增强裁回需要至少32×32的RGB uint8图像。')
    h,w=source.shape[:2]
    if h*w>MAX_INPUT_PIXELS:raise PeriodicTTPError('原算法增强裁回输入上限为4亿像素。')
    began=perf_counter();periods={'x':period_x,'y':period_y};detections={};failed=set()
    for axis,size,percent in (('x',w,15),('y',h,35)):
        _report_progress(progress_callback,percent,'detect_'+axis,'正在检测'+('左右' if axis=='x' else '上下')+'周期…')
        if periods[axis] is None:
            try:
                if preview is None:measured=detect_period(source,axis)
                else:
                    measured=detect_period(preview,axis)
                    oriented=source if axis=='x' else source.transpose(1,0,2)
                    measured=_project_period_to_full(measured,preview.shape[1 if axis=='x' else 0],oriented)
                periods[axis]=measured.period;detections[axis]=asdict(measured)
            except AccelerationError:
                raise
            except PeriodicTTPError:failed.add(axis);continue
        value=periods[axis]
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or not 8<=value<=size-8:
            raise PeriodicTTPError('周期须为整数、至少8像素，并留下至少8像素重叠。')
        periods[axis]=int(value)
    if failed:_raise_missing_periods(failed)
    px,py=periods['x'],periods['y'];ox,oy=min(w-px,px),min(h-py,py)
    if max(h*ox,px*oy)>MAX_OVERLAP_PIXELS:raise PeriodicTTPError('每个方向的重叠区最多支持2亿像素。')
    import psutil
    available=int(psutil.virtual_memory().available)
    estimate=(384*1024**2 if workspace else h*px*3+px*py*3+max(h*ox,px*oy)*5+256*1024**2)
    if estimate>available*.70:raise PeriodicTTPError('当前可用内存不足以完成原算法增强裁回，请释放内存后重试。')
    _report_progress(progress_callback,55,'horizontal','正在增强左右接缝，检查横向绕行…')
    build_cost = _difference_cost if cost_builder is None else cost_builder
    cost=build_cost(source[:,px:px+ox],source[:,:ox],workspace=workspace)
    hx,hinfo=_choose_path(cost,workspace=workspace)
    if workspace:workspace.release(cost)
    del cost
    working=_compose_horizontal(source,px,hx,workspace)
    _report_progress(progress_callback,74,'vertical','正在检查上下闭合接缝和交汇区域…')
    cost=build_cost(working[py:py+oy].transpose(1,0,2),working[:oy].transpose(1,0,2),periodic_rows=True,workspace=workspace)
    vy,vinfo=_choose_path(cost,closed=True,workspace=workspace)
    if workspace:workspace.release(cost)
    del cost
    result=_compose_vertical(working,py,vy,workspace)
    if workspace:workspace.release(working)
    corners=result[np.ix_([py-1,0],[px-1,0])]
    if not np.array_equal(corners,source[py-1:py+1,px-1:px+1]):
        raise PeriodicTTPError('四角来源一致性检查失败，已停止输出。')
    metadata={'engine':'independent_enhanced_original','workflow':'horizontal_then_closed_vertical',
              'source_width':w,'source_height':h,'output_width':px,'output_height':py,'period_x':px,'period_y':py,
              'overlap_x':ox,'overlap_y':oy,'output_flattened':True,'output_full_resolution':True,
              'mask_feather_px':0,'colour':{'applied':False,'reason':'source_selection_only'},
              'horizontal_detection':detections.get('x'),'vertical_detection':detections.get('y'),
              'horizontal_seam':hinfo,'vertical_seam':vinfo,'processing_seconds':perf_counter()-began,
              'junction':{'vertical_ownership_equal_at_left_right':bool(vy[0]==vy[-1]),'four_corner_source_patch_equal':True},
              'resources':{'estimated_additional_work_bytes':estimate,'available_memory_bytes':available,
                           'disk_backed_arrays':workspace is not None,'estimate_is_measurement':False},
              'overlap_advice':overlap_advice(w,h,px,py)}
    if workspace:metadata['large_io']=dict(workspace.metadata)
    return EnhancedResult(result,hx,vy,metadata)


def enhanced_restore_array(source,period_x=None,period_y=None,progress_callback=None,backend='auto'):
    with acceleration_session(backend) as acceleration:
        result=_restore(source,period_x,period_y,progress_callback)
        result.metadata['acceleration']=dict(acceleration.info)
        return result


def enhanced_restore_image(input_path,output_path,period_x=None,period_y=None,progress_callback=None,backend='auto'):
    source,output=Path(input_path).resolve(),Path(output_path).resolve();report=output.with_suffix('.json')
    if output.suffix.lower()!='.png':raise PeriodicTTPError('增强裁回结果请使用.png文件名。')
    if output.exists() or report.exists():raise PeriodicTTPError('输出文件已存在，请使用新的文件名。')
    _report_progress(progress_callback,10,'load','正在读取铺开原图…')
    w,h,info=_inspect_image(source)
    if w*h>MAX_INPUT_PIXELS:raise PeriodicTTPError('原算法增强裁回输入上限为4亿像素。')
    output.parent.mkdir(parents=True,exist_ok=True)
    with acceleration_session(backend) as acceleration:
        if w*h>=STREAM_THRESHOLD:
            with LargeWorkspace(output.parent,w*h) as workspace:
                rgb=workspace.load(source,w,h)
                preview=workspace.preview(rgb) if period_x is None or period_y is None else None
                result=_restore(rgb,period_x,period_y,progress_callback,workspace,preview)
                _report_progress(progress_callback,94,'save','正在分块保存全分辨率增强结果…')
                workspace.save(result.image,output,info)
        else:
            image,info=_open_trusted_rgb(source)
            try:result=_restore(np.asarray(image,dtype=np.uint8),period_x,period_y,progress_callback)
            finally:image.close()
            _report_progress(progress_callback,94,'save','正在保存增强裁回结果…')
            _save_rgb(Image.fromarray(result.image),output,info)
        data={**result.metadata,'input_path':str(source),'output_path':str(output),'report_path':str(report),
              'acceleration':dict(acceleration.info)}
    report.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    _report_progress(progress_callback,96,'ready','原算法增强裁回完成，准备打开合并结果…')
    return data
