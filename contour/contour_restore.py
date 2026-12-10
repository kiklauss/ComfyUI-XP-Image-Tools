"""Opt-in contour-aware crop-back candidate; existing modes remain unchanged.

Penalize raw RGB disagreement, nearby disagreements and signed gradient
disagreement before the existing full-resolution lateral-sweep seam search.
Default output keeps source RGB exactly, without warping or recolouring.
Optional mask feathering runs after hard periods and paths have been selected.
Cost filtering never blurs the artwork. This does not repair defects already in
the input or guarantee an unbroken semantic object on arbitrary textures.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from . import enhanced_restore as enhanced
from .acceleration import acceleration_session
from .auto_restore import _inspect_image, _open_trusted_rgb, _save_rgb, _report_progress
from .large_workspace import LargeWorkspace, STREAM_THRESHOLD


def contour_cost(first, second, periodic_rows=False, workspace=None, *, block_rows=128):
    """Float32 cost with bounded temporaries and correct chunk/periodic halos."""
    import cv2 as cv
    if first.shape != second.shape or first.ndim != 3 or first.shape[2] != 3:
        raise ValueError('Contour costs require matching RGB bands')
    if isinstance(block_rows, bool) or not isinstance(block_rows, int) or block_rows < 1:
        raise ValueError('block_rows must be a positive integer')
    h, w = first.shape[:2]
    if min(h,w) < 2:
        raise ValueError('Contour bands must be at least 2 by 2')
    out = np.empty((h,w),np.float32) if workspace is None else workspace.empty((h,w),np.float32)
    halo = 4
    kernel = np.ones((5,5),np.uint8)
    for start in range(0,h,block_rows):
        stop = min(h,start+block_rows)
        if periodic_rows:
            indices = np.arange(start-halo,stop+halo) % h
            a,b = first[indices],second[indices]
            offset = halo
        else:
            lo,hi = max(0,start-halo),min(h,stop+halo)
            a,b = first[lo:hi],second[lo:hi]
            offset = start-lo
        delta = a.astype(np.float32)-b.astype(np.float32)
        raw = np.mean(np.abs(delta),axis=2)
        peak = cv.dilate(raw,kernel)
        neighbourhood = cv.GaussianBlur(raw,(5,5),1.0)
        signed_luma = delta @ np.asarray((.299,.587,.114),np.float32)
        gx = cv.Sobel(signed_luma,cv.CV_32F,1,0,ksize=3,scale=.125)
        gy = cv.Sobel(signed_luma,cv.CV_32F,0,1,ksize=3,scale=.125)
        cost = (.02 + .60*np.mean(delta*delta,axis=2) + .25*peak*peak
                + .15*neighbourhood*neighbourhood + .50*(gx*gx+gy*gy))
        out[start:stop] = cost[offset:offset+stop-start]
    return out


def _mark(result):
    result.metadata.update(engine='contour_source_selection_candidate01',
        cost_model='raw_rgb_neighbourhood_signed_gradient_v1',
        candidate=True, output_geometry_warped=False,
        strict_source_rgb_only=not result.metadata.get('seam_feather', {}).get('changed_pixels', 0),
        output_pixels_blended=bool(result.metadata.get('seam_feather', {}).get('changed_pixels', 0)),
        original_colour_reference_reinserted=False)
    if 'period_selection' in result.metadata:
        result.metadata['engine']='contour_period_selection_candidate02'
    return result


def _restore(source,period_x=None,period_y=None,progress_callback=None,workspace=None,preview=None,*,period_policy='layout',seam_feather=False):
    if period_policy=='layout':
        restore=enhanced._restore
    elif period_policy=='validated':
        from .period_selection import restore_with_period_selection
        restore=restore_with_period_selection
    else:
        raise ValueError('period_policy must be layout or validated')
    result=restore(source,period_x,period_y,progress_callback,workspace,preview,cost_builder=contour_cost)
    if seam_feather:
        from .seam_feather import apply_seam_feather
        detail=apply_seam_feather(source,result,workspace=workspace)
        result.metadata.update(seam_feather=detail,mask_feather_px=detail['radius_px'])
        result.metadata['processing_seconds']+=detail['processing_seconds']
    else:
        result.metadata['seam_feather']={'enabled':False,'radius_px':0,'changed_pixels':0}
    return result


def contour_restore_array(source, period_x=None, period_y=None, progress_callback=None, backend='auto', *, period_policy='layout',seam_feather=False):
    from license_guard import require_license
    require_license()
    with acceleration_session(backend) as accelerator:
        result = _mark(_restore(source,period_x,period_y,progress_callback,period_policy=period_policy,seam_feather=seam_feather))
        result.metadata['acceleration'] = dict(accelerator.info)
        return result


def contour_restore_image(input_path, output_path, progress_callback=None, backend='auto', *, period_policy='layout',seam_feather=False):
    from license_guard import require_license
    require_license()
    source,output = Path(input_path).resolve(),Path(output_path).resolve()
    report = output.with_suffix('.json')
    if output.suffix.lower() != '.png':
        raise ValueError('Contour output must be a PNG')
    if output.exists() or report.exists():
        raise FileExistsError('Output or report already exists; choose a new name')
    w,h,info = _inspect_image(source)
    output.parent.mkdir(parents=True,exist_ok=True)
    with acceleration_session(backend) as accelerator:
        if w*h >= STREAM_THRESHOLD:
            with LargeWorkspace(output.parent,w*h) as workspace:
                rgb = workspace.load(source,w,h)
                preview = workspace.preview(rgb)
                result = _mark(_restore(rgb,progress_callback=progress_callback,
                    workspace=workspace,preview=preview,period_policy=period_policy,seam_feather=seam_feather))
                workspace.save(result.image,output,info)
        else:
            image,info = _open_trusted_rgb(source)
            try:
                result = _mark(_restore(np.asarray(image,dtype=np.uint8),
                    progress_callback=progress_callback,period_policy=period_policy,seam_feather=seam_feather))
            finally:
                image.close()
            _save_rgb(Image.fromarray(result.image),output,info)
        data = {**result.metadata,'input_path':str(source),'output_path':str(output),
                'acceleration':dict(accelerator.info)}
    report.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    _report_progress(progress_callback,96,'ready','轮廓保护候选裁回完成。')
    return data


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--backend',choices=['auto','cpu','gpu'],default='auto')
    parser.add_argument('--period-policy',choices=['layout','validated'],default='layout')
    parser.add_argument('--seam-feather',action='store_true')
    args = parser.parse_args()
    contour_restore_image(args.input,args.output,backend=args.backend,period_policy=args.period_policy,seam_feather=args.seam_feather)
