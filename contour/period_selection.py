"""Conservative, opt-in comparison of nearby period hypotheses.

Scores are RGB source disagreement at internal ownership transitions, not
perceptual quality scores. They do not measure missing semantic structures.
"""
import numpy as np
from time import perf_counter
from . import enhanced_restore as enhanced


def seam_disagreement(source, result):
    """Inspect all internal source transitions with bounded row temporaries."""
    px,py=result.metadata['period_x'],result.metadata['period_y']
    hx,vy=result.horizontal_path,result.vertical_path
    samples=[];skipped=0
    xx=np.arange(px)[None,:]
    for start in range(0,py,128):
        stop=min(py,start+128);yy=np.arange(start,min(py,stop+1))[:,None]
        bottom=yy<vy[None,:]
        labels=2*bottom.astype(np.uint8)+(xx<hx[yy+bottom*py]).astype(np.uint8)
        for axis in (0,1):
            if axis==0:
                ya,xa=np.nonzero(labels[:-1]!=labels[1:])
            else:
                ya,xa=np.nonzero(labels[:stop-start,:-1]!=labels[:stop-start,1:])
            yb,xb=ya+(axis==0),xa+(axis==1)
            la,lb=labels[ya,xa].astype(np.int64),labels[yb,xb].astype(np.int64)
            ya=ya+start;yb=yb+start
            ax,ay=xa+(la%2)*px,ya+(la//2)*py
            bx,by=xa+(lb%2)*px,ya+(lb//2)*py
            ax2,ay2=xb+(la%2)*px,yb+(la//2)*py
            bx2,by2=xb+(lb%2)*px,yb+(lb//2)*py
            valid=(ax2<source.shape[1])&(ay2<source.shape[0])&(bx<source.shape[1])&(by<source.shape[0])
            skipped+=int((~valid).sum())
            ax,ay,bx,by,ax2,ay2,bx2,by2=[a[valid] for a in (ax,ay,bx,by,ax2,ay2,bx2,by2)]
            d1=np.abs(source[ay,ax].astype(np.int16)-source[by,bx].astype(np.int16)).mean(axis=1)
            d2=np.abs(source[ay2,ax2].astype(np.int16)-source[by2,bx2].astype(np.int16)).mean(axis=1)
            samples.append((d1+d2)*.5)
    values=np.concatenate(samples) if samples else np.empty(0)
    n=len(values)
    return {'edges':n,'skipped_edges':skipped,'mean':float(values.mean()) if n else 0.,
            'p99':float(np.percentile(values,99)) if n else 0.,
            'max':float(values.max()) if n else 0.,
            'above20':int((values>20).sum()),
            'fraction_above20':float(np.mean(values>20)) if n else 0.}


def _accept(base, alternative):
    # Require broad non-regression, plus a material average improvement.
    if base['skipped_edges'] or alternative['skipped_edges'] or not base['edges'] or not alternative['edges']:
        return False
    return (alternative['mean'] < base['mean']*.95
            and alternative['p99'] <= base['p99']+1e-9
            and alternative['max'] <= base['max']+1e-9
            and alternative['above20'] <= base['above20']
            and alternative['fraction_above20'] <= base['fraction_above20']+1e-12)


def restore_with_period_selection(source,period_x=None,period_y=None,progress_callback=None,
                                  workspace=None,preview=None,*,cost_builder):
    began=perf_counter()
    base=enhanced._restore(source,period_x,period_y,progress_callback,workspace,preview,cost_builder=cost_builder)
    selected=[base.metadata['period_x'],base.metadata['period_y']]
    trial=selected.copy()
    for index,(axis,provided) in enumerate((('horizontal',period_x),('vertical',period_y))):
        detection=base.metadata.get(axis+'_detection')
        if provided is not None or not detection:
            continue
        raw=int(detection['best_raw_period'])
        size=source.shape[1-index]
        # Large-preview projection does not supply an independent raw hypothesis.
        if 8<=raw<=size-8 and abs(raw-selected[index])<=max(8,round(size*.001)):
            trial[index]=raw
    info={'policy':'nearby_raw_period_with_seam_nonregression_v1','baseline_period':selected,
          'trial_period':trial,'accepted':False,'score_is_perceptual_quality':False,
          'boundary_pixels_in_score':False}
    if trial==selected:
        info['reason']='no_distinct_nearby_unlocked_hypothesis'
        base.metadata['period_selection']=info
        base.metadata['processing_seconds']=perf_counter()-began
        return base
    base_score=seam_disagreement(source,base)
    other=enhanced._restore(source,*trial,progress_callback=None,workspace=workspace,preview=preview,cost_builder=cost_builder)
    other_score=seam_disagreement(source,other)
    accepted=_accept(base_score,other_score)
    info.update(baseline_score=base_score,trial_score=other_score,accepted=accepted,
                reason='all_gates_passed' if accepted else 'retained_baseline')
    chosen=other if accepted else base
    if accepted:
        # Keep detector observations as observations, separate from selected periods.
        chosen.metadata['initial_horizontal_detection']=base.metadata.get('horizontal_detection')
        chosen.metadata['initial_vertical_detection']=base.metadata.get('vertical_detection')
    chosen.metadata['period_selection']=info
    chosen.metadata['processing_seconds']=perf_counter()-began
    if workspace is not None:
        workspace.release(base.image if accepted else other.image)
    return chosen
