"""Use the baseline fused score as an additional confidence ceiling."""
import numpy as np
def blend(g,baseline,scale):
    if g.shape!=baseline.shape or not 0<scale<=1:raise ValueError('invalid margin shape/scale')
    return np.minimum(g,np.clip(baseline/scale,0,1))
