"""Fuse model orders without comparing their probability scales."""
import numpy as np
from scipy.stats import rankdata
def fuse(tree,density):
    a,b=np.asarray(tree,float),np.asarray(density,float)
    if a.ndim!=2 or a.shape!=b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('nonfinite or misaligned scores')
    return .5/rankdata(-a,axis=1,method='average')+.5/rankdata(-b,axis=1,method='average')
