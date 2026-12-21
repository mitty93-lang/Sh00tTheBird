"""Normalize agreeing sources against their own fixed clean development margins."""
import numpy as np
def percentile(samples,x,spread=False):
    if samples.ndim!=2 or x.ndim!=2 or samples.shape[1]!=x.shape[1] or not len(samples):raise ValueError('unaligned margins')
    ranks=[np.searchsorted(np.sort(a),b,side='right')/len(a) for a,b in zip(samples.T,x.T)]
    lo=np.min(ranks,axis=0)
    return lo/(1+np.max(ranks,axis=0)-lo) if spread else lo
