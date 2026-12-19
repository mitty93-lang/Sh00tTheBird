"""Intersect high-score label sets and abstain unless exactly one remains."""
import numpy as np
def fit(a,b,y):
    y=np.asarray(y);i=np.arange(len(y));k=min(len(y)-1,int(len(y)*0.10))
    return tuple(float(np.sort(m[i,y])[k]) for m in (a,b))
def select(a,b,limits):
    if a.shape!=b.shape or a.ndim!=2:raise ValueError("misaligned score matrices")
    flags=(a>=limits[0])&(b>=limits[1])
    return flags.argmax(axis=1),flags.sum(axis=1)==1
