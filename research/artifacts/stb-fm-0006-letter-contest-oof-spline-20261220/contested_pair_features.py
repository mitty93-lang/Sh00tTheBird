"""Symmetric confusion-pair effects pooled across opposite roles."""
import numpy as np
from contested_class_features import labelled

def pair_index(p,r):
    lo=np.minimum(p,r);hi=np.maximum(p,r)
    if np.any(lo<0) or np.any(hi>=26):
        raise ValueError('letter index out of bounds')
    return hi*(hi+1)//2+lo

def paired(a,s,b,p):
    base=labelled(a,s,b,p)
    indices=pair_index(p,np.argmax(a,axis=1))
    return np.column_stack([base,np.eye(351)[indices]])
