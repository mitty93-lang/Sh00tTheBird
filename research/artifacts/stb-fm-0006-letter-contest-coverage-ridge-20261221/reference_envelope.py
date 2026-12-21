"""Use the weakest empirical head confidence across distinct development references."""
import numpy as np
from source_percentile import percentile
def envelope(refs,values):
    if len(refs)!=3:raise ValueError('three reference cells required')
    return np.min([percentile(x,values) for x in refs],axis=0)
