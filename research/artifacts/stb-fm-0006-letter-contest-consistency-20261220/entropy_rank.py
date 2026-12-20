"""Zero-safe entropy complement of a finite letter distribution."""
import numpy as np
def entropy_rank(p):
    if p.ndim!=2 or p.shape[1]<2:raise ValueError('invalid class matrix')
    q=np.where(p>0,p,1)
    return 1+(p*np.log(q)).sum(axis=1)/np.log(p.shape[1])
