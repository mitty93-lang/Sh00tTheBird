"""Fixed equal logarithmic opinion pool with fixed probability smoothing."""
import numpy as np

def log_pool(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or a.shape!=b.shape or np.any(a<0) or np.any(b<0) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('invalid nonnegative and aligned scores')
    p=np.sqrt((a+1e-3)*(b+1e-3))
    return p/p.sum(axis=1,keepdims=True)
