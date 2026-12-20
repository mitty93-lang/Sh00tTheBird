"""Contrast winner with the two strongest rivals, including an exact tie."""
import numpy as np
def rival_pressure(p):
    if p.ndim!=2 or p.shape[1]<3:raise ValueError('at least three classes required')
    a=np.sort(p,axis=1)[:,-3:]
    return a[:,2]-(a[:,1]+a[:,0])/2
