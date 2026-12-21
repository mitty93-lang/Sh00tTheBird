"""Certify spline predictions only when both share a unique leading class."""
import numpy as np
from cross_confirm import confirm
def rank(a,b):
    p,_,ok=confirm(a,b)
    s=np.sort((a+b)*.5,axis=1)
    return p,s[:,-1]-s[:,-2],ok
