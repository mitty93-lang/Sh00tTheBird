"""Concordant labels ranked by balanced harmonic rather than weakest margin."""
import numpy as np
from cross_confirm import confirm
def harmonic(a,b):
    k,_,ok=confirm(a,b)
    a=np.sort(a,axis=1);b=np.sort(b,axis=1)
    x=a[:,-1]-a[:,-2];y=b[:,-1]-b[:,-2]
    s=np.divide(2*x*y,x+y,out=np.zeros(len(x)),where=x+y>0)
    return k,s,ok
