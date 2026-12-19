"""Product-of-gaps confidence among independently confirmed letters."""
import numpy as np
from cross_confirm import confirm
def geometric(a,b):
    k,_,ok=confirm(a,b)
    a=np.sort(a,axis=1);b=np.sort(b,axis=1)
    return k,np.sqrt((a[:,-1]-a[:,-2])*(b[:,-1]-b[:,-2])),ok
