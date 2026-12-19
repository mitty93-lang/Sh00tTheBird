"""Require an independent weighted-tree vote to confirm both spline models."""
import numpy as np
from spline_confirm import rank
from spline_recovery import cutoff
def assess(a,b,tree):
    k,g,ok=rank(a,b)
    top=tree.argmax(axis=1)
    ss=np.sort(tree,axis=1)
    tgap=ss[:,-1]-ss[:,-2]
    return k,np.minimum(g,tgap),ok&(top==k)&(tgap>0)
