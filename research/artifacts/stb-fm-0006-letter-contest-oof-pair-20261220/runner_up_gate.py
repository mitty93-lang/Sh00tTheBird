"""Evaluate a strictly second-ranked candidate by source-A support."""
import numpy as np

def score(a,p):
    chosen=np.take_along_axis(a,p[:,None],axis=1)[:,0]
    top=a.max(axis=1)
    ok=((a>chosen[:,None]).sum(axis=1)==1)&((a==chosen[:,None]).sum(axis=1)==1)
    return ok,np.divide(chosen,top,out=np.zeros_like(chosen),where=top>0)
