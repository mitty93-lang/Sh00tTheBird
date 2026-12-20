"""Development-only support certificate for a predeclared A top-three search."""
from fractions import Fraction
import numpy as np

def score(a,p):
    chosen=np.take_along_axis(a,p[:,None],axis=1)[:,0]
    top=a.max(axis=1)
    ahead=(a>chosen[:,None]).sum(axis=1)
    ties=(a==chosen[:,None]).sum(axis=1)
    eligible=(ahead>=1)&(ahead+ties<=3)
    return eligible,np.divide(chosen,top,out=np.zeros_like(chosen),where=top>0)

def support(cells):
    best=0
    for cut in {v for cell in cells for v,_ in cell}:
        groups=[[ok for v,ok in cell if v>=cut] for cell in cells]
        if all(g and Fraction(sum(g),len(g))>=Fraction(9,10) for g in groups):
            best=max(best,min(map(len,groups)))
    return best
