"""Fit low-dimensional monotone contested scores by worst-dose pair ordering."""
from fractions import Fraction
import itertools
import numpy as np
from cell_gate import gate
from widened_rank import support

WEIGHTS=tuple(w for w in itertools.product(range(5),repeat=3) if sum(w)==4)
def ordinal(x,w):
    # Larger rival advantage for A reduces score; stronger rebuttal increases it.
    return x[:,:3] @ np.array([-w[0],w[1],w[2]])

def agreement(x,y):
    good=x[y==1];bad=x[y==0]
    if not len(good) or not len(bad):
        return None
    d=good[:,None]-bad
    return Fraction(2*np.count_nonzero(d>0)+np.count_nonzero(d==0),2*d.size)

def calibrate(cells):
    training=[(x[i%3==1],y[i%3==1]) for x,y,i in cells]
    ids=set().union(*(set(i[i%3==1]) for _,_,i in cells))
    calids=set().union(*(set(i[i%3!=1]) for _,_,i in cells))
    assert not ids.intersection(calids)
    audit=dict(fit_identities=len(ids),calibration_identities=len(calids),
               rows_by_fit_dose=[len(y) for _,y in training],
               rows_by_calibration_dose=[int(np.count_nonzero(i%3!=1)) for _,_,i in cells])
    if any(len(set(y))<2 for _,y in training):
        return None,None,audit
    def quality(w):
        q=[agreement(ordinal(x,w),y) for x,y in training]
        return min(q),sum(q),tuple(-v for v in w)
    w=max(WEIGHTS,key=quality)
    audit.update(weights=list(w), fit_worst_auc=float(quality(w)[0]))
    bb=[list(zip(ordinal(x[i%3!=1],w),y[i%3!=1])) for x,y,i in cells]
    audit['support_ceiling']=support(bb)
    return gate(bb),w,audit
