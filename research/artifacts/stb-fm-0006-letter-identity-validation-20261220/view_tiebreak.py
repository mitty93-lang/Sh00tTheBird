"""Primary tree/spline confidence with independent source votes as bounded tie-break."""
import numpy as np
from view_margins import score
def rank(k,original,possible,a,b):
    _,ok=score(k,original,possible,a,b)
    i=np.arange(len(k))
    votes=(a[i,k]+b[i,k])/96
    return .8*original+.2*votes,ok
