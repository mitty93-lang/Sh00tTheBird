"""Use the weaker source-view vote margin to rank source-confirmed recovery."""
import numpy as np
def score(k,original,possible,a,b):
    index=np.arange(len(k))
    # All underlying view trees contribute the same 48 votes.
    sa=np.sort(a,axis=1);sb=np.sort(b,axis=1)
    ga=a[index,k]-sa[:,-2];gb=b[index,k]-sb[:,-2]
    ok=possible & (a[index,k]==sa[:,-1]) & (b[index,k]==sb[:,-1]) & (ga>0) & (gb>0)
    return np.minimum(original,np.minimum(ga,gb)/48),ok
