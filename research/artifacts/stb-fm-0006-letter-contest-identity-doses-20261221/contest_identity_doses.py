"""Equal contribution of distinct observed doses within each OOF identity."""
from collections import Counter,defaultdict
import numpy as np

def dose_weights(ids,doses):
    if len(ids)!=len(doses):
        raise ValueError("identity/dose mismatch")
    groups=list(zip(ids,doses))
    counts=Counter(groups)
    distinct=defaultdict(set)
    for i,g in counts:distinct[i].add(g)
    return np.array([1/(len(distinct[i])*counts[i,g]) for i,g in groups],dtype=float)
