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

def regime_dose_weights(ids,doses,regimes):
    if not(len(ids)==len(doses)==len(regimes)):
        raise ValueError("identity/dose/regime mismatch")
    rows=list(zip(ids,regimes,doses))
    counts=Counter(rows)
    by_identity=defaultdict(set)
    by_regime=defaultdict(set)
    for i,r,d in counts:
        by_identity[i].add(r)
        by_regime[i,r].add(d)
    return np.array([1/(len(by_identity[i])*len(by_regime[i,r])*counts[i,r,d]) for i,r,d in rows])
