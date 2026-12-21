"""Require unchanged prediction across ± one sparse signed descriptor step."""
import numpy as np
from dose_drift import signed_dose

def neighbors(x,ids):
    if len(x)!=len(ids):raise ValueError('mismatched rows')
    rows=np.rint(np.asarray(x)*15).astype(int).tolist()
    return [np.asarray([signed_dose(r,i,k) for r,i in zip(rows,ids)],dtype=np.float32)/15 for k in (-1,1)]

def corroborated(center,ok,minus,minus_ok,plus,plus_ok):
    return ok & minus_ok & plus_ok & (center==minus) & (center==plus)
