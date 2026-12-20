"""Calibration of eligible runner-up score using three evidence axes."""
import numpy as np

def fit(clean):
    clean=np.asarray(clean,dtype=float)
    if clean.ndim!=2 or not len(clean) or clean.shape[1]!=3 or not np.isfinite(clean).all():
        raise ValueError('expected nonempty finite three-axis clean-development scores')
    return np.sort(clean,axis=0)

def rank(reference, observed):
    observed=np.asarray(observed,dtype=float)
    if observed.ndim!=2 or observed.shape[1]!=3 or not np.isfinite(observed).all():
        raise ValueError('expected finite three-axis observations')
    return np.minimum.reduce([np.searchsorted(reference[:,j],observed[:,j],side='left')/len(reference) for j in range(3)])
