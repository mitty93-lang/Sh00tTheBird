"""Counterfactual upward shift limited to four reconstructed descriptors."""
import numpy as np
def shift(x):
    out=np.array(x,copy=True)
    ids=[0,5,10,15]
    out[:,ids]=np.minimum(1,out[:,ids]+1/15)
    return out
def preserve(labels,other,valid,other_valid):
    return valid & other_valid & (labels==other)
