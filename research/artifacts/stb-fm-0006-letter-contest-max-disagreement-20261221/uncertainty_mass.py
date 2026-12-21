"""Compute effective concentration without changing the predicted label."""
import numpy as np
def concentration(p):
    if p.ndim!=2 or p.shape[1]<2:raise ValueError("need multiple classes")
    return ((p*p).sum(axis=1)-1/p.shape[1])/(1-1/p.shape[1])
