"""Geometric pool requires confidence in every agreeing source head."""
import numpy as np
def pool(a,b,c):
    if a.shape!=b.shape or b.shape!=c.shape:raise ValueError('unaligned margins')
    return np.cbrt(a*b*c)
