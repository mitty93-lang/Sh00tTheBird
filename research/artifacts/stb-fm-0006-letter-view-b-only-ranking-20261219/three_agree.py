"""Corroborate on separate source heads; rank by weakest observed margin."""
import numpy as np
def confirm(p,g,ok,a,b,h,j):
    return np.minimum(np.minimum(g,h),j),ok&(p==a)&(p==b)
