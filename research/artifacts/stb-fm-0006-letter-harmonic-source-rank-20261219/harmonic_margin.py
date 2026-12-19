"""Use harmonic source margin, assigning zero if any agreeing source ties."""
import numpy as np
def harmonic_margin(a,b,c):
    if a.shape!=b.shape or b.shape!=c.shape:raise ValueError('unaligned margins')
    ok=(a>0)&(b>0)&(c>0)
    result=np.zeros_like(a,dtype=float)
    a,b,c=a[ok],b[ok],c[ok]
    result[ok]=3*a*b*c/(a*b+b*c+c*a)
    return result
