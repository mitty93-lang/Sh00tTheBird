"""Anchor a stacked probability estimate to its parent vote distribution."""
import numpy as np

def blend(pooled,stack,classes):
    p=np.asarray(pooled,dtype=float)
    z=np.asarray(stack,dtype=float)
    if p.ndim!=2 or z.ndim!=2 or len(p)!=len(z) or z.shape[1]!=len(classes) or len(set(classes))!=len(classes):
        raise ValueError('unaligned class distributions')
    # Fixed four-part blend keeps base vote model in control of 75% mass.
    out=3*p/4
    out[:,classes]+=z/4
    return out
