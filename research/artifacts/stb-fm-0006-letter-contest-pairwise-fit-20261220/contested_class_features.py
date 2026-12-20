"""Add separately pooled nominated-letter and rival-letter effects."""
import numpy as np
from contested_fit import features

def labelled(a,s,b,p):
    if a.ndim!=2 or a.shape[1]!=26 or a.shape!=s.shape or a.shape!=b.shape:
        raise ValueError('expected aligned 26 class probabilities')
    rival=np.argmax(a,axis=1)
    return np.column_stack([features(a,s,b,p),np.eye(26)[p],np.eye(26)[rival]])
