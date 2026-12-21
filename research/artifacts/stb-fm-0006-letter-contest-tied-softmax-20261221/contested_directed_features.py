"""Separate symmetric confusion from a directed nominated/rival contrast."""
import numpy as np
from contested_pair_features import paired,pair_index

def directed(a,s,b,p):
    base=paired(a,s,b,p);rival=np.argmax(a,axis=1)
    contrast=np.sign(p.astype(int)-rival)
    block=np.eye(351)[pair_index(p,rival)]*contrast[:,None]
    return np.column_stack([base,block])
