"""Regularize class pair tables with pooled and class-conditional structure."""
import numpy as np
from learned_pairs import code
def tables(t):
    n=t.sum(axis=(-1,-2),keepdims=True)
    a=(t.sum(axis=-1,keepdims=True)+1)/(n+16)
    b=(t.sum(axis=-2,keepdims=True)+1)/(n+16)
    q=t.sum(axis=0,keepdims=True)+1
    q=q/q.sum(axis=(-1,-2),keepdims=True)
    return (t+16*a*b+16*q)/(n+32)
def fit(x,y,order):
    X=code(x,order);y=np.asarray(y);classes=np.unique(y)
    counts=np.asarray([[np.bincount(X[y==k,j],minlength=256).reshape(16,16)
                         for j in range(X.shape[1])] for k in classes])
    return classes,np.log(tables(counts).reshape(len(classes),X.shape[1],256)),np.log(np.array([(y==k).mean() for k in classes]))
