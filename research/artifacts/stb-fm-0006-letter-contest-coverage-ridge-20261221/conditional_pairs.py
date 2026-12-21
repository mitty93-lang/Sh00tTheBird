"""Back off in proportion to each training condition's observed richness."""
import numpy as np
from learned_pairs import code
def table(t):
    mass=t.sum(axis=-1,keepdims=True)
    left=(mass+1)/(mass.sum(axis=-2,keepdims=True)+16)
    right=(t.sum(axis=-2,keepdims=True)+1)/(mass.sum(axis=-2,keepdims=True)+16)
    richness=np.maximum(1,(t>0).sum(axis=-1,keepdims=True))
    return left*(t+richness*right)/(mass+richness)
def fit(x,y,order):
    X=code(x,order);y=np.asarray(y);classes=np.unique(y)
    counts=np.asarray([[np.bincount(X[y==k,j],minlength=256).reshape(16,16)
                         for j in range(X.shape[1])] for k in classes])
    q=(table(counts)+np.swapaxes(table(np.swapaxes(counts,-1,-2)),-1,-2))/2
    return classes,np.log(q.reshape(len(classes),X.shape[1],256)),np.log(np.array([(y==k).mean() for k in classes]))
