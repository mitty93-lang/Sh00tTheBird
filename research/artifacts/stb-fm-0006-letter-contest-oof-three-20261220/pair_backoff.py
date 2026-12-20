"""Back off sparse pair tables to products of class-conditional margins."""
import numpy as np
from learned_pairs import code
def table(q):
    n=q.sum(axis=(-2,-1),keepdims=True)
    a=(q.sum(axis=-1,keepdims=True)+1)/(n+16)
    b=(q.sum(axis=-2,keepdims=True)+1)/(n+16)
    return (q+32*a*b)/(n+32)
def fit(x,y,order):
    X=code(x,order)
    yy=np.asarray(y); classes=np.unique(yy)
    t=np.asarray([[np.bincount(X[yy==k,j],minlength=256).reshape(16,16)
                    for j in range(X.shape[1])] for k in classes])
    logs=np.log(table(t).reshape(len(classes),X.shape[1],256))
    prior=np.log(np.array([(yy==k).mean() for k in classes]))
    return classes,logs,prior
def predict(model,x,order):
    _,logs,prior=model;X=code(x,order)
    vals=(prior+logs[:,np.arange(X.shape[1]),X].sum(axis=2).T)
    z=np.exp(vals-vals.max(axis=1,keepdims=True))
    return z/z.sum(axis=1,keepdims=True)
