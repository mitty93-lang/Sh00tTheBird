"""Independent median/IQR distance prototype comparator for letter glyphs."""
import numpy as np
class Prototypes:
 def __init__(self,x,y):
    y=np.asarray(y);self.classes_=np.unique(y)
    self.centers=np.stack([np.median(x[y==k],axis=0) for k in self.classes_])
    q=np.quantile(x,[.25,.75],axis=0)
    self.scale=np.maximum(q[1]-q[0],1/15)
 def predict_proba(self,x):
    dist=np.abs((x[:,None,:]-self.centers[None,:,:])/self.scale).sum(axis=2)
    w=np.exp(-(dist-dist.min(axis=1,keepdims=True))/2)
    return w/w.sum(axis=1,keepdims=True)
def fit(x,y):return Prototypes(x,y)
