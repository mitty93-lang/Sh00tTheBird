"""Fixed four-mode fitted prototype comparator for benign letter descriptors."""
import numpy as np
from sklearn.cluster import KMeans
class Clusters:
 def __init__(self,x,y):
    y=np.asarray(y);self.classes_=np.unique(y)
    self.centers=np.stack([KMeans(n_clusters=4,n_init=1,random_state=12321,max_iter=50)
        .fit(x[y==label]).cluster_centers_ for label in self.classes_])
 def predict_proba(self,x):
    d=((x[:,None,None,:]-self.centers[None,:,:,:])**2).sum(axis=3).min(axis=2)
    p=np.exp(-8*(d-d.min(axis=1,keepdims=True)))
    return p/p.sum(axis=1,keepdims=True)
def fit(x,y):return Clusters(x,y)
