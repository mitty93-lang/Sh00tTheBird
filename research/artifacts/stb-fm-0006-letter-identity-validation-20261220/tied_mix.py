"""Fixed within-class tied covariance class-density mixture for benign letter descriptors."""
import numpy as np
from sklearn.mixture import GaussianMixture
class Mixture:
 def __init__(self,x,y):
    y=np.asarray(y);self.classes_,counts=np.unique(y,return_counts=True)
    self.log_priors=np.log(counts/len(y))
    self.models=[GaussianMixture(n_components=4,covariance_type='tied',reg_covar=.002,
        random_state=12321,n_init=1,max_iter=100).fit(x[y==label]) for label in self.classes_]
 def predict_proba(self,x):
    d=np.column_stack([m.score_samples(x) for m in self.models])+self.log_priors
    p=np.exp(d-d.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)
def fit(x,y):return Mixture(x,y)
