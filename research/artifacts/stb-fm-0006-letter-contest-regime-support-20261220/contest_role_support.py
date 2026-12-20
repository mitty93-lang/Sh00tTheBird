"""Train-only independent-identity shrinkage of sparse optical role effects."""
import numpy as np
from sklearn.linear_model import LogisticRegression

def scales(x,ids):
    n=np.array([len(np.unique(ids[x[:,i]!=0])) for i in range(4,x.shape[1])])
    return np.r_[np.ones(4),np.sqrt(n/(n+8))],n

class RoleSupport:
    def fit(self,x,y,ids,weights):
        self.s,self.counts=scales(x,ids)
        self.model=LogisticRegression(C=1,solver='lbfgs').fit(x*self.s,y,sample_weight=weights)
        return self
    def predict_proba(self,x):
        return self.model.predict_proba(x*self.s)
