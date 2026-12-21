"""Three-outcome OOF contest model with equivariant role reversal."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from contest_identity_weight import weights

def reverse(x):
    half=x.shape[1]//2
    return np.concatenate((x[:,half:],x[:,:half]),axis=1)

def batch(forward, alternate, use, nominee, rival, truth, ids):
    use=use&(nominee!=rival)
    x=np.concatenate((forward[use],alternate[use]),axis=1)
    p,r=nominee[use]==truth[use],rival[use]==truth[use]
    y=np.select([p,r],[1,2],default=0)
    return np.concatenate((x,reverse(x))),np.r_[y,np.choose(y,[0,2,1])],np.tile(ids[use],2)

class JointRoles:
    def fit(self,x,y,i):
        self.model=LogisticRegression(C=1,solver='lbfgs')
        self.model.fit(x,y,sample_weight=weights(i))
        if not np.array_equal(self.model.classes_,[0,1,2]):
            raise ValueError("all three contest outcomes required")
        return self

    def outcome_proba(self,x):
        return (self.model.predict_proba(x)+self.model.predict_proba(reverse(x))[:,[0,2,1]])/2

    def predict_proba(self,x):
        q=self.outcome_proba(x)[:,1]
        return np.column_stack((1-q,q))
