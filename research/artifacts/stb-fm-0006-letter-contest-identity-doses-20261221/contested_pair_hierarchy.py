"""Disjoint-parent hierarchical prior for an unordered confusion pair."""
import numpy as np
from scipy.special import betaincinv
from sklearn.linear_model import LogisticRegression
from contested_pair_features import pair_index
from contested_pair_prior import PairPrior

def table(p,r,y):
    p=np.asarray(p);r=np.asarray(r);y=np.asarray(y)
    visit=lambda v,m:np.bincount(v,minlength=m)
    wins=lambda v,m:np.bincount(v,weights=y,minlength=m)
    d=p*26+r;k=pair_index(p,r)
    n=visit(d,676).reshape(26,26); w=wins(d,676).reshape(26,26)
    center=float(np.mean(y))
    left=(wins(p,26)[:,None]-w+12*center)/(visit(p,26)[:,None]-n+12)
    right=(wins(r,26)[None,:]-w+12*center)/(visit(r,26)[None,:]-n+12)
    parent=(left+right)/2
    pp,rr=np.indices((26,26)); kk=pair_index(pp,rr)
    sn=visit(k,351)[kk]; sw=wins(k,351)[kk]
    return betaincinv(sw+12*parent,sn-sw+12*(1-parent),.1)

class HierarchicalPairPrior(PairPrior):
    def fit(self,x,y):
        p,r,_=self.indices(x)
        self.posterior=table(p,r,y)
        self.model=LogisticRegression(C=1,solver='lbfgs').fit(x[:,:4],y)
        return self
    def predict_proba(self,x):
        p,r,_=self.indices(x)
        q=(self.model.predict_proba(x[:,:4])[:,1]+self.posterior[p,r])/2
        return np.column_stack([1-q,q])
