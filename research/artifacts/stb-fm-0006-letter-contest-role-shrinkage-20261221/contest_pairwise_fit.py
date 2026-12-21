"""Within-dose OOF pair-ranking criterion for contested letter decisions."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def pairs(x,y,g,q):
    for k in range(3):
        p=np.flatnonzero((g==k)&(y==1));n=np.flatnonzero((g==k)&(y==0))
        if not len(p) or not len(n):continue
        ww=q[p,None]*q[None,n]
        yield p,n,ww/ww.sum()

def objective(w,x,pairs,total):
    z=x@w
    risk=0.; grad=np.zeros(len(x))
    if not pairs:raise ValueError('at least one training dose needs both outcomes')
    for p,n,q in pairs:
        d=z[p,None]-z[None,n]
        risk+=(q*np.logaddexp(0,-d)).sum()
        g=-q*expit(-d)
        grad[p]+=g.sum(axis=1)
        grad[n]-=g.sum(axis=0)
    return float(risk/len(pairs)+(w@w)/(2*total)),x.T@grad/len(pairs)+w/total

class PairRank:
    def fit(self,x,y,g,weights):
        self.pairs=list(pairs(x,y,g,weights))
        sol=minimize(objective,np.zeros(x.shape[1]),args=(x,self.pairs,weights.sum()),
                     jac=True,method='L-BFGS-B')
        if not sol.success:raise RuntimeError('pairwise rank fitting did not converge')
        self.w=sol.x
        return self
    def predict_proba(self,x):
        # This monotone link is a score, not a calibrated probability.
        q=expit(x@self.w)
        return np.column_stack([1-q,q])
