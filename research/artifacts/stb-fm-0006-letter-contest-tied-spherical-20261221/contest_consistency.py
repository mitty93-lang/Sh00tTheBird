"""Training-only matched-dose consistency for equal-role optical decisions."""
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from contest_cross_regime import regime_matrix
from contest_regime_support import regime_share
from contest_regime_huber import differences,huber

def penalty_matrix(x,ids,dose):
    groups=defaultdict(list)
    for i,row in enumerate(x):
        groups[(ids[i],np.argmax(row[4:30]),np.argmax(row[30:56]))].append(i)
    cov=np.zeros((4,4))
    ng=0
    for idx in groups.values():
        if len(set(dose[idx]))<2:continue
        a=x[idx,:4];center=a-a.mean(axis=0)
        cov+=center.T@center/len(a)
        ng+=1
    return (cov/ng if ng else cov),ng

class Consistency:
    def fit(self,x,y,i,dose,q,regime=None,scaled_regime=False,bounded_regime=False):
        z=np.column_stack([np.ones(len(x)),x])
        cov,self.paired_groups=penalty_matrix(x,i,dose)
        paired_diff=None
        if regime is not None:
            rc,self.regime_groups=regime_matrix(x,i,dose,regime)
            self.regime_weight=regime_share(self.paired_groups,self.regime_groups) if scaled_regime else 1.0
            if bounded_regime:paired_diff=differences(x,i,dose,regime)
            else:cov=cov+self.regime_weight*rc
        def objective(w):
            s=z@w
            risk=q@(np.logaddexp(0,s)-y*s)+.5*(w[1:]@w[1:])
            grad=z.T@(q*(expit(s)-y))
            grad[1:]+=w[1:]
            v=w[1:5];c=cov@v
            risk+=q.sum()*(v@c)
            grad[1:5]+=2*q.sum()*c
            if paired_diff is not None:
                cost,dh=huber(v,paired_diff)
                risk+=q.sum()*self.regime_weight*cost
                grad[1:5]+=q.sum()*self.regime_weight*dh
            return float(risk),grad
        sol=minimize(objective,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True)
        if not sol.success:raise RuntimeError('consistency training did not converge')
        self.w=sol.x
        return self
    def predict_proba(self,x):
        p=expit(self.w[0]+x@self.w[1:])
        return np.column_stack([1-p,p])
