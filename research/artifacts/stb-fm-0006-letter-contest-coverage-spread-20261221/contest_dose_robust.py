"""Smooth worst-training-dose calibration on original out-of-fold records."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

def objective(w,z,y,g,fit_weight):
    zz=z@w
    l=np.logaddexp(0,zz)-y*zz
    row_grad=fit_weight*(expit(zz)-y)
    risk=[]; grads=[]
    for k in range(3):
        ok=g==k; den=fit_weight[ok].sum()
        if den<=0:raise ValueError('all three training doses must carry support')
        risk.append((fit_weight[ok]@l[ok])/den)
        grads.append(z[ok].T@row_grad[ok]/den)
    scores=4*np.asarray(risk)
    norm=logsumexp(scores)
    v=(norm-np.log(3))/4 + (w[1:]@w[1:])/(2*fit_weight.sum())
    grad=np.exp(scores-norm)@np.asarray(grads)
    grad[1:]+=w[1:]/fit_weight.sum()
    return float(v),grad

class DoseRobust:
    def fit(self,x,y,g,fit_weight):
        z=np.column_stack([np.ones(len(x)),x])
        sol=minimize(objective,np.zeros(z.shape[1]),args=(z,y,g,fit_weight),jac=True,method='L-BFGS-B')
        if not sol.success:raise RuntimeError('dose-robust fitting did not converge')
        self.w=sol.x
        return self
    def predict_proba(self,x):
        q=expit(self.w[0]+x@self.w[1:])
        return np.column_stack([1-q,q])
