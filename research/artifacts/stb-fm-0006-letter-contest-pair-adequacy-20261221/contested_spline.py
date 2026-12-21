"""Monotone additive optical calibration with train-only hinge knot locations."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SIGNS=np.asarray([-1,1,1,-1])
class Spline:
    def design(self,x):
        z=x*SIGNS
        return np.column_stack([np.ones(len(z)),z]+[np.maximum(z-k,0) for k in self.knots])
    def fit(self,x,y):
        self.knots=np.quantile(x*SIGNS,[.25,.5,.75],axis=0)
        f=self.design(x)
        def loss(w):
            s=f@w
            value=np.logaddexp(0,s).sum()-y@s+.5*(w[1:]@w[1:])
            grad=f.T@(expit(s)-y)
            grad[1:]+=w[1:]
            return value,grad
        sol=minimize(loss,np.zeros(f.shape[1]),jac=True,method='L-BFGS-B',
                     bounds=[(None,None)]+[(0,None)]*(f.shape[1]-1))
        if not sol.success:raise RuntimeError('monotone spline fit did not converge')
        self.w=sol.x
        return self
    def predict_proba(self,x):
        p=expit(self.design(x)@self.w)
        return np.column_stack([1-p,p])
