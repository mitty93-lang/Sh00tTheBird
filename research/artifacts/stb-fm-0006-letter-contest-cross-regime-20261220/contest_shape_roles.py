"""Logistic confusion model with constrained numeric evidence and free role offsets."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SIGNS=np.array([-1,1,1,-1])
def design(x):
    z=np.column_stack([np.ones(len(x)),x])
    z[:,1:5]*=SIGNS
    return z
def loss(w,x,y,q):
    z=x@w
    value=q@(np.logaddexp(0,z)-y*z)+.5*(w[1:]@w[1:])
    gradient=x.T@(q*(expit(z)-y))
    gradient[1:]+=w[1:]
    return float(value),gradient
class ShapeRoles:
    def fit(self,x,y,q):
        z=design(x)
        bounds=[(None,None)]+[(0,None)]*4+[(None,None)]*(z.shape[1]-5)
        res=minimize(loss,np.zeros(z.shape[1]),args=(z,y,q),method='L-BFGS-B',jac=True,bounds=bounds)
        if not res.success:raise RuntimeError('shape/role model did not converge')
        self.w=res.x
        return self
    def predict_proba(self,x):
        p=expit(design(x)@self.w)
        return np.column_stack([1-p,p])
