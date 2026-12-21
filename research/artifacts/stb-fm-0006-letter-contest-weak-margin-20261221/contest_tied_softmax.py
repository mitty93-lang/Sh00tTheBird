"""Role-equivariant multinomial likelihood with separate evidence bases."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from contest_identity_weight import weights

def basis(x):
    f,r=np.split(x,2,axis=1)
    # Odds between contenders do not use the shared unordered pair indicators.
    return np.column_stack((np.ones(len(x)),(f+r)/2)), (f-r)[:,:56]/2

def logits(q,d,w):
    u=q@w[:q.shape[1]]
    v=d@w[q.shape[1]:]
    return np.column_stack((np.zeros(len(q)),u+v,u-v))

def likelihood(w,q,d,y,weight):
    logp=logits(q,d,w)
    logp-=logsumexp(logp,axis=1)[:,None]
    p=np.exp(logp)
    nq=q.shape[1]
    reg=w.copy();reg[0]=0
    dq=(p[:,1]+p[:,2]-(y!=0))*weight
    dd=(p[:,1]-p[:,2]-(y==1).astype(float)+(y==2))*weight
    loss=-weight@logp[np.arange(len(y)),y]+.5*(reg@reg)
    return float(loss),np.r_[q.T@dq,d.T@dd]+reg

def brier_objective(w,q,d,y,weight):
    z=logits(q,d,w)
    p=np.exp(z-logsumexp(z,axis=1)[:,None])
    err=p-np.eye(3)[y]
    dz=2*p*(err-np.sum(err*p,axis=1)[:,None])*weight[:,None]
    reg=w.copy();reg[0]=0
    return float(weight@np.sum(err**2,axis=1)+.5*(reg@reg)),np.r_[q.T@(dz[:,1]+dz[:,2]),d.T@(dz[:,1]-dz[:,2])]+reg

def spherical_objective(w,q,d,y,weight):
    z=logits(q,d,w)
    p=np.exp(z-logsumexp(z,axis=1)[:,None])
    norm=np.linalg.norm(p,axis=1)
    py=p[np.arange(len(y)),y]
    err=py[:,None]*p/norm[:,None]**3-np.eye(3)[y]/norm[:,None]
    dz=p*(err-np.sum(err*p,axis=1)[:,None])*weight[:,None]
    reg=w.copy();reg[0]=0
    return float(weight@(1-py/norm)+.5*(reg@reg)),np.r_[q.T@(dz[:,1]+dz[:,2]),d.T@(dz[:,1]-dz[:,2])]+reg

def contender_targets(y):
    base=np.eye(3)[y]
    return .95*base+.05*base[:,[0,2,1]]

def smoothed_objective(w,q,d,y,weight):
    target=contender_targets(y)
    logp=logits(q,d,w)
    logp-=logsumexp(logp,axis=1)[:,None]
    dz=(np.exp(logp)-target)*weight[:,None]
    reg=w.copy();reg[0]=0
    return float(-weight@np.sum(target*logp,axis=1)+.5*(reg@reg)),np.r_[q.T@(dz[:,1]+dz[:,2]),d.T@(dz[:,1]-dz[:,2])]+reg

def role_shrinkage(x):
    """Scale letter-identity priors by 1/2: equivalent to fourfold ridge."""
    z=x.copy()
    mid=x.shape[1]//2
    z[:,4:56]*=.5
    z[:,mid+4:mid+56]*=.5
    return z

def pair_shrinkage(x):
    z=x.copy()
    mid=x.shape[1]//2
    z[:,56:mid]*=.5
    z[:,mid+56:]*=.5
    return z

class TiedSoftmax:
    def __init__(self,shrink_roles=False,shrink_pairs=False,use_brier=False,use_spherical=False,contender_smoothing=False,preference_ridge=False,coverage_ridge=False,disagreement_interaction=False,coverage_interaction=False,max_disagreement=False,spread_interaction=False,coverage_spread=False,coverage_weak_margin=False):
        self.shrink_roles=shrink_roles
        self.shrink_pairs=shrink_pairs
        self.use_brier=use_brier
        self.use_spherical=use_spherical
        self.contender_smoothing=contender_smoothing
        self.preference_ridge=preference_ridge
        self.coverage_ridge=coverage_ridge
        self.disagreement_interaction=disagreement_interaction
        self.coverage_interaction=coverage_interaction
        self.max_disagreement=max_disagreement
        self.spread_interaction=spread_interaction
        self.coverage_spread=coverage_spread
        self.coverage_weak_margin=coverage_weak_margin

    def features(self,x):
        q,d=basis(role_shrinkage(x) if self.shrink_roles else pair_shrinkage(x) if self.shrink_pairs else x)
        if self.coverage_interaction:q=np.column_stack((q,d[:,0]*d[:,1],d[:,0]*d[:,2],d[:,1]*d[:,2]))
        if self.disagreement_interaction:
            scale=(4*np.maximum(x[:,3:4],x[:,x.shape[1]//2+3:x.shape[1]//2+4]) if self.max_disagreement else 4*q[:,4:5])
            d=np.column_stack((d,scale*d[:,:3]))
        if self.coverage_weak_margin:q=np.column_stack((q,np.minimum(np.abs(d[:,1]),np.abs(d[:,2]))))
        if self.coverage_spread:
            q=np.column_stack((q,np.abs(x[:,3]-x[:,x.shape[1]//2+3])))
        if self.spread_interaction:
            spread=np.abs(x[:,3:4]-x[:,x.shape[1]//2+3:x.shape[1]//2+4])
            d=np.column_stack((d,2*spread*d[:,:3]))
        if self.coverage_ridge:q[:,1:]*=.5
        return q,d*.5 if self.preference_ridge else d
    def fit(self,x,y,i,sample_weight=None):
        q,d=self.features(x)
        ans=minimize(smoothed_objective if self.contender_smoothing else spherical_objective if self.use_spherical else brier_objective if self.use_brier else likelihood,np.zeros(q.shape[1]+d.shape[1]),args=(q,d,y,weights(i) if sample_weight is None else sample_weight),
                     jac=True,method="L-BFGS-B",options={"maxiter":400,"gtol":1e-8,"ftol":1e-11})
        if not ans.success:
            raise RuntimeError(str(ans.message))
        self.w=ans.x
        return self

    def outcome_proba(self,x):
        z=logits(*self.features(x),self.w)
        return np.exp(z-logsumexp(z,axis=1)[:,None])

    def predict_proba(self,x):
        p=self.outcome_proba(x)[:,1]
        return np.column_stack((1-p,p))
