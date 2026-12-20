"""A fixed lower-tail posterior prior for sparse optical confusion groups."""
import numpy as np
from scipy.special import betaincinv
from contested_pair_prior import PairPrior

def lower_beta(groups,y,count,center,strength):
    visits=np.bincount(groups,minlength=count)
    wins=np.bincount(groups,weights=y,minlength=count)
    alpha=wins+strength*center
    beta=visits-wins+strength*(1-center)
    if np.any(alpha<=0) or np.any(beta<=0):
        raise ValueError('positive beta shape required')
    return betaincinv(alpha,beta,.1)

class UncertainPairPrior(PairPrior):
    def fit(self,x,y):
        super().fit(x,y)
        p,r,k=self.indices(x)
        center=float(y.mean())
        self.nom=lower_beta(p,y,26,center,12)
        self.rival=lower_beta(r,y,26,center,12)
        self.pair=lower_beta(k,y,351,center,12)
        return self
