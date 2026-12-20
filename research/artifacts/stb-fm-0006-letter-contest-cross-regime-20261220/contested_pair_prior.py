"""An independently smoothed OOF confusion prior plus the four-feature likelihood."""
import numpy as np
from sklearn.linear_model import LogisticRegression

def beta_prob(groups,y,count,center,strength):
    visits=np.bincount(groups,minlength=count)
    wins=np.bincount(groups,weights=y,minlength=count)
    return (wins+strength*center)/(visits+strength)

class PairPrior:
    def fit(self,x,y):
        self.model=LogisticRegression(C=1,solver='lbfgs').fit(x[:,:4],y)
        p,r,k=self.indices(x)
        center=float(y.mean())
        self.nom=beta_prob(p,y,26,center,12)
        self.rival=beta_prob(r,y,26,center,12)
        self.pair=beta_prob(k,y,351,center,12)
        return self
    @staticmethod
    def indices(x):
        return np.argmax(x[:,4:30],axis=1),np.argmax(x[:,30:56],axis=1),np.argmax(x[:,56:407],axis=1)
    def predict_proba(self,x):
        p,r,k=self.indices(x)
        prior=(self.nom[p]+self.rival[r]+2*self.pair[k])/4
        q=(self.model.predict_proba(x[:,:4])[:,1]+prior)/2
        return np.column_stack([1-q,q])
