"""Share main-effect evidence among nearby descriptor bins."""
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.linear_model import SGDClassifier
from hierarchical_pairs import multiscale
from ordinal_nb import bins
def design(x,order):
    q=bins(x);n,p=q.shape
    arrays=[(np.clip(q+d,0,15)+16*np.arange(p)).ravel() for d in (-1,0,1)]
    a=csr_matrix((np.repeat([.25,.5,.25],n*p),(np.tile(np.repeat(np.arange(n),p),3),
                   np.concatenate(arrays))),shape=(n,p*16))
    return hstack([multiscale(x,order),a],format='csr')
def fit(x,y,order):
    return SGDClassifier(loss="log_loss",alpha=.001,max_iter=35,tol=None,random_state=12321,
        learning_rate="constant",eta0=.01,average=True).fit(design(x,order),y)
