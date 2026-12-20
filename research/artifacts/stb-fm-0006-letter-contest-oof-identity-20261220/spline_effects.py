"""Represent marginal descriptors with continuous local linear hat functions."""
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.linear_model import SGDClassifier
from ordinal_nb import bins
from hierarchical_pairs import multiscale
def design(x,order):
    q=bins(x);n,p=q.shape
    a=np.maximum(0,1-np.abs(q[:,:,None]/3-np.arange(6)[None,None,:])).reshape(n,p*6)
    return hstack([multiscale(x,order),csr_matrix(a)],format='csr')
def fit(x,y,order):
    return SGDClassifier(loss="log_loss",alpha=.001,max_iter=35,tol=None,random_state=12321,
        learning_rate="constant",eta0=.01,average=True).fit(design(x,order),y)
