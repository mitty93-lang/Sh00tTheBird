"""Sparse one-hot descriptor interactions with a fixed logistic SGD fit."""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier
from learned_pairs import code
def matrix(x,order):
    q=code(x,order); n,p=q.shape
    return csr_matrix((np.ones(n*p), (np.repeat(np.arange(n),p),
        (q+256*np.arange(p)).ravel())),shape=(n,p*256))
def fit(x,y,order):
    return SGDClassifier(loss="log_loss",alpha=.001,max_iter=35,tol=None,random_state=12321,
        learning_rate="constant",eta0=.01,average=True).fit(matrix(x,order),y)
