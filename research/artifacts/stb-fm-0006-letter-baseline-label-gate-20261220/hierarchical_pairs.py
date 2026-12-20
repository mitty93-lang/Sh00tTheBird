"""Add shared coarse descriptor-pair effects to exact fine-bin effects."""
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.linear_model import SGDClassifier
from learned_pairs import code
from pair_discriminative import matrix
def multiscale(x,order):
    q=code(x,order);n,p=q.shape
    co=(q//64)*4+(q%16)//4
    a=csr_matrix((np.ones(n*p),(np.repeat(np.arange(n),p),(co+16*np.arange(p)).ravel())),shape=(n,p*16))
    return hstack([matrix(x,order),a],format='csr')
def fit(x,y,order):
    return SGDClassifier(loss="log_loss",alpha=.001,max_iter=35,tol=None,random_state=12321,
        learning_rate="constant",eta0=.01,average=True).fit(multiscale(x,order),y)
