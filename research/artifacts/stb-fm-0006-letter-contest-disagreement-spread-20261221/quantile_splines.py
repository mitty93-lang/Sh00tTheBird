"""Place marginal hat knots by training quantiles instead of fixed spacing."""
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.linear_model import SGDClassifier
from ordinal_nb import bins
from hierarchical_pairs import multiscale
def knots(x):
    q=bins(x)
    return [np.unique(np.r_[0,np.quantile(q[:,j],[.2,.4,.6,.8],method='nearest'),15]) for j in range(q.shape[1])]
def design(x,order,basis):
    q=bins(x); blocks=[]
    for j,edges in enumerate(basis):
        w=q[:,j]
        start=np.minimum(np.searchsorted(edges,w,side='right')-1,len(edges)-2)
        frac=(w-edges[start])/(edges[start+1]-edges[start]); n=len(w)
        blocks.append(csr_matrix((np.r_[1-frac,frac],(np.tile(np.arange(n),2),np.r_[start,start+1])),shape=(n,len(edges))))
    return hstack([multiscale(x,order),*blocks],format='csr')
def fit(x,y,order):
    p=knots(x)
    return p,SGDClassifier(loss="log_loss",alpha=.001,max_iter=35,tol=None,random_state=12321,
        learning_rate="constant",eta0=.01,average=True).fit(design(x,order,p),y)
