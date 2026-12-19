"""Small development-only multi-view model over concatenated vote vectors."""
import hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression

def folds(ids):
    a=[];b=[]
    if len(set(ids))!=len(ids):raise ValueError('duplicate development ID')
    for i,k in enumerate(ids):
        h=hashlib.sha256(f'stb-dev-stack:{k}'.encode()).digest()
        (b if h[0]%3==0 else a).append(i)
    return a,b

def features(vectors):
    if len(vectors)!=3:raise ValueError('three model views needed')
    return np.concatenate(vectors,axis=1)/48

def fit(v,y,indices):
    return LogisticRegression(C=1.0,max_iter=500,solver='lbfgs').fit(features(v)[indices],np.asarray(y)[indices])
