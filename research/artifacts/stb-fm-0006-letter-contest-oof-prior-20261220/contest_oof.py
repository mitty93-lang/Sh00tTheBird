"""Construct deterministic out-of-fold optical classifier views for training-side labels."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

def folds(identities):
    ids=tuple(identities)
    for k in (0,1):
        yield [i for i in ids if i%2!=k],[i for i in ids if i%2==k]

def prepare(rows,ids,cols,cols_b,matrix):
    def train(x,y):
        return ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(x,y)
    for fit,omitted in folds(ids):
        y=np.array([rows[i][0] for i in fit])
        grids={d:matrix(rows,fit,cols,d) for d in (-1,0,1)}
        a=train(np.vstack([grids[0]]*3),np.tile(y,3))
        s=train(np.vstack([grids[k] for k in (-1,0,1)]),np.tile(y,3))
        b=train(matrix(rows,fit,cols_b,0),y)
        yield omitted,(a,s,b)
