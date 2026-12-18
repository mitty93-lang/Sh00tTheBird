"""Matched-budget bootstrap forest and class gap for held letters."""
from sklearn.ensemble import RandomForestClassifier
import numpy as np

def make_forest(x,y):
    return RandomForestClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,
                                  n_jobs=1,bootstrap=True).fit(x,y)

def gaps(p):
    if p.ndim!=2 or p.shape[1]<2:raise ValueError('probability matrix needs two classes')
    top=np.sort(p,axis=1)
    return np.argmax(p,axis=1),top[:,-1]-top[:,-2]
