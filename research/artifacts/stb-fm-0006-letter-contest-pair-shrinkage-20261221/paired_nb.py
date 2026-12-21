import numpy as np
from ordinal_nb import bins
from sklearn.naive_bayes import CategoricalNB
def pair(x):
    a=bins(x)
    if a.ndim!=2 or a.shape[1]%2:raise ValueError('even descriptor count required')
    return a[:,::2]*16+a[:,1::2]
def fit_pair(x,y):
    return CategoricalNB(alpha=1,min_categories=256).fit(pair(x),y)
