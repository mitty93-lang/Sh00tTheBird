"""Fit a fixed smoothed classwise table of the actual 16 descriptor bins."""
import numpy as np
from sklearn.naive_bayes import CategoricalNB
def bins(x):
    a=np.rint(np.asarray(x)*15).astype(int)
    if np.any((a<0)|(a>15)):raise ValueError('descriptor outside declared bins')
    return a
def fit_ordinal(x,y):
    return CategoricalNB(alpha=1,min_categories=16).fit(bins(x),y)
