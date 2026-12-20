"""Deterministically fitted shrinkage discriminant letter comparator."""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def fit(x,y):
    return LinearDiscriminantAnalysis(solver='lsqr',shrinkage=.15).fit(x,y)
