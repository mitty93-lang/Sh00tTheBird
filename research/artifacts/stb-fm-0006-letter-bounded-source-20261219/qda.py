"""Regularized class-covariance comparator on benign glyph descriptors."""
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
def fit(x,y):
    return QuadraticDiscriminantAnalysis(reg_param=.2).fit(x,y)
