"""Fixed second-order logistic model for benign letter descriptors."""
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

def fit(x,y):
    return make_pipeline(PolynomialFeatures(degree=2,include_bias=False),
        StandardScaler(),LogisticRegression(max_iter=600,C=1.,solver='lbfgs')).fit(x,y)
