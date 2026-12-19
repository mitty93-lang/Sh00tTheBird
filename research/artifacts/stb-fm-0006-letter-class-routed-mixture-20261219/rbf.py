"""Fixed-seed random Fourier lift over benign letter descriptors."""
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
def fit(x,y):
    return make_pipeline(RBFSampler(gamma=2.,n_components=128,random_state=12321),
        LogisticRegression(C=4.,max_iter=600)).fit(x,y)
