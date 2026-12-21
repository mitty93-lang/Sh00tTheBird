"""Fixed-capacity nonlinear contested-letter score with monotonic safeguards."""
from sklearn.ensemble import HistGradientBoostingClassifier

def model():
    return HistGradientBoostingClassifier(max_iter=48,max_leaf_nodes=7,min_samples_leaf=24,
        l2_regularization=1.0,monotonic_cst=[-1,1,1,-1],early_stopping=False,random_state=16023)
