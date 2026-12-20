"""Fixed-capacity histogram gradient boosting comparator for benign letter glyphs."""
from sklearn.ensemble import HistGradientBoostingClassifier

def fit(x,y):
    return HistGradientBoostingClassifier(max_iter=16,max_leaf_nodes=15,learning_rate=.2,
        early_stopping=False,random_state=12321,l2_regularization=1.).fit(x,y)
