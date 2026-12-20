"""Use every fit row in every tree; only split-feature sampling varies."""
from sklearn.ensemble import RandomForestClassifier

def full_forest(x,y):
    return RandomForestClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,
                                  n_jobs=1,bootstrap=False).fit(x,y)
