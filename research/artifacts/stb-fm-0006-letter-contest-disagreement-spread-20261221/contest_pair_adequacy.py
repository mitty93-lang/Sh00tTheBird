"""Factor nominee correctness into pair coverage and within-pair selection."""
import numpy as np
from contest_identity_weight import weights
from sklearn.linear_model import LogisticRegression

def coverage_features(forward, reverse):
    return (forward+reverse)/2

def coverage_batch(forward, reverse, ok, nominee, rival, truth, ids):
    return coverage_features(forward[ok],reverse[ok]), ((nominee==truth)|(rival==truth))[ok].astype(int), ids[ok]

class Candidate:
    def __init__(self, conditional, width, batches):
        self.conditional=conditional
        self.width=width
        x,y,i=[np.concatenate([b[j] for b in batches]) for j in range(3)]
        self.coverage=LogisticRegression(C=1,solver='lbfgs')
        self.coverage.fit(x,y,sample_weight=weights(i))
        self.metrics=dict(coverage_rows=len(y),coverage_identities=len(set(i)),coverage_correct=int(y.sum()))

    def predict_proba(self, x):
        p=self.conditional.predict_proba(x[:,:self.width])[:,1] * self.coverage.predict_proba(x[:,self.width:])[:,1]
        return np.column_stack((1-p,p))
