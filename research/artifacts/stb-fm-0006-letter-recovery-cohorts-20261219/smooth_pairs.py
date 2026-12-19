"""Diffuse ordinal pair tables by one bin on training counts only."""
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from learned_pairs import code
def variants(q):
    a,b=q//16,q%16
    return [q,16*np.clip(a-1,0,15)+b,16*np.clip(a+1,0,15)+b,16*a+np.clip(b-1,0,15),16*a+np.clip(b+1,0,15)]
def fit_smooth(x,y,p):
    a=code(x,p)
    return CategoricalNB(alpha=1,min_categories=256).fit(
        np.concatenate(variants(a)),np.tile(y,5),
        sample_weight=np.repeat([.5,.125,.125,.125,.125],len(a)))
