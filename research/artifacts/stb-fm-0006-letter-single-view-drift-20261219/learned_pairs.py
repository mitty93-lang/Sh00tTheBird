"""Pair jointly informative descriptors using training data only."""
import itertools,numpy as np
from sklearn.metrics import mutual_info_score
from sklearn.naive_bayes import CategoricalNB
from ordinal_nb import bins
def pair_order(a,y):
    pairs=sorted(((-mutual_info_score(a[:,i]*16+a[:,j],y),i,j)
                 for i,j in itertools.combinations(range(a.shape[1]),2)))
    used=set(); out=[]
    for _,i,j in pairs:
        if i not in used and j not in used:
            used.update((i,j));out.append((i,j))
    return out
def code(x,pairs):
    a=bins(x)
    return np.column_stack([16*a[:,i]+a[:,j] for i,j in pairs])
def fit_pairs(x,y):
    pairs=pair_order(bins(x),y)
    return pairs,CategoricalNB(alpha=1,min_categories=256).fit(code(x,pairs),y)
