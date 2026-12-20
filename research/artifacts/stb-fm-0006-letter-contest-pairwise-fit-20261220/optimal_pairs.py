"""Exact maximum-sum nonoverlapping training association pairs."""
from functools import lru_cache
from itertools import combinations
from sklearn.metrics import mutual_info_score
from sklearn.naive_bayes import CategoricalNB
from learned_pairs import code
from ordinal_nb import bins
def match(n,weights):
    if n<0 or n%2:raise ValueError("even dimension required")
    @lru_cache(None)
    def search(left):
        if not left:return 0,()
        i=left[0];options=[]
        for j in left[1:]:
            w,p=search(tuple(v for v in left[1:] if v!=j))
            options.append((w-weights[i,j],((i,j),)+p))
        return min(options)
    return search(tuple(range(n)))[1]
def fit_opt(x,y):
    a=bins(x); n=a.shape[1]
    w={(i,j):round(mutual_info_score(a[:,i]*16+a[:,j],y)*10**12) for i,j in combinations(range(n),2)}
    p=match(n,w)
    return p,CategoricalNB(alpha=1,min_categories=256).fit(code(x,p),y)
