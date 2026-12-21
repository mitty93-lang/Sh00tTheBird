"""Label-free dependence penalty only on exactly role/dose-matched OOF training views."""
from collections import defaultdict
import numpy as np

def regime_matrix(x,ids,dose,regime):
    groups=defaultdict(list)
    for j, row in enumerate(x):
        groups[(ids[j],dose[j],np.argmax(row[4:30]),np.argmax(row[30:56]))].append(j)
    cov=np.zeros((4,4));n=0
    for group in groups.values():
        observed=np.unique(regime[group])
        if len(observed)<2:continue
        a=np.asarray([x[np.asarray(group)[regime[group]==z],:4].mean(axis=0) for z in observed])
        c=a-a.mean(axis=0)
        cov+=c.T@c/len(a)
        n+=1
    return (cov/n if n else cov),n
