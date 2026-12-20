"""Calibrate model vote weighting on development records, before held evaluation."""
from itertools import product
GRID=tuple(w for w in product(range(1,5),repeat=3) if sum(w)==6)

def infer(vectors,w):
    z=[sum(x*y for x,y in zip(w,column)) for column in zip(*vectors)]
    k=max(range(len(z)),key=z.__getitem__)
    return k,z[k]
def choose(development_vectors,labels):
    if not development_vectors or len(development_vectors)!=len(labels):
        raise ValueError('aligned labeled development vectors required')
    # Squared deviation from observed class; integer arithmetic since all sums
    # have the same denominator (6 weights * 48 constituent trees).
    scores={}
    for w in GRID:
        errors=0
        for X,y in zip(development_vectors,labels):
            z=[sum(x*v for x,v in zip(w,column)) for column in zip(*X)]
            errors+=sum((v-(288 if k==y else 0))**2 for k,v in enumerate(z))
        scores[w]=errors
    w=min(GRID,key=lambda w:(scores[w],sum(abs(x-2) for x in w),w))
    return w,scores
