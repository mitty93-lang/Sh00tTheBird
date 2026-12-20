"""Nominal one-sided Wilson lower precision bound, applied to development only."""
from math import sqrt
Z=1.2815515655446004
def lower(success,n):
    if not 0<=success<=n or n<=0:raise ValueError('invalid counts')
    p=success/n;z=Z*Z
    return max(0.,(p+z/(2*n)-Z*sqrt((p*(1-p)+z/(4*n))/n))/(1+z/n))

def gate(cells):
    for cutoff in sorted({s for c in cells for s,_ in c}):
        fit=[[ok for s,ok in c if s>=cutoff] for c in cells]
        if fit and all(len(x)>=20 and lower(sum(x),len(x))>=.90 for x in fit):
            return cutoff
    return None
