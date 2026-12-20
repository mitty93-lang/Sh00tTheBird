"""Fit on even identities, independently validate on odd development identities."""
from identity_gate import choose
def validate(cells):
    cut=choose([[(i,s,ok) for i,s,ok in x if i%2==0] for x in cells])
    checked={}
    if cut is not None:
        for x in cells:
            for i,s,ok in x:
                if i%2 and s>=cut:
                    checked[i]=checked.get(i,True) and bool(ok)
    n=len(checked);p=sum(checked.values())
    return (float(cut) if n>=25 and p*10>=n*9 else None),{'fit_threshold':cut,'validation_correct':p,'validation_wrong':n-p}
