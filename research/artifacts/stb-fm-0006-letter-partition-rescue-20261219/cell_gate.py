"""Common development cutoff must pass independently at every named dose."""
from fractions import Fraction

def gate(cells,min_support=20):
    if not cells:return None
    cutoffs=sorted({s for cell in cells for s,ok in cell})
    for q in cutoffs:
        groups=[[ok for s,ok in cell if s>=q] for cell in cells]
        if all(len(g)>=min_support and Fraction(sum(g),len(g))>=Fraction(9,10) for g in groups):
            return q
    return None
