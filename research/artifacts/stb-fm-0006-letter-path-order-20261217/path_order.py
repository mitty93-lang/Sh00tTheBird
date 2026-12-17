"""Alternative nested order with the same clean, four-loss, and terminal masks."""
from ladder_gate import ladder
def flipped(mask):
    a=ladder(mask)
    late=tuple(sorted(set(a[4])-set(a[3])))
    return (a[0],tuple(mask[2:]),a[2],tuple(sorted(set(a[2])|set(late))),a[4])
def intersection(a,b):
    return a if a is not None and a==b else None
