"""Exact descriptor merge for same-row paired views; conflicts fail closed."""
def merge(a,b):
    if len(a)!=len(b):raise ValueError('unaligned descriptor layouts')
    out=[]
    for x,y in zip(a,b):
        if x is not None and y is not None and x!=y:raise ValueError('overlap contradiction')
        out.append(x if x is not None else y)
    return out
