"""Selective stability under two opposite bounded descriptor shifts."""
def clipped(value,delta):
    return max(0,min(15,value+delta))
def perturb(row,direction):
    if direction not in (-1,1):raise ValueError('unsupported view')
    return [clipped(x,direction*(1 if j%2==0 else -1)) for j,x in enumerate(row)]
def stable(a,b,c):
    return a if a is not None and a==b==c else None
