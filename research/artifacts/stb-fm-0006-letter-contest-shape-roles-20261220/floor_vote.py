"""Least support for the weighted winning class across distinct views."""
from weighted import infer

def floor_vote(vectors,w):
    k,_=infer(vectors,w)
    return k,min(row[k] for row in vectors)
