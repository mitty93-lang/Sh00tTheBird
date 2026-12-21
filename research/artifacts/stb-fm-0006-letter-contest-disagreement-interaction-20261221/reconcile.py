"""Merge candidate pair sets, dropping all edges with competing endpoints."""
from collections import Counter

def reconcile(*candidate_sets):
    edges=set().union(*candidate_sets)
    out=Counter(i for i,_ in edges)
    inc=Counter(j for _,j in edges)
    return sorted((i,j) for i,j in edges if out[i]==inc[j]==1)
