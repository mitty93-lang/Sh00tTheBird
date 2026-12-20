"""Pair-preserving label-blind perturbation of both source geometries."""
from descriptor_stress import drift
def source_rows(pairs,rows,ids,mode):
    return ([drift(rows[i],ids[i],mode) for i,j in pairs],
            [drift(rows[j],ids[j],mode) for i,j in pairs])
