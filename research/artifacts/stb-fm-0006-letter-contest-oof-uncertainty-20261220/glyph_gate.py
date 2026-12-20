"""Calibrate two predetermined predicted-letter buckets, never on held labels."""
import numpy as np
from cell_gate import gate

def train(doses):
    def groups(z):
        return [[(v,g) for p,v,c,g in a if c and int(p>=13)==z] for a in doses]
    return [gate(groups(z),10) for z in range(2)]

def apply(p,g,active,cutoffs):
    choices=np.asarray(p)>=13
    return active & np.where(choices,g>=(float('inf') if cutoffs[1] is None else cutoffs[1]),
                            g>=(float('inf') if cutoffs[0] is None else cutoffs[0]))
