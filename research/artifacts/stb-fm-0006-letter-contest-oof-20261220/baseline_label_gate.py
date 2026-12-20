"""A rescue can increase acceptance, never propose a different baseline top label."""
import numpy as np
def constrain(prob,selected,eligible):
    if len(prob)!=len(selected) or len(prob)!=len(eligible):raise ValueError('shape mismatch')
    return eligible & (np.argmax(prob,axis=1)==selected)
