"""Require both separately fitted source-view labels to corroborate recovery."""
import numpy as np
def eligible(guess,possible,left,right):
    return np.asarray(possible,dtype=bool)&(np.asarray(guess)==np.asarray(left))&(np.asarray(guess)==np.asarray(right))
