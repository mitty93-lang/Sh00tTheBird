"""Build the swapped contender view solely for supervised OOF training."""
import numpy as np
from contested_pair_features import pair_index

def swapped(a,s,b,p):
    row=np.arange(len(p)); r=np.argmax(a,axis=1)
    z=np.column_stack([a[row,p]-a[row,r], s[row,r]-s[row,p], b[row,r]-b[row,p],
                       np.abs(s[row,r]-b[row,r])])
    return r,np.column_stack([z,np.eye(26)[r],np.eye(26)[p],np.eye(351)[pair_index(r,p)]])
