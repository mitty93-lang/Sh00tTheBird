"""Make each original fitting letter identity contribute exactly one total unit."""
import numpy as np

def weights(identities):
    _,inverse,count=np.unique(identities,return_inverse=True,return_counts=True)
    return 1.0/count[inverse]
