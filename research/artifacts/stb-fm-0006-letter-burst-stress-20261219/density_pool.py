"""Fixed equal arithmetic pooling of aligned independent class score vectors."""
import numpy as np
def pool(tree,density):
    tree=np.asarray(tree);density=np.asarray(density)
    if tree.ndim!=2 or tree.shape!=density.shape:raise ValueError('unaligned scores')
    return (tree+density)/2
