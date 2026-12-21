"""Choose a convex probability blend by exact one-dimensional Brier minimization."""
import numpy as np
def calibrate(tree,density,labels):
    tree=np.asarray(tree,float);density=np.asarray(density,float);labels=np.asarray(labels)
    if tree.ndim!=2 or tree.shape!=density.shape or len(tree)==0 or labels.shape!=(len(tree),):
        raise ValueError('unaligned development inputs')
    if not np.issubdtype(labels.dtype,np.integer) or np.any(labels<0) or np.any(labels>=tree.shape[1]):
        raise ValueError('invalid development labels')
    delta=density-tree
    target=np.eye(tree.shape[1])[labels]
    norm=np.sum(delta*delta)
    return float(np.clip(np.sum((target-tree)*delta)/norm,0,1)) if norm else .5
def blend(tree,density,w):
    return (1-w)*tree+w*density
