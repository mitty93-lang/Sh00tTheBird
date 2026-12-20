"""Map OOF evidence eligibility to its own nominal confidence distribution."""
import numpy as np

def anchor(a,b):
    if a.ndim!=2 or a.shape!=b.shape or len(a)<2 or a.shape[1]<2:
        raise ValueError('expected aligned nonempty nominal scores')
    q=np.sort((a+b)/2,axis=1)
    margin=q[:,-1]-q[:,-2]
    target=len(margin)*85//100
    return float(np.sort(margin)[-target])

def align(rows,fold_models,cols,cols_b,matrix):
    for ids,heads in fold_models:
        a,_,b=heads
        cut=anchor(a.predict_proba(matrix(rows,ids,cols,0)),b.predict_proba(matrix(rows,ids,cols_b,0)))
        yield ids,heads,cut
