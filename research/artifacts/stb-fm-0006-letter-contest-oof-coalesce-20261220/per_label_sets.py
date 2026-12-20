"""Calibrate label-specific score floors only from matched development labels."""
import numpy as np
def fit(a,b,y,global_floors):
    y=np.asarray(y)
    result=[]
    for m,fallback in zip((a,b),global_floors):
        floors=[]
        for k in range(m.shape[1]):
            col=np.sort(m[y==k,k])
            floors.append(float(col[len(col)//10]) if len(col)>=20 else fallback)
        result.append(floors)
    return result
