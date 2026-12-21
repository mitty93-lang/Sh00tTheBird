"""Accept only independently unique and concordant top labels."""
import numpy as np

def confirm(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]<2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('invalid score matrices')
    ia,ib=a.argmax(axis=1),b.argmax(axis=1)
    t=np.arange(len(a))
    amax=a[t,ia];bmax=b[t,ib]
    ok=(ia==ib)&((a==amax[:,None]).sum(axis=1)==1)&((b==bmax[:,None]).sum(axis=1)==1)
    ar=np.partition(a,-2,axis=1)[:,-2]
    br=np.partition(b,-2,axis=1)[:,-2]
    return ia, np.minimum(amax-ar,bmax-br), ok
