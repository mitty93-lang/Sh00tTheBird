"""Train matched original tree classifiers for unobserved structured descriptor loss."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
PIN='3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f'
TRAIN_MASKS=((0,1,2,3),(4,5,6,7),(8,9,10,15))
HELD_MASK=(11,12,13,14)
def grouped(rows):
    seen=set();roles=[[],[],[]]
    for i,row in enumerate(rows):
        x=tuple(row[1:])
        if x in seen:continue
        seen.add(x)
        role=2 if i>=16000 else int(int(hashlib.sha256(bytes(x)).hexdigest()[:8],16)%7==0)
        roles[role].append(i)
    return roles
def mask(a,cols,start=0,step=1):
    y=a.copy()
    for c in cols:
        y[start::step,c]=0
        y[start::step,c+16]=0
    return y
def run(src):
    if hashlib.sha256(src.read_bytes()).hexdigest()!=PIN:raise ValueError('original UCI archive pin differs')
    with zipfile.ZipFile(src) as z:raw=z.read('letter-recognition.data')
    rows=[(ord(c[0])-65,*map(int,c[1:])) for c in (l.split(',') for l in raw.decode().splitlines() if l)]
    train,cal,held=grouped(rows)
    assert len(cal)==2146 and len(held)==3597 and HELD_MASK not in TRAIN_MASKS
    def view(indices):
        a=np.asarray([rows[i] for i in indices],dtype=np.float32)
        return np.column_stack((a[:,1:]/15,np.ones((len(a),16),dtype=np.float32))),a[:,0].astype(int)
    x,y=view(train);t,z=view(held)
    aug=x.copy()
    for i,cols in enumerate(TRAIN_MASKS,1):
        aug=mask(aug,cols,i,4)
    scores={}
    for mode,seen in [('clean_fit',x),('structured_mask_fit',aug)]:
        clf=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(seen,y)
        scores[mode]={}
        for case,inputs in [('held_complete',t),('held_reserved_mask',mask(t,HELD_MASK))]:
            p=clf.predict(inputs);scores[mode][case]=dict(correct=int((p==z).sum()),wrong=int((p!=z).sum()))
    return dict(source_sha256=PIN,train_rows=len(train),unused_development_rows=len(cal),held_rows=len(held),training_masks=TRAIN_MASKS,held_mask=HELD_MASK,measurements=scores)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('archive',type=Path);print(json.dumps(run(a.parse_args().archive),sort_keys=True,indent=2))
