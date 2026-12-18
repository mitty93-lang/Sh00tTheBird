"""Compare a separately fitted known-availability specialist with the exact matched baseline."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from transfer import PIN,HELD_MASK,grouped,mask
OBS=tuple(i for i in range(16) if i not in HELD_MASK)
def choose(missing):
    if len(set(missing))!=len(missing) or any(type(i)is not int or not 0<=i<16 for i in missing):raise ValueError('invalid missing-feature contract')
    return 'clean' if not missing else 'specialist' if set(missing)==set(HELD_MASK) else 'hold'
def run(src):
    if hashlib.sha256(src.read_bytes()).hexdigest()!=PIN:raise ValueError('original source pin differs')
    with zipfile.ZipFile(src) as z:raw=z.read('letter-recognition.data')
    rows=[(ord(c[0])-65,*map(int,c[1:])) for c in (l.split(',') for l in raw.decode().splitlines() if l)]
    train,dev,held=grouped(rows)
    assert (len(train),len(dev),len(held))==(12925,2146,3597)
    def view(indices):
        a=np.asarray([rows[i] for i in indices],dtype=np.float32)
        return np.column_stack((a[:,1:]/15,np.ones((len(a),16),dtype=np.float32))),a[:,0].astype(int)
    x,y=view(train);t,z=view(held)
    def model(a):return ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(a,y)
    clean=model(x);special=model(x[:,OBS])
    def count(p):return dict(correct=int((p==z).sum()),wrong=int((p!=z).sum()))
    out=dict(clean=count(clean.predict(t)),matched_zero_fill=count(clean.predict(mask(t,HELD_MASK))),known_mask_specialist=count(special.predict(t[:,OBS])))
    assert out['clean']['correct']==3438 and out['matched_zero_fill']['correct']==1054
    return dict(source_sha256=PIN,training_rows=len(train),held_rows=len(held),unused_dev_rows=len(dev),
        numpy=np.__version__,sklearn=sklearn.__version__,supported_known_mask=HELD_MASK,unsupported_mask_route_policy=choose((0,)),measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
