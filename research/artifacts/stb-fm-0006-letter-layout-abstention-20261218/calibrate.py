"""Fresh exact specialist fit, development-only abstention and paired held replay."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from transfer import PIN,grouped
from cross_layout import LAYOUTS,project
from abstain import select,count
def run(src):
    if hashlib.sha256(src.read_bytes()).hexdigest()!=PIN:raise ValueError('original corpus pin mismatch')
    with zipfile.ZipFile(src) as z:raw=z.read('letter-recognition.data')
    rows=[(ord(c[0])-65,*map(int,c[1:])) for c in (l.split(',') for l in raw.decode().splitlines() if l)]
    train,dev,held=grouped(rows);assert (len(train),len(dev),len(held))==(12925,2146,3597)
    def view(ids):
        a=np.asarray([rows[i] for i in ids],dtype=np.float32)
        return a[:,1:]/15,a[:,0].astype(int)
    x,y=view(train);d,g=view(dev);t,h=view(held)
    models={k:ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(project(x,(),m),y) for k,m in LAYOUTS.items()}
    def votes(a,b,k,m):
        net=models[k];p=net.predict_proba(project(a,m,m));level=p.max(1)*48
        return [(int(np.floor(s)),bool(good)) for s,good in zip(level,net.classes_[p.argmax(1)]==b)]
    calibration={k:votes(d,g,k,m) for k,m in LAYOUTS.items()}
    separate={k:select(result) for k,result in calibration.items()}
    common=select(sum(calibration.values(),[]),200)
    out={}
    for k,m in LAYOUTS.items():
        eval=votes(t,h,k,m)
        out[k]=dict(always=count(eval,0),pooled=count(eval,common),separate=count(eval,separate[k]),
            pooled_dev=count(calibration[k],common),separate_dev=count(calibration[k],separate[k]))
    assert out['A']['always']['correct']==3204 and out['B']['always']['correct']==3357
    return dict(source_sha256=PIN,numpy=np.__version__,sklearn=sklearn.__version__,train_rows=len(train),calibration_rows=len(dev),held_rows=len(held),
        target='95% empirical precision',minimum_per_layout=100,minimum_pooled=200,pooled_cut=common,separate_cut=separate,measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
