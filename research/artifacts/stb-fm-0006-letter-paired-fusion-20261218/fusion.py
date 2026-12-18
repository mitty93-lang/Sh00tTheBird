"""Fresh exact specialist fit, development-only abstention and paired held replay."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from transfer import PIN,grouped
from cross_layout import LAYOUTS,project
from abstain import select,count
from merge_gate import merge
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
    assert separate=={'A':19,'B':11} and common==16
    def view(row,layout):return [None if j in layout else value for j,value in enumerate(row)]
    joined=np.asarray([merge(view(r,LAYOUTS['A']),view(r,LAYOUTS['B'])) for r in t],dtype=np.float32)
    assert np.array_equal(joined,t)
    clean=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(np.column_stack((x,np.ones_like(x))),y)
    predicted=clean.predict(np.column_stack((joined,np.ones_like(joined))))
    merged=dict(correct=int((predicted==h).sum()),wrong=int((predicted!=h).sum()),held=0)
    assert merged['correct']==3438
    labels=[]
    for k,m in LAYOUTS.items():
        net=models[k];p=net.predict_proba(project(t,m,m))
        labels.append([int(label) if int(np.floor(c*48))>=separate[k] else None for label,c in zip(net.classes_[p.argmax(1)],p.max(1))])
    agreement=[(0, bool(a==gold)) for a,b,gold in zip(*labels,h) if a is not None and a==b]
    same=count(agreement,0);same['held']=len(held)-same['correct']-same['wrong']
    return dict(source_sha256=PIN,held_rows=len(held),train_rows=len(train),calibration_rows=len(dev),frozen_separate_cut=separate,
        exact_merge=merged,decision_agreement=same,matched_device_views=2*len(held),numpy=np.__version__,sklearn=sklearn.__version__)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
