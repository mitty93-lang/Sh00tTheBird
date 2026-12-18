"""Matched layout specialists: verify costs of routing by the wrong descriptor layout."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from transfer import PIN,grouped
LAYOUTS={'A':(11,12,13,14),'B':(0,5,10,15)}
def project(x,actual,assumed):
    indices=[i for i in range(16) if i not in assumed]
    z=x[:,indices].copy()
    for j,i in enumerate(indices):
        if i in actual:z[:,j]=0
    return z
def route(missing):
    if any(type(i)is not int or i not in range(16) for i in missing) or len(missing)!=len(set(missing)):
        raise ValueError('invalid descriptor layout')
    return next((k for k,v in LAYOUTS.items() if set(v)==set(missing)),'hold')
def run(src):
    if hashlib.sha256(src.read_bytes()).hexdigest()!=PIN:raise ValueError('original source pin differs')
    with zipfile.ZipFile(src) as z:raw=z.read('letter-recognition.data')
    rows=[(ord(c[0])-65,*map(int,c[1:])) for c in (l.split(',') for l in raw.decode().splitlines() if l)]
    train,dev,held=grouped(rows);assert (len(train),len(dev),len(held))==(12925,2146,3597)
    def view(indices):
        a=np.asarray([rows[i] for i in indices],dtype=np.float32)
        return a[:,1:]/15,a[:,0].astype(int)
    x,y=view(train);t,g=view(held)
    def fit(a):return ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(a,y)
    baseline=fit(np.column_stack((x,np.ones_like(x))))
    clean=int((baseline.predict(np.column_stack((t,np.ones_like(t))))==g).sum())
    # Mismatched routes are evaluated counterfactually only, never accepted by route().
    models={k:fit(project(x,(),v)) for k,v in LAYOUTS.items()}
    matrix={}
    for actual,m in LAYOUTS.items():
        assert route(m)==actual
        matrix[actual]={assumed:int((clf.predict(project(t,m,LAYOUTS[assumed]))==g).sum()) for assumed,clf in models.items()}
    assert matrix['A']['A']==3204 and clean==3438
    return dict(source_sha256=PIN,train_rows=len(train),held_rows=len(held),unused_dev_rows=len(dev),
        layouts=LAYOUTS,clean_correct=clean,correct_matrix_by_actual_then_assumed=matrix,numpy=np.__version__,sklearn=sklearn.__version__)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
