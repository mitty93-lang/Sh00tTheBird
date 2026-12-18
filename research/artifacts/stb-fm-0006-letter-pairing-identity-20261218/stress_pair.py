"""Fresh fixed clean model; measure synthetic mispairing of exact held letter descriptors."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from transfer import PIN,grouped
from cross_layout import LAYOUTS
from pairing import cyclic_groups,union
def run(src):
    if hashlib.sha256(src.read_bytes()).hexdigest()!=PIN:raise ValueError('original corpus pin mismatch')
    with zipfile.ZipFile(src) as z:raw=z.read('letter-recognition.data')
    rows=[(ord(c[0])-65,*map(int,c[1:])) for c in (l.split(',') for l in raw.decode().splitlines() if l)]
    train,dev,held=grouped(rows);assert (len(train),len(dev),len(held))==(12925,2146,3597)
    x=np.asarray([rows[i][1:] for i in train],dtype=np.float32)/15
    clean=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(np.column_stack((x,np.ones_like(x))),[rows[i][0] for i in train])
    def view(row,mode):return [None if j in LAYOUTS[mode] else v for j,v in enumerate(row)]
    attributes=[rows[i][1:] for i in held];labels=[rows[i][0] for i in held]
    a=[view(row,'A') for row in attributes];b=[view(row,'B') for row in attributes]
    overlap=tuple(sorted(set(range(16))-set(LAYOUTS['A'])-set(LAYOUTS['B'])))
    collisions=cyclic_groups([tuple(r[j] for j in overlap) for r in attributes])
    out={}
    for name,pairs in [('exact',list(range(len(held)))),('adjacent_shift',[(i+1)%len(held) for i in range(len(held))]),('collision_group_rotation',collisions)]:
        cells={}
        for kind in ('trust_left_overlap','strict','identity'):
            seq=[(i,j,union(a[i],b[j],kind,held[i],held[j])) for i,j in enumerate(pairs)]
            live=[(i,j,value) for i,j,value in seq if value is not None]
            if live:
                x2=np.asarray([r[2] for r in live],dtype=np.float32)/15
                predictions=clean.predict(np.column_stack((x2,np.ones_like(x2))))
                good=sum(int(p==labels[i]) for (i,j,v),p in zip(live,predictions))
            else:good=0
            cells[kind]=dict(correct=good,wrong=len(live)-good,held=len(held)-len(live),mispaired_admitted=sum(i!=j for i,j,_ in live))
        out[name]=dict(mispaired_rows=sum(i!=j for i,j in enumerate(pairs)),rules=cells)
    assert out['exact']['rules']['identity']['correct']==3438
    return dict(source_sha256=PIN,held_rows=len(held),train_rows=len(train),overlap_coordinates=overlap,numpy=np.__version__,sklearn=sklearn.__version__,measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
