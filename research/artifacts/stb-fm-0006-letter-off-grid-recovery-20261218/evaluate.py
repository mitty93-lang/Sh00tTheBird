"""Fresh fixed clean model; measure synthetic mispairing of exact held letter descriptors."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from transfer import PIN,grouped
from cross_layout import LAYOUTS
from pairing import union
from sparse_join import unique_pairs
from window import window_rows
from interval import unique_interval
from calibrate import blocks
from adaptive import blocks as adaptive_blocks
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
    keys=[tuple(r[j] for j in overlap) for r in attributes]
    out={}
    for name,lmod,rmod in [('complete',None,None),('mild_dropout',5,7),('dense_dropout',2,3)]:
        left=[i for i,rowid in enumerate(held) if lmod is None or rowid%lmod!=0]
        right=[i for i,rowid in reversed(list(enumerate(held))) if rmod is None or rowid%rmod!=1]
        candidates={'overlap':unique_pairs([(i,keys[i]) for i in left],[(i,keys[i]) for i in right]),
                    'identity':unique_pairs([(i,held[i]) for i in left],[(i,held[i]) for i in right])}
        recovered={}; dynamic={}
        for magnitude in (8,24,96,17,113):
            phase=lambda i:magnitude*(1 if (held[i]//64)%2 else -1)
            controls=[(i,keys[i],held[i]+phase(i)) for i in right]
            lv=[(i,keys[i],held[i]) for i in left]
            candidates[f'wide_{magnitude}']=unique_interval(lv,controls,magnitude)
            pairs,shifts=blocks([(held[i]//64,(i,keys[i],held[i])) for i in left],
                [(held[i]//64,(i,keys[i],held[i]+phase(i))) for i in right])
            candidates[f'calibrated_{magnitude}']=pairs
            known=sum(v is not None for v in shifts.values())
            recovered[str(magnitude)]=dict(blocks=len(shifts),reported=known,correct=sum(
                v==magnitude*(1 if label%2 else -1) for label,v in shifts.items()))
            pairs,shifts=adaptive_blocks([(held[i]//64,(i,keys[i],held[i])) for i in left],
                [(held[i]//64,(i,keys[i],held[i]+phase(i))) for i in right])
            candidates[f'adaptive_{magnitude}']=pairs
            known=sum(v is not None for v in shifts.values())
            dynamic[str(magnitude)]=dict(blocks=len(shifts),reported=known,correct=sum(
                v==magnitude*(1 if label%2 else -1) for label,v in shifts.items()))
        report={}
        for k,pairs in candidates.items():
            values=[union(a[i],b[j],'strict',held[i],held[j]) for i,j in pairs]
            assert all(v is not None for v in values)
            x2=np.asarray(values,dtype=np.float32)/15
            pred=clean.predict(np.column_stack((x2,np.ones_like(x2)))) if values else []
            good=sum(int(p==labels[i]) for p,(i,j) in zip(pred,pairs))
            report[k]=dict(pairs=len(pairs),mispaired=sum(i!=j for i,j in pairs),correct=good,wrong=len(pairs)-good)
        out[name]=dict(left_rows=len(left),right_rows=len(right),joins=report,block_calibration=recovered,adaptive_calibration=dynamic)
    assert out['complete']['joins']['identity']==dict(pairs=3597,mispaired=0,correct=3438,wrong=159)
    assert [out[k]['joins']['overlap']['mispaired'] for k in ('mild_dropout','dense_dropout')]==[3,7]
    return dict(source_sha256=PIN,held_rows=len(held),train_rows=len(train),overlap_coordinates=overlap,numpy=np.__version__,sklearn=sklearn.__version__,measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
