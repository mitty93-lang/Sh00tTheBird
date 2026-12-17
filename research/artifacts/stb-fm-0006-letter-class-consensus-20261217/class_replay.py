"""Replay exact frozen letter heads, comparing shared versus per-prediction cutoffs."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np,torch
from class_gate import accept,select,thresholds

CAL=[(0,1,2,3),(4,5,6,7),(8,9,10,15)]
RESERVE=(11,12,13,14)
PINS={
 'letter_triplet.py':'f8eeffe38f2a2518bb5808be207d9e5c3c4d6b78dc419977b8b56d8d9c01bb4f',
 'letter-balanced-head.npz':'53e2b4f4480eaebac692e0b24fdc3243acb2d099bcb9a499b7cd200f39e7fc78',
 'letter-triplet-head.npz':'6701f1e21357518935cd5fa1dc776d3a84c8a4313e400f35f249b0a85ea074f8',
 'UCI corpus':'3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f'}
def pinned(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('dependency pin differs: '+path.name)
def run(parent,source):
    for file in PINS:
        pinned(source if file=='UCI corpus' else parent/file,PINS[file])
    sys.path.insert(0,str(parent.resolve()))
    from letter_triplet import Model,split,encode,remove,probabilities
    torch.set_num_threads(1)
    models=[]
    for name in ('letter-balanced-head.npz','letter-triplet-head.npz'):
        m=Model()
        with np.load(parent/name,allow_pickle=False) as w:
            m.load_state_dict({k:torch.from_numpy(w[k]) for k in m.state_dict()},strict=True)
        models.append(m)
    with zipfile.ZipFile(source) as z: raw=z.read('letter-recognition.data')
    rows=[(ord(r[0])-65,*map(int,r[1:])) for r in (l.split(',') for l in raw.decode().splitlines() if l)]
    _,cal,held=split(rows)
    assert not set(cal)&set(held) and len(cal)==2146 and len(held)==3597 and RESERVE not in CAL
    def roles(ids):
        return encode([list(rows[i][1:]) for i in ids])[0],np.array([rows[i][0] for i in ids])
    def observations(ids,mask):
        x,y=roles(ids);x,y1=[probabilities(m,remove(x,mask)) for m in models]
        l=x.argmax(1);return l,np.minimum(x.max(1),y1.max(1)),l==y1.argmax(1),l==y
    develop=[]
    for mask in CAL:
        letters,scores,agree,correct=observations(cal,mask)
        develop.extend((int(l),float(s),bool(c)) for l,s,m,c in zip(letters,scores,agree,correct) if m)
    shared=select([(s,c) for _,s,c in develop],100)
    conditional=thresholds(develop,20)
    letters,scores,agree,correct=observations(held,RESERVE)
    decisions={
        'shared': [m and shared is not None and s>=shared for s,m in zip(scores,agree)],
        'per_class': [accept(l,s,m,conditional) for l,s,m in zip(letters,scores,agree)],
    }
    out={}
    for name, flags in decisions.items():
        sel=np.array(flags,dtype=bool)
        out[name]=dict(correct=int((correct&sel).sum()),wrong=int((~correct&sel).sum()),held=int((~sel).sum()))
    changed={'only_shared_total':sum(bool(a and not b) for a,b in zip(*decisions.values())),
             'only_per_class_total':sum(bool(b and not a) for a,b in zip(*decisions.values()))}
    assert out['shared']==dict(correct=420,wrong=23,held=3154)
    return dict(input_sha256=PINS,development_rows=len(cal),calibration_masks=CAL,eval_rows=len(held),reserved_mask=RESERVE,
        shared_cutoff=shared,letter_cutoffs=dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',conditional)),decisions_changed=changed,measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path);p.add_argument('source',type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.parent,a.source),sort_keys=True,indent=2))
