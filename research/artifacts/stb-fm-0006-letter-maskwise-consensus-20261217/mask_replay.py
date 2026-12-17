"""Replay frozen letter heads with mask-wise development constraints."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np,torch
from mask_gate import robust,counts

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
    frames=[]
    for mask in CAL:
        _,scores,agree,correct=observations(cal,mask)
        frames.append([(float(s),bool(c)) for s,m,c in zip(scores,agree,correct) if m])
    pooled=robust([sum(frames,[])],100)
    separate=robust(frames,25)
    _,scores,agree,correct=observations(held,RESERVE)
    held_rows=[(float(s),bool(c)) for s,m,c in zip(scores,agree,correct) if m]
    out={}
    for name,cut in [('pooled',pooled),('maskwise',separate)]:
        v=counts(held_rows,cut)
        out[name]=v|{'held':len(held)-sum(v.values())}
    assert out['pooled']==dict(correct=420,wrong=23,held=3154)
    return dict(input_sha256=PINS,development_rows=len(cal),calibration_masks=CAL,eval_rows=len(held),reserved_mask=RESERVE,
        pooled_cutoff=pooled,maskwise_cutoff=separate,pooled_development_by_mask=[counts(x,pooled) for x in frames],
        maskwise_development_by_mask=[counts(x,separate) for x in frames],measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path);p.add_argument('source',type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.parent,a.source),sort_keys=True,indent=2))
