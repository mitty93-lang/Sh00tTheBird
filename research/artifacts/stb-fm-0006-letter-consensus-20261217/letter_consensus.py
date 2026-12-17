"""Calibration-only selective consensus on two exact STB letter heads."""
import argparse,json,sys,zipfile
from pathlib import Path
import numpy as np,torch
A='letter-balanced-head.npz';B='letter-triplet-head.npz'
CAL=[(0,1,2,3),(4,5,6,7),(8,9,10,15)]
RESERVE=(11,12,13,14)
def agree(x,y):
    return x.argmax(1)==y.argmax(1),np.minimum(x.max(1),y.max(1))
def gate(v,good,match):
    for t in sorted(set(map(float,v))):
        take=(v>=t)&match
        if take.sum()>=100 and good[take].mean()>=.98:return t
    return None
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path);p.add_argument('source',type=Path)
    a=p.parse_args();sys.path.insert(0,str(a.parent.resolve()))
    from letter_triplet import Model,split,encode,remove,probabilities,sha,PIN
    torch.set_num_threads(1)
    if sha(a.source.read_bytes())!=PIN:raise ValueError('source pin mismatch')
    with zipfile.ZipFile(a.source) as z: raw=z.read('letter-recognition.data')
    rows=[(ord(r[0])-65,*map(int,r[1:])) for r in (l.split(',') for l in raw.decode().splitlines() if l)]
    _,cal,held=split(rows)
    assert set(CAL).isdisjoint([RESERVE]) and len(cal)==2146 and len(held)==3597
    def load(name):
        model=Model()
        f=a.parent/name
        expected={A:'53e2b4f4480eaebac692e0b24fdc3243acb2d099bcb9a499b7cd200f39e7fc78',B:'6701f1e21357518935cd5fa1dc776d3a84c8a4313e400f35f249b0a85ea074f8'}
        if sha(f.read_bytes())!=expected[name]:raise ValueError('model dependency pin differs')
        with np.load(f,allow_pickle=False) as w:
            model.load_state_dict({k:torch.from_numpy(w[k]) for k in model.state_dict()},strict=True)
            return model,float(w['cut']),sha(f.read_bytes())
    first,prior,ah=load(A); second,new,bh=load(B)
    def roles(ids):
        return encode([list(rows[i][1:]) for i in ids])[0],np.array([rows[i][0] for i in ids])
    cx,cy=roles(cal)
    def predict(x):return probabilities(first,x),probabilities(second,x)
    c=[predict(remove(cx,k)) for k in CAL]; data=[agree(x,y) for x,y in c]
    conf=np.concatenate([v for _,v in data]); matched=np.concatenate([v for v,_ in data]); good=np.concatenate([x.argmax(1)==cy for x,_ in c])
    t=gate(conf,good,matched)
    hx,hy=roles(held);x,y=predict(remove(hx,RESERVE));pair,v=agree(x,y)
    out={}
    for label,s,m in [('consensus',x,pair&(v>=t) if t is not None else np.zeros(len(x),bool)),('prior',x,x.max(1)>=prior),('triplet',y,y.max(1)>=new),('uncalibrated_agreement',x,pair)]:
        ok=s.argmax(1)==hy
        out[label]=dict(correct=int((ok&m).sum()),wrong=int((~ok&m).sum()),held=int((~m).sum()))
    print(json.dumps(dict(cal_rows=len(cal),cal_masks=CAL,hold_rows=len(held),reserved_mask=RESERVE,prior_weights_sha256=ah,triplet_weights_sha256=bh,threshold=t,measurements=out),sort_keys=True,indent=2))
if __name__=='__main__':main()
