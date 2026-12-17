"""Opt-in residual letter head for three-feature structured descriptor failures."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesClassifier

ROOT=Path(__file__).resolve().parent
PIN='3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f'
SEED=192321
def sha(b):return hashlib.sha256(b).hexdigest()

def split(rows):
    """Use first 16k as development, last 4k as publisher-style holdout; group duplicates."""
    seen={}; roles=[[],[],[]]
    for i,row in enumerate(rows):
        x=tuple(row[1:])
        if x in seen: continue
        seen[x]=i
        role=2 if i>=16000 else int(int(sha(bytes(x))[:8],16)%7==0)
        roles[role].append(i)
    return roles

def encode(rows):
    if type(rows) is not list or not 1<=len(rows)<=5000:raise ValueError('expected 1-5000 descriptor records')
    for r in rows:
        if type(r) is not list or len(r)!=16 or any(x is not None and (type(x) is not int or not 0<=x<=15) for x in r):
            raise ValueError('expected 16 integers in 0..15 or null')
    num=np.array([[0 if x is None else x/15 for x in r] for r in rows],dtype=np.float32)
    mask=np.array([[x is not None for x in r] for r in rows],np.float32)
    return np.concatenate([num,mask],axis=1),mask.sum(1)

def remove(data,cols):
    q=data.copy()
    q[:,cols]=0
    q[:,np.asarray(cols)+16]=0
    return q

FRESH=(12,13,14)
EDGE=(12,14)
def diverse_masks(x, salt):
    q=x.copy()
    # Balance every permitted pair by cycling a fixed pseudorandom permutation
    # rather than choosing masks from any label or any held example.
    from itertools import combinations
    allpairs=np.array([p for p in combinations(range(16),3) if p!=FRESH])
    order=np.random.default_rng(salt).permutation(len(allpairs))
    cols=allpairs[order[np.arange(len(x))%len(allpairs)]]
    rr=np.arange(len(x))[:,None]
    q[rr,cols]=0
    q[rr,cols+16]=0
    return q

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Linear(32,192)
        self.branch=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.GELU(),nn.Linear(192,192))
        self.final=nn.Sequential(nn.LayerNorm(192),nn.GELU(),nn.Linear(192,26))
    def forward(self,x):
        u=self.first(x)
        return self.final(u+self.branch(u))

def probabilities(net,x):
    with torch.inference_mode():
        return np.concatenate([net(torch.from_numpy(v)).softmax(1).numpy() for v in np.array_split(x,1+len(x)//500)])

def cutoff(conf,ok):
    for v in sorted(set(map(float,conf))):
        a=conf>=v
        if a.sum()>=100 and np.mean(ok[a])>=.98:return v
    return 2.

def fit(path,out):
    if sha(path.read_bytes())!=PIN:raise ValueError('UCI corpus pin differs')
    with zipfile.ZipFile(path) as z:return _fit(z.read('letter-recognition.data'),out)
def _fit(data,out):
    rows=[(ord(a[0])-65,*map(int,a[1:])) for a in (line.split(',') for line in data.decode('ascii').splitlines() if line)]
    if len(rows)!=20000:raise ValueError('unexpected corpus size')
    role=split(rows)
    assert sum(map(len,role))==len({row[1:] for row in rows})
    vals=[]
    for r in role: vals.append((np.concatenate([encode([list(rows[i][1:]) for i in r[k:k+4096]])[0] for k in range(0,len(r),4096)]),np.array([rows[i][0] for i in r])))
    (x,y),(v,vy),(h,hy)=vals
    frames=[x,diverse_masks(x,SEED),diverse_masks(x,SEED+1)]
    tr=np.concatenate(frames)
    targets=np.tile(y,len(frames))
    m=Model()
    prior=Model()
    parent=ROOT/'letter-balanced-head.npz'
    if sha(parent.read_bytes())!='53e2b4f4480eaebac692e0b24fdc3243acb2d099bcb9a499b7cd200f39e7fc78':raise ValueError('exact prior model pin differs')
    with np.load(parent,allow_pickle=False) as w:
        pcut=float(w['cut'])
        saved={k:torch.from_numpy(w[k]) for k in prior.state_dict()}
        prior.load_state_dict(saved)
        m.load_state_dict(saved)
    opt=torch.optim.AdamW(m.parameters(),lr=.00065)
    t=torch.from_numpy(tr);p=torch.LongTensor(targets)
    g=torch.Generator().manual_seed(SEED)
    for _ in range(360):
        idx=torch.randint(len(t),(128,),generator=g)
        loss=nn.functional.cross_entropy(m(t[idx]),p[idx])
        opt.zero_grad();loss.backward();opt.step()
    tree=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=1,random_state=SEED,n_jobs=2).fit(tr,targets)
    def evaluate(q):
        return {'continued':probabilities(m,q),'frozen_prior':probabilities(prior,q),'matched_extra_trees':tree.predict_proba(q)}
    cv=[evaluate(v),evaluate(diverse_masks(v,SEED+2))]
    k={name:cutoff(np.concatenate([s[name].max(1) for s in cv]),np.concatenate([s[name].argmax(1)==vy for s in cv])) for name in cv[0]}; k['frozen_prior']=pcut
    cases={'held_clean_retrospective':(h,hy),'held_edge_count_loss_retrospective':(remove(h,EDGE),hy),'held_unseen_edge_triplet':(remove(h,FRESH),hy)}
    results={}
    for case,(features,labels) in cases.items():
        results[case]={}
        for name,prob in evaluate(features).items():
            pred=prob.argmax(1);good=pred==labels;accepted=prob.max(1)>=k[name]
            results[case][name]=dict(correct=int((accepted&good).sum()),wrong=int((accepted&~good).sum()),
                forced_correct=int(good.sum()),issued=int(accepted.sum()),threshold=k[name])
    out.joinpath('letter-triplet-results.json').write_text(json.dumps(dict(source_sha256=PIN,fit_rows=len(x),calibration_rows=len(v),held_rows=len(h),
              removed_exact_vectors=20000-sum(map(len,role)),fit_updates=360,fit_views=len(tr),fresh_triplet=list(FRESH),held_cohort_previously_measured=True,genuine_held_source=True,
              unseen_font_identity_not_asserted=True,results=results),sort_keys=True,indent=2)+'\n')
    np.savez(out/'letter-triplet-head.npz',cut=k['continued'],**{name:v.detach().numpy() for name,v in m.state_dict().items()})
    out.joinpath('demo.json').write_text(json.dumps([list(rows[i][1:]) for i in role[-1][:8]]))
    out.joinpath('demo-truth.json').write_text(json.dumps([chr(rows[i][0]+65) for i in role[-1][:8]]))

def infer(raw,diagnostic):
    x,n=encode(raw)
    eligible=n==16
    if diagnostic:x=remove(x,FRESH if diagnostic=='fresh' else EDGE)
    m=Model()
    with np.load(ROOT/'letter-triplet-head.npz',allow_pickle=False) as p:
        m.load_state_dict({k:torch.from_numpy(p[k]) for k in m.state_dict()},strict=True)
        t=float(p['cut'])
    s=probabilities(m,x)
    return [dict(letter=chr(65+int(v.argmax())) if a and float(v.max())>=t else None,
                 status='descriptor_diagnostic' if a and float(v.max())>=t else 'held')
            for a,v in zip(eligible,s)]
def main():
    torch.set_num_threads(1);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('fit');a.add_argument('archive',type=Path);a.add_argument('out',type=Path)
    a=s.add_parser('infer');a.add_argument('input',type=Path);a.add_argument('--diagnostic',choices=('fresh','edge'))
    a=p.parse_args()
    try:
        if a.cmd=='fit':fit(a.archive,a.out)
        else:
            with a.input.open('rb') as fp: raw=fp.read(262145)
            if len(raw)>262144:raise ValueError('oversized input')
            print(json.dumps(infer(json.loads(raw),a.diagnostic)))
    except (ValueError,TypeError,OSError,KeyError) as e:p.exit(2,'Letter descriptor held: '+str(e)+'\n')
if __name__=='__main__':main()
