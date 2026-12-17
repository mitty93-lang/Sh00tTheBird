"""Experimental content-only Arabic digit classifier, no inherited model weights."""
import argparse,hashlib,json,re,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
SOURCE='3c8c83404289c49631605421830872be337d92d887e61798385aacbe9423010d'
def sha(b):return hashlib.sha256(b).hexdigest()

def parse(blob,n):
    t=re.split(rb'(?:\r?\n[ \t]*){2,}',blob.strip()); out=[]
    for b in t:
        if not b.strip():continue
        rows=b.splitlines();a=np.fromstring(b,sep=' ',dtype=np.float32)
        if not 4<=len(rows)<=100 or a.size!=13*len(rows) or not np.isfinite(a).all() or np.max(np.abs(a))>10000:
            raise ValueError('invalid feature frame')
        out.append(a.reshape(-1,13))
    if len(out)!=n:raise ValueError(f'publisher count differs: {len(out)}')
    return out

def resize(a):
    t=np.linspace(0,1,len(a))
    return np.array([np.interp(np.linspace(0,1,32),t,c) for c in a.T],dtype=np.float32).T

def normalize(x,mu,sd):return np.asarray(np.clip((x-mu)/sd,-7,7),dtype=np.float32)

def assemble(z,old=None):
    raw={sha(q.tobytes()) for q in old} if old is not None else set()
    used={sha(resize(q).tobytes()) for q in old} if old is not None else set()
    g={}
    for i,x in enumerate(z):g.setdefault(sha(resize(x).tobytes()),[]).append(i)
    by=len(z)//10
    ind=[v[0] for k,v in sorted(g.items()) if len({i//by for i in v})==1 and k not in used and sha(z[v[0]].tobytes()) not in raw]
    return np.asarray([resize(z[i]) for i in ind]),np.asarray([i//by for i in ind]),ind

class Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(13,32,5,padding=2),nn.GroupNorm(4,32),nn.GELU(),
                  nn.Conv1d(32,48,5,padding=2),nn.GroupNorm(6,48),nn.GELU(),
                  nn.AvgPool1d(2),nn.Conv1d(48,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
                  nn.AdaptiveAvgPool1d(6),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(394,64),nn.GELU(),nn.Linear(64,10))
    def forward(self,a,b):return self.head(torch.cat([self.body(a.transpose(1,2)),b],1))

def transform(x,kind):
    each=x.copy()
    for i,b in enumerate(x):
        s=int(sha(b.tobytes())[:8],16)
        if kind=='train_sparse':
            j=np.asarray([(s+7*k)%29+1 for k in range(4)])
        elif kind=='cal_pairs':
            start=2+s%9
            j=np.asarray([start,start+1,start+13,start+14])
        elif kind=='held_burst':
            start=5+s%16
            j=np.arange(start,start+8)
        else:raise ValueError('unknown view')
        keep=np.ones(32,dtype=bool);keep[j]=False
        for col in range(13):
            each[i,j,col]=np.interp(j,np.flatnonzero(keep),b[keep,col])
    return each

def optimum(rows):
    # Fixed >=98% and >=100 issued in both calibration views, aggregate correct first.
    cand=np.unique(np.concatenate([s for s,p,y in rows]))
    best=None
    for t in cand:
        q=[]
        for s,p,y in rows:
            ok=s>=t; n=int(ok.sum()); good=int((ok&(p==y)).sum())
            if n<100 or 100*good<98*n:break
            q.append((good,n))
        if len(q)==len(rows):
            v=(sum(g for g,n in q),-sum(n for g,n in q),float(t))
            if best is None or v>best:best=v
    return best[2] if best is not None else None

def probs(net,x):
    with torch.inference_mode():
        return np.concatenate([net(torch.from_numpy(v),torch.zeros((len(v),10))).softmax(1).numpy()
                               for v in np.array_split(x,1+len(x)//200)]).astype(float)
def load(path):
    n=Acoustic().eval()
    with np.load(path,allow_pickle=False) as a:
        n.load_state_dict({k:torch.from_numpy(a[k]) for k in a.files if k not in ('mu','sd','cut')},strict=True)
        return n,a['mu'],a['sd'],float(a['cut'])
def train(path,out,demo):
    if sha(path.read_bytes())!=SOURCE:raise ValueError('official archive SHA-256 differs')
    with zipfile.ZipFile(path) as z: tr=parse(z.read('Train_Arabic_Digit.txt'),6600)
    x,y,_=assemble(tr)
    known=np.array([int(sha(v.tobytes())[:8],16)%5!=0 for v in x])
    mu=x[known].mean((0,1));sd=np.maximum(x[known].std((0,1)),1e-6)
    xx=normalize(x,mu,sd)
    a=xx[known]; target=y[known];v=xx[~known];gt=y[~known]
    a=np.concatenate([a,transform(a,'train_sparse')]); target=np.tile(target,2)
    m=Acoustic(); opt=torch.optim.AdamW(m.parameters(),lr=.0018);gen=torch.Generator().manual_seed(17300)
    p=torch.from_numpy(a); q=torch.LongTensor(target)
    for _ in range(700):
        ix=torch.randint(len(p),(96,),generator=gen)
        z=m(p[ix],torch.zeros((len(ix),10))); loss=F.cross_entropy(z,q[ix]);opt.zero_grad();loss.backward();opt.step()
    m.eval()
    r=[probs(m,k) for k in [v,transform(v,'cal_pairs')]]
    cap=optimum([(x.max(1),x.argmax(1),gt) for x in r])
    # Only after model and threshold are fixed, open the official held speaker partition.
    with zipfile.ZipFile(path) as z: te=parse(z.read('Test_Arabic_Digit.txt'),2200)
    test,tt,ii=assemble(te,tr); shift=normalize(test,mu,sd)
    assert len(tt)==2175
    def metric(z,l):
        p=z.argmax(1); ok=z.max(1)>=cap if cap is not None else np.zeros(len(l),bool)
        return dict(correct=int((ok&(p==l)).sum()),wrong=int((ok&(p!=l)).sum()),forced=int((p==l).sum()),samples=len(l))
    ev={'status':'experimental_audio_content_only_not_a_complete_model_release','source_archive_sha256':SOURCE,
        'fit_unique':int(known.sum()),'fit_steps':700,'official_held_speakers':22,
        'calibration_clean':metric(r[0],gt),'calibration_paired_gap':metric(r[1],gt),
        'official_clean_comparison':metric(probs(m,shift),tt),
        'official_burst_comparison':metric(probs(m,transform(shift,'held_burst')),tt),
        'threshold':cap,'inherited_weights_used':False}
    np.savez(out/'audio-weights.npz',mu=mu,sd=sd,cut=np.nan if cap is None else cap,
              **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    (out/'audio-evaluation.json').write_text(json.dumps(ev,sort_keys=True,indent=2)+'\n')
    if demo:
        (out/'first-held-local.json').write_text(json.dumps(te[ii[0]].tolist()))
        (out/'held-truth.txt').write_text(str(int(tt[0]))+'\n')
def main():
    torch.manual_seed(17172026);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser(description=__doc__);c=p.add_subparsers(dest='mode',required=True)
    f=c.add_parser('fit');f.add_argument('archive',type=Path);f.add_argument('out',type=Path);f.add_argument('--demo',action='store_true')
    g=c.add_parser('infer');g.add_argument('input',type=Path);g.add_argument('--stress-only',action='store_true')
    a=p.parse_args()
    if a.mode=='fit':train(a.archive,a.out,a.demo);return
    with a.input.open('rb') as f:b=f.read(34001)
    if len(b)>34000:raise ValueError('oversized MFCC record')
    q=json.loads(b)
    if type(q) is not list or not 4<=len(q)<=100 or any(type(x) is not list or len(x)!=13 or
          any(type(v) not in (float,int) or not np.isfinite(v) or abs(v)>10000 for v in x) for x in q):
        raise ValueError('expected 4 to 100 frames of 13 finite bounded features')
    x=np.asarray(q,np.float32)
    if not x.any():print('{"status":"held_empty","digit":null}');return
    net,mu,sd,t=load(ROOT/'audio-weights.npz');p=normalize(resize(x)[None],mu,sd)
    if a.stress_only:p=transform(p,'held_burst')
    o=probs(net,p);value=int(o.argmax()) if o.max()>=t else None
    print(json.dumps(dict(status='diagnostic_only' if value is not None else 'held_uncertain',digit=value)))
if __name__=='__main__':main()
