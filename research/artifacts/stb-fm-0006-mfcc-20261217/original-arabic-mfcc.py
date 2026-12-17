"""Original STB temporal MFCC digit head; content-only, no waveform or speaker inference."""
import argparse,hashlib,json,re,zipfile
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from sklearn.svm import SVC
from calibrated_infer import Candidate,PIN
from model import BOS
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
@torch.inference_mode()
def prior(base,x):
    arr=[]
    for q in torch.from_numpy(x).split(192):
        # The shared model receives compressed acoustic summary channels, not pixels purporting to be sound.
        a=torch.sigmoid(q[:,::2,:3])
        b=torch.tensor([[BOS,*b'digit:']]*len(q))
        out,_=base.base(b,a)
        arr.append(out[:,-1,48:58].softmax(1))
    return torch.cat(arr)
class Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(13,32,5,padding=2),nn.GroupNorm(4,32),nn.GELU(),
                  nn.Conv1d(32,48,5,padding=2),nn.GroupNorm(6,48),nn.GELU(),
                  nn.AvgPool1d(2),nn.Conv1d(48,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
                  nn.AdaptiveAvgPool1d(6),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(394,64),nn.GELU(),nn.Linear(64,10))
    def forward(self,a,b):return self.head(torch.cat([self.body(a.transpose(1,2)),b],1))
def cut(score,pred,y):
    ii=np.argsort(-score,kind='stable');ss=score[ii]; tp=np.cumsum((pred==y)[ii]); ix=np.flatnonzero(np.r_[ss[1:]!=ss[:-1],True])
    keep=[i for i in ix if i>=99 and tp[i]/(i+1)>=.98]
    return float(ss[max(keep,key=lambda j:(tp[j],-j))]) if keep else None
def train(path,out,demos):
    assert sha(path.read_bytes())==SOURCE
    with zipfile.ZipFile(path) as z:
        raw=z.read('Train_Arabic_Digit.txt')
        source=z.read('Test_Arabic_Digit.txt')
    tr=parse(raw,6600);te=parse(source,2200)
    x,y,i=assemble(tr); h,t,ii=assemble(te,tr)
    # Official test authors are independently held. Inner calibration is stable identity-based, not claimed speaker-held.
    fit=np.array([int(sha(v.tobytes())[:8],16)%5!=0 for v in x])
    mu=x[fit].mean((0,1));sd=np.maximum(x[fit].std((0,1)),1e-6)
    x=normalize(x,mu,sd); h=normalize(h,mu,sd)
    a,ya=x[fit],y[fit]; v,yv=x[~fit],y[~fit]; u=prior(Candidate(ROOT/'candidate.pt',PIN),np.concatenate([a,v,h]))
    af,vf,hf=u.split([len(a),len(v),len(h)])
    model=Acoustic();optimizer=torch.optim.AdamW(model.parameters(),lr=.0023)
    gen=torch.Generator().manual_seed(1423); xa=torch.from_numpy(a); yy=torch.LongTensor(ya)
    for k in range(460):
        ii0=torch.randint(len(a),(96,),generator=gen)
        l=F.cross_entropy(model(xa[ii0],af[ii0]),yy[ii0]);optimizer.zero_grad();l.backward();optimizer.step()
    def feat(x):return np.c_[x.reshape(len(x),-1),x.mean(1),x.std(1)]
    clf=SVC(C=6,gamma='scale').fit(feat(a),ya)
    def scored(p,b):
        with torch.inference_mode():w=model(torch.from_numpy(p),b).softmax(1).numpy().astype(float)
        q=np.sort(clf.decision_function(feat(p)),axis=1)
        old=b.numpy().astype(float)
        return {'temporal':(w.argmax(1),w.max(1)),'linearized_shared_only':(old.argmax(1),old.max(1)),
                'matched_sequence_rbf':(clf.predict(feat(p)),q[:,-1]-q[:,-2])}
    c=scored(v,vf);e=scored(h,hf)
    cutoffs={k:cut(s,p,yv) for k,(p,s) in c.items()}
    report={}
    for name,truth,rr in [('calibration',yv,c),('official_held',t,e)]:
        m={}
        for k,(p,s) in rr.items():
            q=cutoffs[k];ok=np.zeros(len(s),bool) if q is None else s>=q
            m[k]=dict(correct=int((ok&(p==truth)).sum()),wrong=int((ok&(p!=truth)).sum()),
                      issued=int(ok.sum()),forced_correct=int((p==truth).sum()),threshold=q,
                      by_class=np.bincount(truth[p==truth],minlength=10).tolist(),decisions_sha256=sha(np.c_[p,ok].astype('<i8').tobytes()))
        report[name]=dict(n=len(truth),metrics=m)
    np.savez(out/'arabic-head.npz',mu=mu,sd=sd,cut=np.nan if cutoffs['temporal'] is None else cutoffs['temporal'],
             **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    out.joinpath('arabic-result.json').write_text(json.dumps(dict(archive=SOURCE,fit=len(a),steps=460,
       official_test_speakers=22,exact_removed_from_official=2200-len(h),metrics=report,
       input_member_pins=[sha(raw),sha(source)]),sort_keys=True,indent=2)+'\n')
    if demos:
        out.joinpath('held-mfcc.json').write_text(json.dumps(te[ii[0]].tolist()))
        out.joinpath('truth.txt').write_text(str(int(t[0]))+'\n')
def main():
    torch.set_num_threads(1);torch.manual_seed(142321);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    f=sub.add_parser('fit');f.add_argument('source',type=Path);f.add_argument('out',type=Path);f.add_argument('--demo',action='store_true')
    g=sub.add_parser('infer');g.add_argument('input',type=Path)
    a=p.parse_args()
    if a.mode=='fit':train(a.source,a.out,a.demo);return
    with a.input.open('rb') as f:b=f.read(34001)
    if len(b)>34000:raise ValueError('oversized MFCC record')
    q=json.loads(b)
    if type(q) is not list or not 4<=len(q)<=100 or any(type(x) is not list or len(x)!=13 or any(type(v) not in (float,int) or not np.isfinite(v) or abs(v)>10000 for v in x) for x in q):
        raise ValueError('expected 4 to 100 frames of 13 bounded MFCC coefficients')
    a=np.asarray(q,np.float32)
    if not a.any():print('{"status":"held_empty","digit":null}');return
    net=Acoustic().eval()
    with np.load(ROOT/'arabic-head.npz',allow_pickle=False) as w:
        x=normalize(resize(a)[None],w['mu'],w['sd']);cutoff=float(w['cut'])
        net.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files if k not in ('mu','sd','cut')},strict=True)
    with torch.inference_mode():z=net(torch.from_numpy(x),prior(Candidate(ROOT/'candidate.pt',PIN),x)).softmax(1).numpy()
    digit=int(z.argmax()) if z.max()>=cutoff else None
    print(json.dumps(dict(status='diagnostic' if digit is not None else 'held_uncertain',digit=digit)))
if __name__=='__main__':main()
