"""Train a temporal MFCC variant, testing a predeclared unseen contiguous-drop regime."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from sklearn.svm import SVC
from arabic_mfcc import ROOT,SOURCE,Candidate,PIN,Acoustic,sha,parse,assemble,normalize,prior,resize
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
def state(path):
    n=Acoustic().eval()
    with np.load(path,allow_pickle=False) as p:
        n.load_state_dict({k:torch.from_numpy(p[k]) for k in p.files if k not in ('mu','sd','cut')},strict=True)
        return n,p['mu'],p['sd'],float(p['cut'])
def feat(x):return np.c_[x.reshape(len(x),-1),x.mean(1),x.std(1)]
def fitting(path,out,demo):
    assert sha(path.read_bytes())==SOURCE
    with zipfile.ZipFile(path) as z:
        tr=parse(z.read('Train_Arabic_Digit.txt'),6600)
    x,y,idx=assemble(tr)
    fit=np.array([int(sha(v.tobytes())[:8],16)%5!=0 for v in x])
    model,mu,sd,old_cut=state(ROOT/'arabic-head.npz')
    old,_,_,_=state(ROOT/'arabic-head.npz')
    x0=normalize(x,mu,sd)
    a=x0[fit]; g=y[fit]; v=x0[~fit]; yv=y[~fit]
    train=np.concatenate([a,transform(a,'train_sparse')]); labels=np.tile(g,2)
    base=Candidate(ROOT/'candidate.pt',PIN)
    z=prior(base,train); xt=torch.from_numpy(train); yt=torch.LongTensor(labels)
    opt=torch.optim.AdamW(model.parameters(),lr=.0009)
    gen=torch.Generator().manual_seed(1453)
    for k in range(370):
        j=torch.randint(len(xt),(96,),generator=gen)
        loss=F.cross_entropy(model(xt[j],z[j]),yt[j]); opt.zero_grad();loss.backward();opt.step()
    clf=SVC(C=6,gamma='scale').fit(feat(train),labels)
    def scores(x):
        b=prior(base,x); r={}
        for k,n in [('previous_fixed',old),('burst_adapted',model)]:
            with torch.inference_mode():p=n(torch.from_numpy(x),b).softmax(1).numpy().astype(float)
            r[k]=(p.argmax(1),p.max(1))
        zz=np.sort(clf.decision_function(feat(x)),axis=1)
        r['matched_sequence_rbf']=(clf.predict(feat(x)),zz[:,-1]-zz[:,-2])
        return r
    cal=[scores(v),scores(transform(v,'cal_pairs'))]
    keys=list(cal[0])
    lim={k:(old_cut if k=='previous_fixed' else optimum([(d[k][1],d[k][0],yv) for d in cal])) for k in keys}
    # Lock all training and operating points before scoring official held features.
    with zipfile.ZipFile(path) as z: te=parse(z.read('Test_Arabic_Digit.txt'),2200)
    h,t,jj=assemble(te,tr); h=normalize(h,mu,sd); burst=transform(h,'held_burst')
    evidence={}
    for name,truth,rr in [('cal_clean',yv,cal[0]),('cal_pairs',yv,cal[1]),('official_clean_retrospective',t,scores(h)),('official_burst_new_regime',t,scores(burst))]:
        report={}
        for k,(p,s) in rr.items():
            q=lim[k];ok=np.zeros(len(p),bool) if q is None else s>=q
            report[k]=dict(correct=int((ok&(p==truth)).sum()),wrong=int((ok&(p!=truth)).sum()),issued=int(ok.sum()),
             forced_correct=int((p==truth).sum()),threshold=q,by_class=np.bincount(truth[p==truth],minlength=10).tolist(),
             decisions_sha256=sha(np.c_[p,ok].astype('<i8').tobytes()))
        evidence[name]=dict(n=len(truth),results=report)
    fit_clean_set={sha(v.tobytes()) for v in train}
    assert not fit_clean_set.intersection(sha(v.tobytes()) for v in burst)
    np.savez(out/'mfcc-drop-head.npz',mu=mu,sd=sd,cut=np.nan if lim['burst_adapted'] is None else lim['burst_adapted'],
             **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    out.joinpath('mfcc-drop-result.json').write_text(json.dumps(dict(source=SOURCE,fit_unique=len(a),fit_views=len(train),
      fit_steps=370,held_burst_training_view_exact_collisions=0,cal_rows=len(v),metrics=evidence),sort_keys=True,indent=2)+'\n')
    if demo:
        out.joinpath('first-held-speech.json').write_text(json.dumps(te[jj[0]].tolist()))
        out.joinpath('first-truth.txt').write_text(str(int(t[0]))+'\n')
def main():
    torch.set_num_threads(1);torch.manual_seed(145321);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    f=s.add_parser('fit');f.add_argument('zip',type=Path);f.add_argument('output',type=Path);f.add_argument('--demo',action='store_true')
    g=s.add_parser('infer');g.add_argument('input',type=Path);g.add_argument('--diagnostic-burst',action='store_true')
    a=p.parse_args()
    if a.mode=='fit':fitting(a.zip,a.output,a.demo);return
    with a.input.open('rb') as f:b=f.read(34001)
    if len(b)>34000:raise ValueError('oversized MFCC record')
    q=json.loads(b)
    if type(q) is not list or not 4<=len(q)<=100 or any(type(r) is not list or len(r)!=13 or
          any(type(v) not in (float,int) or not np.isfinite(v) or abs(v)>10000 for v in r) for r in q):
        raise ValueError('expected bounded 13-coefficient MFCC frames')
    z=np.asarray(q,np.float32)
    if not z.any():print('{"status":"held_empty","digit":null}');return
    net,mu,sd,t=state(ROOT/'mfcc-drop-head.npz');x=normalize(resize(z)[None],mu,sd)
    if a.diagnostic_burst:x=transform(x,'held_burst')
    base=Candidate(ROOT/'candidate.pt',PIN)
    with torch.inference_mode():p=net(torch.from_numpy(x),prior(base,x)).softmax(1).numpy()
    d=int(p.argmax()) if p.max()>=t else None
    print(json.dumps(dict(status='diagnostic' if d is not None else 'held_uncertain',digit=d)))
if __name__=='__main__':main()
