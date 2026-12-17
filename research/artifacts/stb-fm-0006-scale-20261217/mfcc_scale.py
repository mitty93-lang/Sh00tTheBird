"""STB-FM-0006 scale-corrected acoustic trajectories under feature shift and gain."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from sklearn.svm import SVC
from arabic_mfcc import ROOT,SOURCE,Candidate,PIN,Acoustic,sha,parse,assemble,normalize,prior,resize
from mfcc_drop import state,optimum,feat

def center(x):
    """Center the temporal trajectory independently for every coefficient."""
    a=np.asarray(x,dtype=np.float64)
    q=a-a.mean(axis=1,keepdims=True)
    return q.astype(np.float32)

def standard(x, reference):
    q=center(x).astype(np.float64)
    rms=np.sqrt(np.mean(q*q,axis=1,keepdims=True))
    return (np.divide(q,rms,out=np.zeros_like(q),where=rms>1e-7)*reference).astype(np.float32)

def mask(x,mode):
    if mode!='held':raise ValueError('unknown profile')
    q=x.copy()
    for j,s in enumerate(x):
        key=int(sha(s.tobytes())[:8],16)
        offsets=np.array([((key >> (2*i))&7)-3 for i in range(13)],np.float32)*.625
        factors = np.array([(.35,.55,1.4,2.,3.2)[(key>>(i%17))%5] for i in range(13)],np.float32)
        q[j]=q[j]*factors+offsets
    return q

def predict(base,network,x):
    with torch.inference_mode():
        p=[]
        for v in np.array_split(x,1+len(x)//256):
            a=prior(base,v)
            p.append(network(torch.from_numpy(v),a).softmax(1).numpy().astype(float))
    q=np.concatenate(p)
    return q.argmax(1),q.max(1)

def fit(path,out,demo=False):
    if sha(path.read_bytes())!=SOURCE:raise ValueError('official corpus pin differs')
    with zipfile.ZipFile(path) as z: tr=parse(z.read('Train_Arabic_Digit.txt'),6600)
    x,y,_=assemble(tr); take=np.array([int(sha(v.tobytes())[:8],16)%5!=0 for v in x])
    previous,mu,sd,previous_t=state(ROOT/'mfcc-center.npz')
    renewed,_,_,_=state(ROOT/'mfcc-center.npz')
    base=Candidate(ROOT/'candidate.pt',PIN)
    nx=normalize(x,mu,sd); a=nx[take];c=nx[~take]; gt=y[~take]
    ref=np.median(np.sqrt(np.mean(center(a).astype(np.float64)**2,axis=1)),axis=0).astype(np.float32)
    d=standard(a,ref);labels=y[take];derived=prior(base,d)
    v=torch.from_numpy(d); q=torch.LongTensor(labels); pairs=len(a)
    op=torch.optim.AdamW(renewed.parameters(),lr=.00065);g=torch.Generator().manual_seed(172321)
    for _ in range(300):
        j=torch.randint(pairs,(72,),generator=g)
        loss=F.cross_entropy(renewed(v[j],derived[j]),q[j])
        op.zero_grad();loss.backward();op.step()
    svm=SVC(C=6,gamma='scale').fit(feat(d),labels)
    def scores(x):
        q=standard(x,ref);z=np.sort(svm.decision_function(feat(q)),axis=1)
        return {'updated':predict(base,renewed,q),'frozen_prior':predict(base,previous,center(x)),
                'matched_sequence_rbf':(svm.predict(feat(q)),z[:,-1]-z[:,-2])}
    cv={'cal_clean':scores(c)}
    t={k:(previous_t if k=='frozen_prior' else optimum([(s[k][1],s[k][0],gt) for s in cv.values()]))
       for k in cv['cal_clean']}
    with zipfile.ZipFile(path) as z:te=parse(z.read('Test_Arabic_Digit.txt'),2200)
    o,j,ix=assemble(te,tr); h=normalize(o,mu,sd); held=mask(h,'held')
    assert not {sha(z.tobytes()) for z in d}.intersection(sha(z.tobytes()) for z in held)
    cv['held_clean_retrospective']=scores(h);cv['held_shift_and_gain']=scores(held)
    res={}
    for name,ss in cv.items():
        y0=gt if name.startswith('cal') else j
        res[name]={'n':len(y0),'metrics':{}}
        for k,(p,s) in ss.items():
            step=t[k]; m=np.zeros(len(s),bool) if step is None else s>=step
            res[name]['metrics'][k]=dict(correct=int((m&(p==y0)).sum()),wrong=int((m&(p!=y0)).sum()),
              forced_correct=int((p==y0).sum()),issued=int(m.sum()),threshold=step,
              by_class_forced_correct=np.bincount(y0[p==y0],minlength=10).tolist(),digest=sha(np.c_[p,m].astype('<i8').tobytes()))
    np.savez(out/'mfcc-scale.npz',mu=mu,sd=sd,reference=ref,cut=np.nan if t['updated'] is None else t['updated'],
             **{k:v.detach().numpy() for k,v in renewed.state_dict().items()})
    out.joinpath('scale-results.json').write_text(json.dumps(dict(source_sha256=SOURCE,original_fit_rows=len(a),fit_views=len(d),
        cal_rows=len(c),steps=300,official_held_speakers=22,modified_held_transform=True,novel_held_speakers=False,held_stress_train_exact_collisions=0,results=res),sort_keys=True,indent=2)+'\n')
    if demo:
        out.joinpath('first-held-local.json').write_text(json.dumps(te[ix[0]].tolist()))
        out.joinpath('truth.txt').write_text(str(int(j[0]))+'\n')

def main():
    torch.set_num_threads(1);torch.manual_seed(172321);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    f=s.add_parser('fit');f.add_argument('archive',type=Path);f.add_argument('out',type=Path);f.add_argument('--demo',action='store_true')
    r=s.add_parser('infer');r.add_argument('input',type=Path);r.add_argument('--diagnostic-offset',action='store_true')
    a=p.parse_args()
    if a.mode=='fit':fit(a.archive,a.out,a.demo);return
    with a.input.open('rb') as fp:b=fp.read(34001)
    if len(b)>34000:raise ValueError('oversized feature record')
    q=json.loads(b)
    if type(q) is not list or not 4<=len(q)<=100 or any(type(x) is not list or len(x)!=13 or
          any(type(k) not in (int,float) or not np.isfinite(k) or abs(k)>10000 for k in x) for x in q):
        raise ValueError('expected bounded 13-dimensional MFCC frames')
    x=np.asarray(q,np.float32)
    if not x.any():print('{"status":"held_empty","digit":null}');return
    with np.load(ROOT/'mfcc-scale.npz',allow_pickle=False) as weights:
        mu,sd,t,ref=[weights[k] for k in ('mu','sd','cut','reference')]
        net=Acoustic()
        net.load_state_dict({k:torch.from_numpy(weights[k]) for k in net.state_dict()},strict=True)
        net.eval()
    xv=normalize(resize(x)[None],mu,sd)
    if a.diagnostic_offset:xv=mask(xv,'held')
    p,c=predict(Candidate(ROOT/'candidate.pt',PIN),net,standard(xv,ref))
    v=int(p[0]) if c[0]>=t else None
    print(json.dumps(dict(status='diagnostic' if v is not None else 'held_uncertain',digit=v)))
if __name__=='__main__':main()
