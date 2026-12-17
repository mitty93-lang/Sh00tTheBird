"""STB-FM-0006 utterance-wide MFCC offset stress with paired-view consistency training."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from sklearn.svm import SVC
from arabic_mfcc import ROOT,SOURCE,Candidate,PIN,Acoustic,sha,parse,assemble,normalize,prior,resize
from mfcc_drop import state,optimum,feat

def mask(x,mode):
    v=x.copy()
    for j,s in enumerate(x):
        key=int(sha(s.tobytes())[:8],16)
        sign=np.where((key >> np.arange(13))&1,1.,-1.)
        if mode=='fit': magnitude=.28; columns=np.arange(13)[::2]
        elif mode=='cal': magnitude=.45; columns=np.arange(13)[::2]
        elif mode=='held': magnitude=.80; columns=np.arange(13)[1::2]
        else:raise ValueError('unknown stress profile')
        v[j,:,columns]+=np.broadcast_to((sign[columns]*magnitude)[:,None],(len(columns),32))
    return v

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
    previous,mu,sd,previous_t=state(ROOT/'mfcc-coefficients.npz')
    renewed,_,_,_=state(ROOT/'mfcc-coefficients.npz')
    base=Candidate(ROOT/'candidate.pt',PIN)
    nx=normalize(x,mu,sd); a=nx[take];c=nx[~take]; gt=y[~take]
    d=np.concatenate([a,mask(a,'fit')]);labels=np.tile(y[take],2);derived=prior(base,d)
    v=torch.from_numpy(d); q=torch.LongTensor(labels); pairs=len(a)
    op=torch.optim.AdamW(renewed.parameters(),lr=.00065);g=torch.Generator().manual_seed(155321)
    for _ in range(225):
        j=torch.randint(pairs,(72,),generator=g)
        clean=renewed(v[j],derived[j]);offset=renewed(v[j+pairs],derived[j+pairs])
        ce=(F.cross_entropy(clean,q[j])+F.cross_entropy(offset,q[j]))/2
        agreement=F.mse_loss(clean.softmax(1),offset.softmax(1))
        loss=ce+.25*agreement;op.zero_grad();loss.backward();op.step()
    svm=SVC(C=6,gamma='scale').fit(feat(d),labels)
    def scores(x):
        z=np.sort(svm.decision_function(feat(x)),axis=1)
        return {'updated':predict(base,renewed,x),'frozen_prior':predict(base,previous,x),
                'matched_sequence_rbf':(svm.predict(feat(x)),z[:,-1]-z[:,-2])}
    cv={'cal_clean':scores(c),'cal_offset_even':scores(mask(c,'cal'))}
    t={k:(previous_t if k=='frozen_prior' else optimum([(s[k][1],s[k][0],gt) for s in cv.values()]))
       for k in cv['cal_clean']}
    with zipfile.ZipFile(path) as z:te=parse(z.read('Test_Arabic_Digit.txt'),2200)
    o,j,ix=assemble(te,tr); h=normalize(o,mu,sd); held=mask(h,'held')
    assert not {sha(z.tobytes()) for z in d}.intersection(sha(z.tobytes()) for z in held)
    cv['held_clean_retrospective']=scores(h);cv['held_odd_offset']=scores(held)
    res={}
    for name,ss in cv.items():
        y0=gt if name.startswith('cal') else j
        res[name]={'n':len(y0),'metrics':{}}
        for k,(p,s) in ss.items():
            step=t[k]; m=np.zeros(len(s),bool) if step is None else s>=step
            res[name]['metrics'][k]=dict(correct=int((m&(p==y0)).sum()),wrong=int((m&(p!=y0)).sum()),
              forced_correct=int((p==y0).sum()),issued=int(m.sum()),threshold=step,
              by_class_forced_correct=np.bincount(y0[p==y0],minlength=10).tolist(),digest=sha(np.c_[p,m].astype('<i8').tobytes()))
    np.savez(out/'mfcc-common-offset.npz',mu=mu,sd=sd,cut=np.nan if t['updated'] is None else t['updated'],
             **{k:v.detach().numpy() for k,v in renewed.state_dict().items()})
    out.joinpath('common-offset-results.json').write_text(json.dumps(dict(source_sha256=SOURCE,original_fit_rows=len(a),fit_views=len(d),
        cal_rows=len(c),steps=225,official_held_speakers=22,held_stress_train_exact_collisions=0,results=res),sort_keys=True,indent=2)+'\n')
    if demo:
        out.joinpath('first-held-local.json').write_text(json.dumps(te[ix[0]].tolist()))
        out.joinpath('truth.txt').write_text(str(int(j[0]))+'\n')

def main():
    torch.set_num_threads(1);torch.manual_seed(155321);torch.use_deterministic_algorithms(True)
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
    net,mu,sd,t=state(ROOT/'mfcc-common-offset.npz'); xv=normalize(resize(x)[None],mu,sd)
    if a.diagnostic_offset:xv=mask(xv,'held')
    p,c=predict(Candidate(ROOT/'candidate.pt',PIN),net,xv)
    v=int(p[0]) if c[0]>=t else None
    print(json.dumps(dict(status='diagnostic' if v is not None else 'held_uncertain',digit=v)))
if __name__=='__main__':main()
