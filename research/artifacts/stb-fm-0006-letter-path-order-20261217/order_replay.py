"""Replay frozen letter heads with a development-only confidence-margin search."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np,torch
from mask_gate import robust,counts
from stress_gate import reserve_grid,paired
from ladder_gate import ladder,audit
from reopen_gate import guards
from path_order import flipped,intersection
from margin_gate import GRID,features_to_score,split_development,frames_for_weight,select_weight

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
        x,y=roles(ids);left,right=[probabilities(m,remove(x,mask)) for m in models]
        best1=left.max(1);best2=right.max(1)
        margin=np.minimum(best1-np.partition(left,-2,axis=1)[:,-2],best2-np.partition(right,-2,axis=1)[:,-2])
        agree=left.argmax(1)==right.argmax(1);good=left.argmax(1)==y
        return [(float(c),float(m),bool(g)) for c,m,g,a in zip(np.minimum(best1,best2),margin,good,agree) if a]
    search,cert=split_development(cal)
    assert len(search)+len(cert)==len(cal) and not(set(search)&set(cert) or set(cal)&set(held))
    dev=[observations(search,m) for m in CAL]
    selected=select_weight(dev)
    # The ordinal weight is fixed before reading certification or held outcomes.
    certification=[observations(cert,m) for m in CAL]
    matched=frames_for_weight(certification,0)
    candidate=frames_for_weight(certification,selected)
    frozen=[observations(cal,m) for m in CAL]
    previous_cut=robust(frames_for_weight(frozen,0),25)
    matched_cut=robust(matched,25)
    candidate_cut=robust(candidate,25)
    held_features=observations(held,RESERVE)
    out={}
    for name,w,cut in [('same_cert_confidence',0,matched_cut),('same_cert_margin_mix',selected,candidate_cut),('prior_full_development',0,previous_cut)]:
        v=counts(frames_for_weight([held_features],w)[0],cut)
        out[name]=v|{'held':len(held)-sum(v.values())}
    assert out['prior_full_development']==dict(correct=267,wrong=11,held=3319)
    assert selected==1 and out['same_cert_confidence']==dict(correct=168,wrong=3,held=3426)
    assert out['same_cert_margin_mix']==dict(correct=175,wrong=3,held=3419)
    assert matched_cut==0.9748148322105408 and candidate_cut==0.9699279069900513
    levels=(0,2,4,6,8)
    totals={str(n):dict(correct=0,wrong=0,held=0) for n in levels}
    mode_totals={m:{str(n):dict(correct=0,wrong=0,held=0) for n in levels} for m in ('latch','confirm')}
    continuity=dict(reopened=0,adjacent_label_flips=0,admitted_to_held=0)
    # Keep the same rows and exact cutoff throughout. Missing patterns only change evaluation inputs.
    x,y=roles(held)
    def predict(mask):
        frame=remove(x,mask) if mask else x
        a,b=[probabilities(m,frame) for m in models]
        left=a.max(1);right=b.max(1)
        gap=np.minimum(left-np.partition(a,-2,axis=1)[:,-2],right-np.partition(b,-2,axis=1)[:,-2])
        score=(3*np.minimum(left,right).astype('float64')+gap)/4
        labels=a.argmax(1)
        accept=(labels==b.argmax(1))&(score>=candidate_cut)
        return [int(n) if flag else None for n,flag in zip(labels,accept)]
    clean=predict(())
    paths=[]
    order_totals={k:dict(correct=0,wrong=0,held=0) for k in ('ordinary','reordered','intersection')}
    order_only=[0,0]
    for mask in reserve_grid():
        stages=ladder(mask);decisions=[clean]+[predict(m) for m in stages[1:]]
        paths.append(stages)
        for level,labels in zip(levels,decisions):
            vals=np.array([-1 if v is None else v for v in labels]);yes=vals>=0
            for k,v in dict(correct=((vals==y)&yes).sum(),wrong=((vals!=y)&yes).sum(),held=(~yes).sum()).items():totals[str(level)][k]+=int(v)
        guarded=[guards(i) for i in zip(*decisions)]
        alt=flipped(mask)
        assert all(stages[i]==alt[i] for i in (0,2,4))
        other=[decisions[0],predict(alt[1]),decisions[2],predict(alt[3]),decisions[4]]
        orig=[g[1][-1] for g in guarded];altout=[guards(i)[1][-1] for i in zip(*other)]
        order_only[0]+=sum(a is not None and b is None for a,b in zip(orig,altout))
        order_only[1]+=sum(b is not None and a is None for a,b in zip(orig,altout))
        for key,arr in [('ordinary',orig),('reordered',altout),('intersection',[intersection(a,b) for a,b in zip(orig,altout)])]:
            vv=np.asarray([-1 if a is None else a for a in arr]);yes=vv>=0
            for k,value in dict(correct=((vv==y)&yes).sum(),wrong=((vv!=y)&yes).sum(),held=(~yes).sum()).items():order_totals[key][k]+=int(value)

        for kind,col in (('latch',0),('confirm',1)):
            for j,level in enumerate(levels):
                vals=np.array([-1 if v[col][j] is None else v[col][j] for v in guarded]);yes=vals>=0
                for k,v in dict(correct=((vals==y)&yes).sum(),wrong=((vals!=y)&yes).sum(),held=(~yes).sum()).items():mode_totals[kind][str(level)][k]+=int(v)
        for labels in zip(*decisions):
            for k,v in zip(continuity,audit(labels)):continuity[k]+=v
    assert totals['4']==dict(correct=3001,wrong=22,held=25753)
    assert order_totals['ordinary']==dict(correct=1668,wrong=76,held=27032)
    assert continuity==dict(reopened=1121,adjacent_label_flips=0,admitted_to_held=13385)
    return dict(input_sha256=PINS,held_rows=len(held),row_path_exposures=len(held)*len(paths),
        repeat_original=out,frozen_cutoff=candidate_cut,paths=paths,by_missing_descriptor_count=totals,decision_transitions=continuity,prefix_guard_levels=mode_totals,terminal_order_totals=order_totals,exclusive_admissions=order_only)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path);p.add_argument('source',type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.parent,a.source),sort_keys=True,indent=2))
