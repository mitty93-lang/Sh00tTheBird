"""Fresh fixed clean model; measure synthetic mispairing of exact held letter descriptors."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from transfer import PIN,grouped
from cross_layout import LAYOUTS,project
from pairing import union
from sparse_join import unique_pairs
from window import window_rows
from interval import unique_interval
from calibrate import blocks
from adaptive import blocks as adaptive_blocks
from mixed import blocks as mixed_blocks
from jitter import blocks as jitter_blocks
from reconcile import reconcile
from collision import guarded
from audit_votes import accepts,support
from vote_calibrate import calibrate
from fusion import fused,threshold
from weighted import choose,infer
from margin import margin
from normalized import normalized
from floor_vote import floor_vote
from rival import rival_gap
from stacking import folds,features,fit as fit_stack
from blend import blend
from forest import make_forest,gaps
from forest_full import full_forest
from histogram import fit as fit_histogram
from neighbors import fit as fit_neighbors
def run(src):
    if hashlib.sha256(src.read_bytes()).hexdigest()!=PIN:raise ValueError('original corpus pin mismatch')
    with zipfile.ZipFile(src) as z:raw=z.read('letter-recognition.data')
    rows=[(ord(c[0])-65,*map(int,c[1:])) for c in (l.split(',') for l in raw.decode().splitlines() if l)]
    train,dev,held=grouped(rows);assert (len(train),len(dev),len(held))==(12925,2146,3597)
    x=np.asarray([rows[i][1:] for i in train],dtype=np.float32)/15
    clean=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1).fit(np.column_stack((x,np.ones_like(x))),[rows[i][0] for i in train])
    specialists={m:ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1)
                 .fit(project(x,(),mask),[rows[i][0] for i in train]) for m,mask in LAYOUTS.items()}
    def view(row,mode):return [None if j in LAYOUTS[mode] else v for j,v in enumerate(row)]
    attributes=[rows[i][1:] for i in held];labels=[rows[i][0] for i in held]
    a=[view(row,'A') for row in attributes];b=[view(row,'B') for row in attributes]
    overlap=tuple(sorted(set(range(16))-set(LAYOUTS['A'])-set(LAYOUTS['B'])))
    keys=[tuple(r[j] for j in overlap) for r in attributes]
    h=np.asarray(attributes,dtype=np.float32)/15
    specialists_labels={m:specialists[m].predict(project(h,(),mask)) for m,mask in LAYOUTS.items()}
    d=np.asarray([rows[i][1:] for i in dev],dtype=np.float32)/15
    dp=clean.predict(np.column_stack((d,np.ones_like(d))))
    da,db=[specialists[m].predict(project(d,(),LAYOUTS[m])) for m in ('A','B')]
    global_q,class_q=calibrate([(int(p),support(p,a,b),int(p==rows[i][0]))
                               for p,a,b,i in zip(dp,da,db,dev)],range(26))
    def counts(model,matrix):return np.rint(model.predict_proba(matrix)*48).astype(int)
    hp={m:counts(specialists[m],project(h,(),LAYOUTS[m])) for m in ('A','B')}
    dv=[counts(clean,np.column_stack((d,np.ones_like(d)))),
        *[counts(specialists[m],project(d,(),LAYOUTS[m])) for m in ('A','B')]]
    de=[fused([v[i].tolist() for v in dv]) for i in range(len(dev))]
    nref=sum(support(p,a,b)==3 for p,a,b in zip(dp,da,db))
    cutoff=threshold([q for _,q in de],nref)
    d_vectors=[[v[i].tolist() for v in dv] for i in range(len(dev))]
    weight,loss=choose(d_vectors,[rows[i][0] for i in dev])
    wc=threshold([infer(v,weight)[1] for v in d_vectors],nref)
    mc=threshold([margin(v,weight)[1] for v in d_vectors],nref)
    nc=threshold([normalized(v,weight)[1] for v in d_vectors],nref)
    fc=threshold([floor_vote(v,weight)[1] for v in d_vectors],nref)
    rival_cutoff=threshold([rival_gap(v,weight)[1] for v in d_vectors],nref)
    sa,sb=folds(dev)
    assert len(sa)+len(sb)==len(dev) and not set(sa)&set(sb)
    stacked=fit_stack(dv,[rows[i][0] for i in dev],sa)
    probs=stacked.predict_proba(features(dv)[sb])
    sr=sum(support(dp[i],da[i],db[i])==3 for i in sb)
    sc=threshold(probs.max(axis=1).tolist(),sr)
    dev_parent=sum(w*v[sb] for w,v in zip(weight,dv))/288
    dev_blend=blend(dev_parent,probs,stacked.classes_)
    bc=threshold(dev_blend.max(axis=1).tolist(),sr)
    rf=make_forest(np.column_stack((x,np.ones_like(x))),[rows[i][0] for i in train])
    _,df=gaps(rf.predict_proba(np.column_stack((d,np.ones_like(d)))))
    rc=threshold(df.tolist(),nref)
    ff=full_forest(np.column_stack((x,np.ones_like(x))),[rows[i][0] for i in train])
    _,fd=gaps(ff.predict_proba(np.column_stack((d,np.ones_like(d)))))
    f_cutoff=threshold(fd.tolist(),nref)
    hg=fit_histogram(x,[rows[i][0] for i in train])
    _,hd=gaps(hg.predict_proba(d))
    h_cutoff=threshold(hd.tolist(),nref)
    kn=fit_neighbors(x,[rows[i][0] for i in train])
    _,kd=gaps(kn.predict_proba(d))
    k_cutoff=threshold(kd.tolist(),nref)
    out={}
    for name,lmod,rmod in [('complete',None,None),('mild_dropout',5,7),('dense_dropout',2,3)]:
        left=[i for i,rowid in enumerate(held) if lmod is None or rowid%lmod!=0]
        right=[i for i,rowid in reversed(list(enumerate(held))) if rmod is None or rowid%rmod!=1]
        candidates={'overlap':unique_pairs([(i,keys[i]) for i in left],[(i,keys[i]) for i in right]),
                    'identity':unique_pairs([(i,held[i]) for i in left],[(i,held[i]) for i in right])}
        # Fixed per-record deterministic time perturbation; never fits to labels.
        for magnitude in (0,1,2,5):
            lv=[(held[i]//64,(i,keys[i],held[i])) for i in left]
            rv=[(held[i]//64,(i,keys[i],held[i]+(17,-24)[(held[i]%64)//32]+
                 ((held[i]*7)%(magnitude*2+1)-magnitude))) for i in right]
            exact=mixed_blocks(lv,rv)
            interval=jitter_blocks(lv,rv)
            candidates[f'exact_mixed_jitter_{magnitude}']=exact
            candidates[f'interval_mixed_jitter_{magnitude}']=interval
            candidates[f'reconciled_jitter_{magnitude}']=reconcile(exact,interval)
            candidates[f'guarded_jitter_{magnitude}']=guarded(exact,interval,
                [(i,(g,k)) for g,(i,k,t) in lv],[(i,(g,k)) for g,(i,k,t) in rv])
        report={}
        for k,pairs in candidates.items():
            values=[union(a[i],b[j],'strict',held[i],held[j]) for i,j in pairs]
            assert all(v is not None for v in values)
            x2=np.asarray(values,dtype=np.float32)/15
            pred=clean.predict(np.column_stack((x2,np.ones_like(x2)))) if values else []
            good=sum(int(p==labels[i]) for p,(i,j) in zip(pred,pairs))
            votes={}
            for minimum in (1,2,3):
                sel=[(p,i,j) for p,(i,j) in zip(pred,pairs)
                     if accepts(p,specialists_labels['A'][i],specialists_labels['B'][j],minimum)]
                hits=sum(int(p==labels[i]) for p,i,_ in sel)
                votes[str(minimum)]=dict(accepted=len(sel),correct=hits,wrong=len(sel)-hits,mispairs=sum(i!=j for _,i,j in sel))
            for title,rule in [('global_dev',lambda p:global_q),('class_dev',lambda p:class_q[int(p)])]:
                sel=[(p,i,j) for p,(i,j) in zip(pred,pairs)
                     if support(p,specialists_labels['A'][i],specialists_labels['B'][j])>=rule(p)]
                hits=sum(int(p==labels[i]) for p,i,_ in sel)
                votes[title]=dict(accepted=len(sel),correct=hits,wrong=len(sel)-hits,mispairs=sum(i!=j for _,i,j in sel))
            if values:
                cp=counts(clean,np.column_stack((x2,np.ones_like(x2))))
                en=[(fused([v.tolist(),hp['A'][i].tolist(),hp['B'][j].tolist()]),i,j)
                    for v,(i,j) in zip(cp,pairs)]
            else: en=[]
            chosen=[(p,i,j) for (p,q),i,j in en if q>=cutoff]
            e_good=sum(p==labels[i] for p,i,_ in chosen)
            votes['fusion_development_coverage']=dict(accepted=len(chosen),correct=e_good,
                wrong=len(chosen)-e_good,mispairs=sum(i!=j for _,i,j in chosen))
            chosen=[]
            if values:
                for v,(i,j) in zip(cp,pairs):
                    pp,ss=infer([v.tolist(),hp['A'][i].tolist(),hp['B'][j].tolist()],weight)
                    if ss>=wc:chosen.append((pp,i,j))
            wg=sum(p==labels[i] for p,i,_ in chosen)
            votes['weighted_development_coverage']=dict(accepted=len(chosen),correct=wg,
                wrong=len(chosen)-wg,mispairs=sum(i!=j for _,i,j in chosen))
            selected=[]
            if values:
                for v,(i,j) in zip(cp,pairs):
                    pp,ss=margin([v.tolist(),hp['A'][i].tolist(),hp['B'][j].tolist()],weight)
                    if ss>=mc:selected.append((pp,i,j))
            gm=sum(p==labels[i] for p,i,_ in selected)
            votes['weighted_margin_coverage']=dict(accepted=len(selected),correct=gm,
                wrong=len(selected)-gm,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                for v,(i,j) in zip(cp,pairs):
                    pp,ss=normalized([v.tolist(),hp['A'][i].tolist(),hp['B'][j].tolist()],weight)
                    if ss>=nc:selected.append((pp,i,j))
            gn=sum(p==labels[i] for p,i,_ in selected)
            votes['normalized_margin_coverage']=dict(accepted=len(selected),correct=gn,
                wrong=len(selected)-gn,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                for v,(i,j) in zip(cp,pairs):
                    pp,ss=floor_vote([v.tolist(),hp['A'][i].tolist(),hp['B'][j].tolist()],weight)
                    if ss>=fc:selected.append((pp,i,j))
            gf=sum(p==labels[i] for p,i,_ in selected)
            votes['minimum_view_support']=dict(accepted=len(selected),correct=gf,
                wrong=len(selected)-gf,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                for v,(i,j) in zip(cp,pairs):
                    pp,ss=rival_gap([v.tolist(),hp['A'][i].tolist(),hp['B'][j].tolist()],weight)
                    if ss>=rival_cutoff:selected.append((pp,i,j))
            rg=sum(p==labels[i] for p,i,_ in selected)
            votes['weakest_rival_gap']=dict(accepted=len(selected),correct=rg,
                wrong=len(selected)-rg,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                a_view=np.asarray([hp['A'][i] for i,_ in pairs])
                b_view=np.asarray([hp['B'][j] for _,j in pairs])
                ps=stacked.predict_proba(features([cp,a_view,b_view]))
                for q,(i,j) in zip(ps,pairs):
                    kk=int(np.argmax(q))
                    if q[kk]>=sc:selected.append((int(stacked.classes_[kk]),i,j))
            gs=sum(p==labels[i] for p,i,_ in selected)
            votes['stacked_development_coverage']=dict(accepted=len(selected),correct=gs,
                wrong=len(selected)-gs,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                parent=(weight[0]*cp+weight[1]*a_view+weight[2]*b_view)/288
                for q,(i,j) in zip(blend(parent,ps,stacked.classes_),pairs):
                    kk=int(np.argmax(q))
                    if q[kk]>=bc:selected.append((kk,i,j))
            bh=sum(p==labels[i] for p,i,_ in selected)
            votes['anchored_stack']=dict(accepted=len(selected),correct=bh,
                wrong=len(selected)-bh,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                kk,gg=gaps(rf.predict_proba(np.column_stack((x2,np.ones_like(x2)))))
                selected=[(int(rf.classes_[k0]),i,j) for k0,g0,(i,j) in zip(kk,gg,pairs) if g0>=rc]
            rh=sum(p==labels[i] for p,i,_ in selected)
            votes['bootstrap_forest_gap']=dict(accepted=len(selected),correct=rh,
                wrong=len(selected)-rh,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                kk,gg=gaps(ff.predict_proba(np.column_stack((x2,np.ones_like(x2)))))
                selected=[(int(ff.classes_[k0]),i,j) for k0,g0,(i,j) in zip(kk,gg,pairs) if g0>=f_cutoff]
            fh=sum(p==labels[i] for p,i,_ in selected)
            votes['full_row_forest_gap']=dict(accepted=len(selected),correct=fh,
                wrong=len(selected)-fh,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                kk,gg=gaps(hg.predict_proba(x2))
                selected=[(int(hg.classes_[k0]),i,j) for k0,g0,(i,j) in zip(kk,gg,pairs) if g0>=h_cutoff]
            hh=sum(p==labels[i] for p,i,_ in selected)
            votes['histogram_comparator_gap']=dict(accepted=len(selected),correct=hh,
                wrong=len(selected)-hh,mispairs=sum(i!=j for _,i,j in selected))
            selected=[]
            if values:
                kk,gg=gaps(kn.predict_proba(x2))
                selected=[(int(kn.classes_[k0]),i,j) for k0,g0,(i,j) in zip(kk,gg,pairs) if g0>=k_cutoff]
            kh=sum(p==labels[i] for p,i,_ in selected)
            votes['distance_neighbors_gap']=dict(accepted=len(selected),correct=kh,
                wrong=len(selected)-kh,mispairs=sum(i!=j for _,i,j in selected))
            report[k]=dict(pairs=len(pairs),mispaired=sum(i!=j for i,j in pairs),correct=good,wrong=len(pairs)-good,votes=votes)
        out[name]=dict(left_rows=len(left),right_rows=len(right),joins=report)
    assert out['complete']['joins']['identity']['correct']==3438
    assert [out[k]['joins']['overlap']['mispaired'] for k in ('mild_dropout','dense_dropout')]==[3,7]
    return dict(source_sha256=PIN,held_rows=len(held),train_rows=len(train),overlap_coordinates=overlap,numpy=np.__version__,sklearn=sklearn.__version__,measurement_calibration=dict(global_threshold=global_q,threshold_by_prediction=class_q,percent_target=98,minimum=40,development_rows=len(dev)),fusion_calibration=dict(cutoff_of_144=cutoff,unanimous_development_reference=nref,matching_with_ties=sum(q>=cutoff for _,q in de)),weighted_calibration=dict(weights=weight,cutoff_of_288=wc,loss_by_weight={str(k):v for k,v in loss.items()}),weighted_margin_cutoff_of_288=mc,normalized_margin_cutoff=str(nc),minimum_view_cutoff_of_48=fc,weakest_rival_gap_cutoff=rival_cutoff,stack_calibration=dict(meta_fit=len(sa),cutoff_fit=len(sb),target_accepted=sr,cutoff=sc),anchored_stack_cutoff=bc,bootstrap_forest_gap_cutoff=rc,full_row_forest_gap_cutoff=f_cutoff,histogram_gap_cutoff=h_cutoff,distance_neighbors_gap_cutoff=k_cutoff,measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
