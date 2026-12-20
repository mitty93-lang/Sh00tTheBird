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
from lda import fit as fit_lda
from full_mix import fit as fit_poly
from density_pool import pool
from proper_pool import calibrate as fit_mix, blend
from log_pool import log_pool
from rank_pool import fuse as rank_fuse
from cross_confirm import confirm
from harmonic import harmonic
from geometric import geometric
from set_intersect import fit as fit_sets, select as select_sets
from per_label_sets import fit as fit_labels
from ordinal_nb import fit_ordinal,bins
from paired_nb import fit_pair,pair
from learned_pairs import fit_pairs,code
from optimal_pairs import fit_opt
from smooth_pairs import fit_smooth
from pair_backoff import fit as fit_backoff,predict as predict_backoff
from pooled_backoff import fit as fit_pooled
from conditional_pairs import fit as fit_conditional
from pair_discriminative import fit as fit_discriminative,matrix as pair_matrix
from hierarchical_pairs import fit as fit_multi,multiscale
from main_effects import fit as fit_main,design as main_design
from kernel_effects import fit as fit_kernel,design as kernel_design
from cumulative_effects import fit as fit_cumulative,design as cumulative_design
from spline_effects import fit as fit_spline,design as spline_design
from quantile_splines import fit as fit_quantiles,design as quantile_design
from spline_confirm import rank as confirm_splines
from spline_recovery import cutoff as recover_cutoff
from tree_spline_recovery import assess as tree_spline
from timing_burst import burst
from descriptor_stress import drift
from view_drift import source_rows
from one_view import rows_by_view
from dose_drift import signed_dose
from pair_transitions import compare as pair_outcomes
from signed_guard import neighbors as signed_neighbors, corroborated
from specialist_aug import evaluate as specialist_trial
from drift_guard import shift as guard_shift,preserve
from view_recovery import eligible as source_eligible
from view_margins import score as view_margin_score
from view_tiebreak import rank as view_tiebreak
from recovery_cohort import cohort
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
    nref=sum(support(p,a,b)==3 for p,a,b in zip(dp,da,db))
    d_vectors=[[v[i].tolist() for v in dv] for i in range(len(dev))]
    weight,loss=choose(d_vectors,[rows[i][0] for i in dev])
    mc=threshold([margin(v,weight)[1] for v in d_vectors],nref)
    lda=fit_lda(x,[rows[i][0] for i in train])
    _,ld=gaps(lda.predict_proba(d))
    lc=threshold(ld.tolist(),nref)
    poly=fit_poly(x,[rows[i][0] for i in train])
    _,pd=gaps(poly.predict_proba(d))
    pc=threshold(pd.tolist(),nref)
    assert list(poly.classes_)==list(range(26))
    _,sd=gaps(pool(sum(w*v for w,v in zip(weight,dv))/288,poly.predict_proba(d)))
    dc=threshold(sd.tolist(),nref)
    dev_tree=sum(w*v for w,v in zip(weight,dv))/288
    dev_density=poly.predict_proba(d)
    alpha=fit_mix(dev_tree,dev_density,np.array([rows[i][0] for i in dev]))
    _,bv=gaps(blend(dev_tree,dev_density,alpha))
    bc=threshold(bv.tolist(),nref)
    _,lvote=gaps(log_pool(dev_tree,dev_density))
    lpc=threshold(lvote.tolist(),nref)
    _,qrank=gaps(rank_fuse(dev_tree,dev_density))
    rank_cut=threshold(qrank.tolist(),nref)
    _,cg,agree=confirm(dev_tree,dev_density)
    agree_count=int(np.sum(agree))
    consensus_cut=threshold(cg[agree].tolist(),min(agree_count,nref))
    _,hg,hv=harmonic(dev_tree,dev_density)
    harmonic_cut=threshold(hg[hv].tolist(),min(agree_count,nref))
    _,jg,jv=geometric(dev_tree,dev_density)
    geom_cut=threshold(jg[jv].tolist(),min(agree_count,nref))
    set_limits=fit_sets(dev_tree,dev_density,[rows[i][0] for i in dev])
    label_limits=fit_labels(dev_tree,dev_density,[rows[i][0] for i in dev],set_limits)
    nb=fit_ordinal(x,[rows[i][0] for i in train])
    _,nd=gaps(nb.predict_proba(bins(d)))
    nc=threshold(nd.tolist(),nref)
    bnb=fit_pair(x,[rows[i][0] for i in train])
    _,bd=gaps(bnb.predict_proba(pair(d)))
    bc_pair=threshold(bd.tolist(),nref)
    learned_order,lpnb=fit_pairs(x,[rows[i][0] for i in train])
    _,lg0=gaps(lpnb.predict_proba(code(d,learned_order)))
    lp_cut=threshold(lg0.tolist(),nref)
    opt_order,opnb=fit_opt(x,[rows[i][0] for i in train])
    _,pd0=gaps(opnb.predict_proba(code(d,opt_order)))
    opt_cut=threshold(pd0.tolist(),nref)
    snb=fit_smooth(x,[rows[i][0] for i in train],opt_order)
    _,sd1=gaps(snb.predict_proba(code(d,opt_order)))
    smooth_cut=threshold(sd1.tolist(),nref)
    back=fit_backoff(x,[rows[i][0] for i in train],opt_order)
    _,dd0=gaps(predict_backoff(back,d,opt_order))
    back_cut=threshold(dd0.tolist(),nref)
    pooled_b=fit_pooled(x,[rows[i][0] for i in train],opt_order)
    _,po0=gaps(predict_backoff(pooled_b,d,opt_order))
    pooled_cut=threshold(po0.tolist(),nref)
    conditional=fit_conditional(x,[rows[i][0] for i in train],opt_order)
    _,con0=gaps(predict_backoff(conditional,d,opt_order))
    con_cut=threshold(con0.tolist(),nref)
    discriminative=fit_discriminative(x,[rows[i][0] for i in train],opt_order)
    _,dg0=gaps(discriminative.predict_proba(pair_matrix(d,opt_order)))
    disc_cut=threshold(dg0.tolist(),nref)
    mult=fit_multi(x,[rows[i][0] for i in train],opt_order)
    _,mg0=gaps(mult.predict_proba(multiscale(d,opt_order)))
    multi_cut=threshold(mg0.tolist(),nref)
    main_effects=fit_main(x,[rows[i][0] for i in train],opt_order)
    _,ae0=gaps(main_effects.predict_proba(main_design(d,opt_order)))
    main_cut=threshold(ae0.tolist(),nref)
    kernel_effects=fit_kernel(x,[rows[i][0] for i in train],opt_order)
    _,ke0=gaps(kernel_effects.predict_proba(kernel_design(d,opt_order)))
    kernel_cut=threshold(ke0.tolist(),nref)
    cum=fit_cumulative(x,[rows[i][0] for i in train],opt_order)
    _,cd0=gaps(cum.predict_proba(cumulative_design(d,opt_order)))
    cum_cut=threshold(cd0.tolist(),nref)
    spline=fit_spline(x,[rows[i][0] for i in train],opt_order)
    _,sh0=gaps(spline.predict_proba(spline_design(d,opt_order)))
    spline_cut=threshold(sh0.tolist(),nref)
    bases,quant=fit_quantiles(x,[rows[i][0] for i in train],opt_order)
    _,qt0=gaps(quant.predict_proba(quantile_design(d,opt_order,bases)))
    quantile_cut=threshold(qt0.tolist(),nref)
    scl,scd,sca=confirm_splines(spline.predict_proba(spline_design(d,opt_order)),quant.predict_proba(quantile_design(d,opt_order,bases)))
    spline_confirm_cut=threshold(scd[sca].tolist(),min(int(np.sum(sca)),nref))
    rcut=recover_cutoff(scd,scl==np.asarray([rows[i][0] for i in dev]),sca & ~(hv & (hg>=harmonic_cut)))
    tl,tg,to=tree_spline(spline.predict_proba(spline_design(d,opt_order)),quant.predict_proba(quantile_design(d,opt_order,bases)),dev_tree)
    tcan=to & ~(hv & (hg>=harmonic_cut))
    tcut=recover_cutoff(tg,tl==np.asarray([rows[i][0] for i in dev]),tcan)
    dud=guard_shift(d)
    dl,_,do=tree_spline(spline.predict_proba(spline_design(dud,opt_order)),quant.predict_proba(quantile_design(dud,opt_order,bases)),dev_tree)
    dcan=preserve(tl,dl,tcan,do)
    drift_cut=recover_cutoff(tg,tl==np.asarray([rows[i][0] for i in dev]),dcan)
    source_dev_ok=source_eligible(tl,tcan,da,db)
    view_cut=recover_cutoff(tg,tl==np.asarray([rows[i][0] for i in dev]),source_dev_ok)
    vm0,vok0=view_margin_score(tl,tg,tcan,dv[1],dv[2])
    vm_cut=recover_cutoff(vm0,tl==np.asarray([rows[i][0] for i in dev]),vok0)
    tb0,tv0=view_tiebreak(tl,tg,tcan,dv[1],dv[2])
    tb_cut=recover_cutoff(tb0,tl==np.asarray([rows[i][0] for i in dev]),tv0)
    def neighbor_agreement(arr, ids, pred, eligible):
        aa,bb=signed_neighbors(arr,ids)
        ap,_,av=confirm_splines(spline.predict_proba(spline_design(aa,opt_order)),quant.predict_proba(quantile_design(aa,opt_order,bases)))
        bp,_,bv=confirm_splines(spline.predict_proba(spline_design(bb,opt_order)),quant.predict_proba(quantile_design(bb,opt_order,bases)))
        return corroborated(pred,eligible,ap,av,bp,bv)
    sv0=neighbor_agreement(d,dev,tl,tv0)
    signed_cut=recover_cutoff(tb0,tl==np.asarray([rows[i][0] for i in dev]),sv0)
    cohort_rows={"timing_bursts":[],"descriptor_drifts":[],"primary_guarded":[]}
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
        for mode in ('stagger','pulse','bipolar'):
            ll=[(held[i]//64,(i,keys[i],held[i])) for i in left]
            rr=[(held[i]//64,(i,keys[i],held[i]+(17,-24)[(held[i]%64)//32]+burst(held[i],mode))) for i in right]
            candidates['burst_'+mode]=guarded(mixed_blocks(ll,rr),jitter_blocks(ll,rr),
                [(i,(g,k)) for g,(i,k,t) in ll],[(i,(g,k)) for g,(i,k,t) in rr])
        for mode in ("sparse_down","alternating","paired_offset"):
            candidates["descriptor_"+mode]=candidates["guarded_jitter_2"]
            candidates["two_view_"+mode]=candidates["guarded_jitter_2"]
            for side in ("A","B"):
                candidates[f"one_view_{side}_{mode}"]=candidates["guarded_jitter_2"]
        for dose in (-2,0,1,2):
            candidates[f"view_A_dose_{dose}"]=candidates["guarded_jitter_2"]
        report={}
        tracked={}
        for k,pairs in candidates.items():
            values=[union(a[i],b[j],'strict',held[i],held[j]) for i,j in pairs]
            if k.startswith("descriptor_"):
                values=[drift(r,held[i],k.removeprefix("descriptor_")) for r,(i,j) in zip(values,pairs)]
            if k.startswith(("two_view_","one_view_","view_A_dose_")) and values:
                mode=k.removeprefix("two_view_")
                if k.startswith("view_A_dose_"):
                    dose=int(k.removeprefix("view_A_dose_"))
                    aa=[signed_dose(attributes[i],held[i],dose) for i,j in pairs]
                    bb=[attributes[j] for i,j in pairs]
                elif k.startswith("one_view_"):
                    side,mode=k.removeprefix("one_view_").split("_",1)
                    aa,bb=rows_by_view(pairs,attributes,held,mode,side)
                else:
                    aa,bb=source_rows(pairs,attributes,held,mode)
                values=[union(view(xa,'A'),view(xb,'B'),'strict',held[i],held[j]) for xa,xb,(i,j) in zip(aa,bb,pairs)]
                ca=counts(specialists['A'],project(np.asarray(aa,dtype=np.float32)/15,(),LAYOUTS['A']))
                cb=counts(specialists['B'],project(np.asarray(bb,dtype=np.float32)/15,(),LAYOUTS['B']))
                la=specialists['A'].classes_[np.argmax(ca,axis=1)]
                lb=specialists['B'].classes_[np.argmax(cb,axis=1)]
            else:
                ca=np.asarray([hp['A'][i] for i,j in pairs])
                cb=np.asarray([hp['B'][j] for i,j in pairs])
                la=[specialists_labels['A'][i] for i,j in pairs]
                lb=[specialists_labels['B'][j] for i,j in pairs]
            x2=np.asarray(values,dtype=np.float32)/15
            baseline=[];compare=[]
            if values:
                cp=counts(clean,np.column_stack((x2,np.ones_like(x2))))
                for v,sa,sb,(i,j) in zip(cp,ca,cb,pairs):
                    p,q=margin([v.tolist(),sa.tolist(),sb.tolist()],weight)
                    if q>=mc:baseline.append((p,i,j))
                kk,gg=gaps(lda.predict_proba(x2))
                compare=[(int(lda.classes_[z]),i,j) for z,g,(i,j) in zip(kk,gg,pairs) if g>=lc]
            def stats(tx):
                correct=sum(p==labels[i] for p,i,j in tx)
                return dict(accepted=len(tx),correct=correct,wrong=len(tx)-correct,mispairs=sum(i!=j for p,i,j in tx))
            mixed=[];hybrid=[];proper=[];product=[];ranks=[];consensus=[];balanced=[];geom=[];singleton=[];perlabel=[];ordinal=[];pair_model=[];learnt=[];optimal=[];smooth=[];backoff=[];pooled_back=[];conditioned=[];discr=[];multi=[];main=[];kernel=[];cumulative=[];splined=[];quantiles=[];spline_pair=[];recovered=[];tree_reopened=[];drift_reopened=[];view_reopened=[];margin_reopened=[];tiebreak=[]
            signed_reopens=[]
            if values:
                pdf=poly.predict_proba(x2)
                pk,pg=gaps(pdf)
                votes=(weight[0]*cp+weight[1]*ca+weight[2]*cb)/288
                hk,hg=gaps(pool(votes,pdf))
                hybrid=[(int(z),i,j) for z,g,(i,j) in zip(hk,hg,pairs) if g>=dc]
                bk,bg=gaps(blend(votes,pdf,alpha))
                proper=[(int(z),i,j) for z,g,(i,j) in zip(bk,bg,pairs) if g>=bc]
                gr,gm=gaps(log_pool(votes,pdf))
                product=[(int(z),i,j) for z,g,(i,j) in zip(gr,gm,pairs) if g>=lpc]
                rk,rm=gaps(rank_fuse(votes,pdf))
                ranks=[(int(z),i,j) for z,g,(i,j) in zip(rk,rm,pairs) if g>=rank_cut]
                zk,zg,ok=confirm(votes,pdf)
                consensus=[(int(z),i,j) for z,g,valid,(i,j) in zip(zk,zg,ok,pairs) if valid and g>=consensus_cut]
                hq,hr,ho=harmonic(votes,pdf)
                balanced=[(int(z),i,j) for z,g,valid,(i,j) in zip(hq,hr,ho,pairs) if valid and g>=harmonic_cut]
                jq,jr,jo=geometric(votes,pdf)
                geom=[(int(z),i,j) for z,g,valid,(i,j) in zip(jq,jr,jo,pairs) if valid and g>=geom_cut]
                sj,sv=select_sets(votes,pdf,set_limits)
                singleton=[(int(z),i,j) for z,valid,(i,j) in zip(sj,sv,pairs) if valid]
                pk2,pok=select_sets(votes,pdf,label_limits)
                perlabel=[(int(z),i,j) for z,valid,(i,j) in zip(pk2,pok,pairs) if valid]
                npk,npg=gaps(nb.predict_proba(bins(x2)))
                ordinal=[(int(nb.classes_[z]),i,j) for z,g,(i,j) in zip(npk,npg,pairs) if g>=nc]
                bk2,bg2=gaps(bnb.predict_proba(pair(x2)))
                pair_model=[(int(bnb.classes_[z]),i,j) for z,g,(i,j) in zip(bk2,bg2,pairs) if g>=bc_pair]
                lk1,lg1=gaps(lpnb.predict_proba(code(x2,learned_order)))
                learnt=[(int(lpnb.classes_[z]),i,j) for z,g,(i,j) in zip(lk1,lg1,pairs) if g>=lp_cut]
                ok2,og2=gaps(opnb.predict_proba(code(x2,opt_order)))
                optimal=[(int(opnb.classes_[z]),i,j) for z,g,(i,j) in zip(ok2,og2,pairs) if g>=opt_cut]
                sk2,sg2=gaps(snb.predict_proba(code(x2,opt_order)))
                smooth=[(int(snb.classes_[z]),i,j) for z,g,(i,j) in zip(sk2,sg2,pairs) if g>=smooth_cut]
                uk,ug=gaps(predict_backoff(back,x2,opt_order))
                backoff=[(int(back[0][z]),i,j) for z,g,(i,j) in zip(uk,ug,pairs) if g>=back_cut]
                pk3,pg3=gaps(predict_backoff(pooled_b,x2,opt_order))
                pooled_back=[(int(pooled_b[0][z]),i,j) for z,g,(i,j) in zip(pk3,pg3,pairs) if g>=pooled_cut]
                ck3,cg3=gaps(predict_backoff(conditional,x2,opt_order))
                conditioned=[(int(conditional[0][z]),i,j) for z,g,(i,j) in zip(ck3,cg3,pairs) if g>=con_cut]
                dk3,dg3=gaps(discriminative.predict_proba(pair_matrix(x2,opt_order)))
                discr=[(int(discriminative.classes_[z]),i,j) for z,g,(i,j) in zip(dk3,dg3,pairs) if g>=disc_cut]
                mk3,mg3=gaps(mult.predict_proba(multiscale(x2,opt_order)))
                multi=[(int(mult.classes_[z]),i,j) for z,g,(i,j) in zip(mk3,mg3,pairs) if g>=multi_cut]
                ek3,eg3=gaps(main_effects.predict_proba(main_design(x2,opt_order)))
                main=[(int(main_effects.classes_[z]),i,j) for z,g,(i,j) in zip(ek3,eg3,pairs) if g>=main_cut]
                kk4,kg4=gaps(kernel_effects.predict_proba(kernel_design(x2,opt_order)))
                kernel=[(int(kernel_effects.classes_[z]),i,j) for z,g,(i,j) in zip(kk4,kg4,pairs) if g>=kernel_cut]
                uk4,ug4=gaps(cum.predict_proba(cumulative_design(x2,opt_order)))
                cumulative=[(int(cum.classes_[z]),i,j) for z,g,(i,j) in zip(uk4,ug4,pairs) if g>=cum_cut]
                spl_probs=spline.predict_proba(spline_design(x2,opt_order))
                sk4,sg4=gaps(spl_probs)
                splined=[(int(spline.classes_[z]),i,j) for z,g,(i,j) in zip(sk4,sg4,pairs) if g>=spline_cut]
                q_probs=quant.predict_proba(quantile_design(x2,opt_order,bases))
                qk4,qg4=gaps(q_probs)
                quantiles=[(int(quant.classes_[z]),i,j) for z,g,(i,j) in zip(qk4,qg4,pairs) if g>=quantile_cut]
                zk,zg,zo=confirm_splines(spl_probs,q_probs)
                spline_pair=[(int(z),i,j) for z,g,ok,(i,j) in zip(zk,zg,zo,pairs) if ok and g>=spline_confirm_cut]
                if rcut is not None:
                    recovered=[(int(z),i,j) for z,g,ok,keep,(i,j) in zip(zk,zg,zo,ho & (hr>=harmonic_cut),pairs) if ok and not keep and g>=rcut]
                tk,ts,tv=tree_spline(spl_probs,q_probs,votes)
                if tcut is not None:
                    tree_reopened=[(int(z),i,j) for z,g,ok,keep,(i,j) in zip(tk,ts,tv,ho & (hr>=harmonic_cut),pairs) if ok and not keep and g>=tcut]
                if drift_cut is not None:
                    xu=guard_shift(x2)
                    ul,_,uo=tree_spline(spline.predict_proba(spline_design(xu,opt_order)),quant.predict_proba(quantile_design(xu,opt_order,bases)),votes)
                    keep=preserve(tk,ul,tv,uo) & ~(ho & (hr>=harmonic_cut))
                    drift_reopened=[(int(z),i,j) for z,g,allowed,(i,j) in zip(tk,ts,keep,pairs) if allowed and g>=drift_cut]
                if view_cut is not None:
                    vk=source_eligible(tk,tv,la,lb) & ~(ho & (hr>=harmonic_cut))
                    view_reopened=[(int(z),i,j) for z,g,allowed,(i,j) in zip(tk,ts,vk,pairs) if allowed and g>=view_cut]
                ms,mok=view_margin_score(tk,ts,tv,ca,cb)
                if vm_cut is not None:
                    mv=mok & ~(ho & (hr>=harmonic_cut))
                    margin_reopened=[(int(z),i,j) for z,g,allow,(i,j) in zip(tk,ms,mv,pairs) if allow and g>=vm_cut]
                if tb_cut is not None:
                    bs,bv=view_tiebreak(tk,ts,tv,ca,cb)
                    bk=bv & ~(ho & (hr>=harmonic_cut))
                    tiebreak=[(int(z),i,j) for z,g,allowed,(i,j) in zip(tk,bs,bk,pairs) if allowed and g>=tb_cut]
                if signed_cut is not None and (k=="guarded_jitter_2" or "view_A_dose" in k or k=="one_view_A_sparse_down"):
                    sg=neighbor_agreement(x2,[held[i] for i,j in pairs],tk,bv & ~(ho & (hr>=harmonic_cut)))
                    signed_reopens=[(int(z),i,j) for z,g,allow,(i,j) in zip(tk,bs,sg,pairs) if allow and g>=signed_cut]
                mixed=[(int(poly.classes_[z]),i,j) for z,g,(i,j) in zip(pk,pg,pairs) if g>=pc]
            cr=("timing_bursts" if k.startswith("burst_") else "descriptor_drifts" if k.startswith("descriptor_") else "primary_guarded" if k==("guarded_jitter_0" if name=="complete" else "guarded_jitter_2") else None)
            if cr:
                cohort_rows[cr].extend((name+":"+k,i,j,p==labels[i]) for p,i,j in tiebreak)
            if k=="guarded_jitter_2" or k.startswith("view_A_dose_") or k=="one_view_A_sparse_down":
                tracked[k]=(pairs,balanced,balanced+tiebreak)
            report[k]=dict(weighted_margin=stats(baseline),shrinkage_discriminant=stats(compare),full_mixture=stats(mixed),density_tree_pool=stats(hybrid),dev_brier_pool=stats(proper),log_pool=stats(product),rank_pool=stats(ranks),cross_confirm=stats(consensus),harmonic_confirm=stats(balanced),geometric_confirm=stats(geom),singleton_intersection=stats(singleton),label_intersection=stats(perlabel),ordinal_nb=stats(ordinal),paired_nb=stats(pair_model),trained_pairs_nb=stats(learnt),optimal_pairs_nb=stats(optimal),smooth_pairs_nb=stats(smooth),backoff_pairs_nb=stats(backoff),pooled_backoff_nb=stats(pooled_back),conditional_pair_nb=stats(conditioned),discriminative_pairs=stats(discr),hierarchical_pairs=stats(multi),main_effects=stats(main),kernel_effects=stats(kernel),cumulative_effects=stats(cumulative),spline_effects=stats(splined),quantile_splines=stats(quantiles),spline_confirmation=stats(spline_pair),recovery_additions=stats(recovered),harmonic_plus_recovery=stats(balanced+recovered),tree_reopens=stats(tree_reopened),harmonic_tree_recovery=stats(balanced+tree_reopened),drift_guard_reopens=stats(drift_reopened),harmonic_drift_guard=stats(balanced+drift_reopened),source_view_reopens=stats(view_reopened),harmonic_source_view=stats(balanced+view_reopened),view_margin_reopens=stats(margin_reopened),harmonic_view_margin=stats(balanced+margin_reopened),tiebreak_reopens=stats(tiebreak),harmonic_tiebreak=stats(balanced+tiebreak))
            if k=="guarded_jitter_2" or "view_A_dose" in k or k=="one_view_A_sparse_down":
                report[k]["signed_neighbor_reopens"]=stats(signed_reopens)
        pinned,base_h,base_t=tracked.pop("guarded_jitter_2")
        flows={}
        for key,(ps,x,y) in tracked.items():
            if ps!=pinned:raise ValueError("paired comparison requires the same ordered roster")
            flows[key]={"harmonic":pair_outcomes(ps,base_h,x,labels),"tiebreak":pair_outcomes(ps,base_t,y,labels)}
        out[name]=dict(signed_dose_pair_transitions=flows,left_rows=len(left),right_rows=len(right),joins=report)
    control=out['complete']['joins']['guarded_jitter_0']['weighted_margin']
    assert control['correct']==3132 and control['wrong']==20
    augmentation=specialist_trial(rows,train,dev,held,tuple(i for i in range(16) if i not in LAYOUTS["A"]),tuple(i for i in range(16) if i not in LAYOUTS["B"]))
    return dict(view_a_signed_training=augmentation,signed_guard_dev_candidates=int(np.sum(sv0)),signed_guard_cutoff=signed_cut,source_sha256=PIN,train_rows=len(train),dev_rows=len(dev),held_rows=len(held),
                weighted_margin_cutoff=mc,weights=weight,discriminant_cutoff=lc,full_mixture_cutoff=pc,density_tree_cutoff=dc,dev_brier_cutoff=bc,dev_brier_density_weight=alpha,log_pool_cutoff=lpc,rank_pool_cutoff=rank_cut,cross_confirm_cutoff=consensus_cut,dev_agreement_count=agree_count,harmonic_confirm_cutoff=harmonic_cut,geometric_confirm_cutoff=geom_cut,singleton_limits=set_limits,label_limits=label_limits,ordinal_cutoff=nc,paired_cutoff=bc_pair,trained_pair_cutoff=lp_cut,trained_order=learned_order,optimal_cutoff=opt_cut,optimal_order=opt_order,smooth_cutoff=smooth_cut,backoff_cutoff=back_cut,pooled_backoff_cutoff=pooled_cut,conditional_cutoff=con_cut,discriminative_pair_cutoff=disc_cut,hierarchical_pair_cutoff=multi_cut,main_effect_cutoff=main_cut,kernel_effect_cutoff=kernel_cut,cumulative_effect_cutoff=cum_cut,spline_effect_cutoff=spline_cut,quantile_cutoff=quantile_cut,quantile_knots=[a.tolist() for a in bases],spline_confirm_cutoff=spline_confirm_cut,recovery_cutoff=rcut,tree_recovery_cutoff=tcut,tree_dev_candidates=int(np.sum(tcan)),drift_guard_cutoff=drift_cut,drift_dev_candidates=int(np.sum(dcan)),view_recovery_cutoff=view_cut,view_dev_candidates=int(np.sum(source_dev_ok)),view_margin_cutoff=vm_cut,view_margin_dev_candidates=int(np.sum(vok0)),tiebreak_cutoff=tb_cut,tiebreak_dev_candidates=int(np.sum(tv0)),recovery_cohorts={k:cohort(v) for k,v in cohort_rows.items()},measurements=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,indent=2))
