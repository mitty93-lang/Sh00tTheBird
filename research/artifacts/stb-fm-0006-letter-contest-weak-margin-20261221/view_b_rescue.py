"""Accept candidate additions only if unseen by the baseline and corroborated by B."""
import numpy as np
from class_routing import mix
from specialist_rescue import fit_rescue
from cell_gate import gate
from three_agree import confirm
from partition_guard import partition
from b_rank import b_rank
from margin_pool import pool
from harmonic_margin import harmonic_margin
from rescue_calibration import crossfit
from source_percentile import percentile
from glyph_gate import train as glyph_train,apply as glyph_apply
from reference_envelope import envelope
from confidence_gate import gate as confidence_gate
from dose_transfer import audit as dose_audit
from identity_gate import choose as identity_cut
from identity_validate import validate
from baseline_label_gate import constrain
from baseline_confidence import blend as baseline_blend
from uncertainty_mass import concentration
from entropy_rank import entropy_rank
from rival_pressure import rival_pressure
from runner_up_gate import score as runner_up_score
from contest_oof_coalesce import coalesce as coalesce_oof
from contest_train_side import calibrate as fit_train_side
from contest_neighbors import calibrate as fit_neighbors,rank as neighbor_rank
from contest_rank_fit import calibrate as fit_contest_rank,ordinal as contest_ordinal
from contest_joint_roles import batch as joint_role_batch
from contest_pair_adequacy import coverage_batch,coverage_features
from contest_conditional_pair import exclusive, contrast
from contest_counter_roles import swapped as swap_contest
from contested_directed_features import directed as directed_contest_features
from contested_pair_features import paired as pair_contest_features
from contested_class_features import labelled as class_contest_features
from contested_fit import features as contest_features,calibrate as fit_contested
from contested_margin import score as contest_score
from widened_rank import score as wide_score, support as wide_support
from runner_concordance import fit as fit_runner, rank as rank_runner
from admissibility_audit import audit as admission_audit

def confidence(P):
    z=np.sort(P,axis=1);return np.argmax(P,axis=1),z[:,-1]-z[:,-2]

def eligible(c,r,b,cut):
    _,og=confidence(c); p,pg=confidence(r);bp,bg=confidence(b)
    return p,np.minimum(pg,bg),(og<cut)&(p==bp)

def evaluate(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,base_cut,individual=False,three=False,folded=False,rank_b=False,geometric=False,harmonic=False,trained=False,normalize=False,glyph=False,spread=False,robust_ref=False,trace=False,wilson=False,transfer=False,identity_gate=False,validate_identity=False,preserve_baseline=False,baseline_ceiling=False,distribution_rank=False,entropy=False,rival=False,admission=False,runner_up=False,runner_concordance=False,widen=False,contest=False,contest_fit=False,contest_rank=False,neighbors=False,training_ids=None,oof_views=None,identity_weighted=False,class_conditioned=False,pair_conditioned=False,directed_conditioned=False,empirical_prior=False,uncertain_prior=False,hierarchical_prior=False,monotone=False,spline=False,coalesced=False,enveloped=False,dose_robust=False,pairwise=False,role_support=False,shape_roles=False,consistency=False,cross_regime=False,scaled_regime=False,bounded_regime=False,swap_training=False,conditional_pair=False,pair_adequacy=False,joint_roles=False,tied_softmax=False,shrink_roles=False,shrink_pairs=False,balance_identity_doses=False,balance_regime_doses=False,use_brier=False,use_spherical=False,contender_smoothing=False,preference_ridge=False,coverage_ridge=False,disagreement_interaction=False,coverage_interaction=False,max_disagreement=False,spread_interaction=False,coverage_spread=False,coverage_weak_margin=False):
    def evidence(ids,d,collect=False,heads=None,local_cut=None,collect_swap=False):
        u=matrix(rows,ids,cols,d);v=matrix(rows,ids,cols_b,0)
        ma,ms,mb=(a,s,b) if heads is None else heads
        A=ma.predict_proba(u);S=ms.predict_proba(u);B=mb.predict_proba(v)
        p,g,ok=eligible((A+B)/2,(mix(A,S,weights)+B)/2,B,base_cut if local_cut is None else local_cut)
        if three:
            ap,ag=confidence(A);sp,sg=confidence(S)
            if contest:
                disagree,contested=contest_score(A,S,B,p);g,ok=contested,ok & (p==sp) & disagree
                if contest_fit or contest_rank or neighbors or training_ids is not None:g=(directed_contest_features if directed_conditioned else pair_contest_features if pair_conditioned else class_contest_features if class_conditioned else contest_features)(A,S,B,p)
            elif runner_up:
                second,ratio=(wide_score if widen else runner_up_score)(A,p);g,ok=ratio,ok & (p==sp) & second
                if runner_concordance:g=np.column_stack([ratio,sg,confidence(B)[1]])
            else:g,ok=confirm(p,g,ok,ap,sp,ag,sg)
        if harmonic:
            _,bg=confidence(B);g=harmonic_margin(ag,sg,bg)
        if geometric:
            _,bg=confidence(B);g=pool(ag,sg,bg)
        if rank_b:
            _,bg=confidence(B);g,ok=b_rank(ok,bg)
        if trained or normalize:
            _,bg=confidence(B);g=np.column_stack([ag,sg,bg])
        if preserve_baseline:ok=constrain((A+B)/2,p,ok)
        if rival:g=np.column_stack([rival_pressure(A),rival_pressure(S),rival_pressure(B)])
        if entropy:g=np.column_stack([entropy_rank(A),entropy_rank(S),entropy_rank(B)])
        if distribution_rank:g=np.column_stack([concentration(A),concentration(S),concentration(B)])
        if baseline_ceiling:
            _,base_margin=confidence((A+B)/2);g=np.column_stack([g,base_margin])
        if collect:
            return p,g,ok,(confidence((A+B)/2)[1]>=base_cut, p==np.argmax(B,axis=1), p==np.argmax(A,axis=1), p==np.argmax(S,axis=1), p==np.argmax((A+B)/2,axis=1))
        if collect_swap or conditional_pair or joint_roles:
            r,rev=swap_contest(A,S,B,p)
            if collect_swap:return p,g,ok,(r,rev)
            g=np.column_stack((g,rev)) if joint_roles else (np.column_stack((contrast(g,rev),coverage_features(g,rev))) if pair_adequacy else contrast(g,rev))
        return p,g,ok
    if runner_concordance:
        _, clean_axes, clean_eligible=evidence(dev,0)
        runner_ref=fit_runner(clean_axes[clean_eligible])
    clean_ref=evidence(dev,0)[1] if normalize else None
    refs=[evidence(dev,k)[1] for k in (-1,0,1)] if robust_ref else None
    def rank(g):
        if baseline_ceiling:return baseline_blend(percentile(clean_ref[:,:-1],g[:,:-1]),g[:,-1],base_cut)
        return envelope(refs,g) if robust_ref else percentile(clean_ref,g,spread)
    scores=[];active=[];good=[];cells=[];fitted=[];glyph_doses=[];identity_cells=[]
    y=np.array([rows[i][0] for i in dev])
    for k in (-1,0,1):
        p,g,ok=evidence(dev,k)
        if runner_concordance:g=rank_runner(runner_ref,g)
        if normalize:g=rank(g)
        scores.extend(g);active.extend(ok);good.extend(a.classes_[p]==y)
        if identity_gate:identity_cells.append(list(zip(np.asarray(dev)[ok],g[ok],(a.classes_[p]==y)[ok])))
        if glyph:glyph_doses.append(list(zip(p,g,ok,a.classes_[p]==y)))
        if trained or contest_fit or contest_rank or neighbors or training_ids is not None:fitted.append((g[ok],(a.classes_[p]==y)[ok].astype(int),np.asarray(dev)[ok]))
        elif folded:cells.extend(partition(dev,g,ok,a.classes_[p]==y))
        else:cells.append([(float(x),int(z)) for x,z in zip(g[ok],(a.classes_[p]==y)[ok])])
    if training_ids is not None:
        training=[]
        coverage_batches=[]
        fold_anchors=[]
        for bundle in ((training_ids,None),) if oof_views is None else oof_views:
            ids,heads=bundle[:2]; local_cut=bundle[2] if len(bundle)==3 else None
            if local_cut is not None:fold_anchors.append(local_cut)
            if heads is not None and not all(np.array_equal(z.classes_,a.classes_) for z in heads):raise ValueError("mismatched OOF classes")
            truth=np.array([rows[i][0] for i in ids])
            for k in (-1,0,1):
                if joint_roles:
                    p,g,ok,(r,rev)=evidence(ids,k,heads=heads,local_cut=local_cut,collect_swap=True)
                    training.append(joint_role_batch(g,rev,ok,a.classes_[p],a.classes_[r],truth,np.asarray(ids)))
                elif conditional_pair:
                    p,g,ok,(r,rev)=evidence(ids,k,heads=heads,local_cut=local_cut,collect_swap=True)
                    training.append(exclusive(g,rev,ok,a.classes_[p],a.classes_[r],truth,np.asarray(ids)))
                    if pair_adequacy:coverage_batches.append(coverage_batch(g,rev,ok,a.classes_[p],a.classes_[r],truth,np.asarray(ids)))
                elif swap_training:
                    p,g,ok,(r,rev)=evidence(ids,k,heads=heads,local_cut=local_cut,collect_swap=True)
                    training.append((np.vstack([g[ok],rev[ok]]),np.r_[(a.classes_[p]==truth)[ok],(a.classes_[r]==truth)[ok]].astype(int),np.tile(np.asarray(ids)[ok],2)))
                else:
                    p,g,ok=evidence(ids,k,heads=heads,local_cut=local_cut)
                    training.append((g[ok],(a.classes_[p]==truth)[ok].astype(int),np.asarray(ids)[ok]))
        if coalesced:training,merge_meta=coalesce_oof(training,envelope=enveloped)
        limit,model,training_audit=fit_train_side(training,fitted,identity_weighted=identity_weighted,empirical_prior=empirical_prior,uncertain_prior=uncertain_prior,hierarchical_prior=hierarchical_prior,monotone=monotone,spline=spline,dose_robust=dose_robust,pairwise=pairwise,role_support=role_support,shape_roles=shape_roles,consistency=consistency,cross_regime=cross_regime,scaled_regime=scaled_regime,bounded_regime=bounded_regime,conditional_pair=conditional_pair,coverage_batches=coverage_batches if pair_adequacy else None,joint_roles=joint_roles,tied_softmax=tied_softmax,shrink_roles=shrink_roles,shrink_pairs=shrink_pairs,balance_identity_doses=balance_identity_doses,balance_regime_doses=balance_regime_doses,use_brier=use_brier,use_spherical=use_spherical,contender_smoothing=contender_smoothing,preference_ridge=preference_ridge,coverage_ridge=coverage_ridge,disagreement_interaction=disagreement_interaction,coverage_interaction=coverage_interaction,max_disagreement=max_disagreement,spread_interaction=spread_interaction,coverage_spread=coverage_spread,coverage_weak_margin=coverage_weak_margin)
        if coalesced:training_audit["cross_regime_merge"]=merge_meta
        if fold_anchors:training_audit["training_fold_nominal_anchors"]=fold_anchors
    elif neighbors:limit,neighbor_model,neighbor_audit=fit_neighbors(fitted)
    elif contest_rank:limit,rank_weights,rank_audit=fit_contest_rank(fitted)
    elif contest_fit:limit,model,contest_audit=fit_contested(fitted)
    elif trained:limit,model=crossfit(fitted)
    elif validate_identity:limit,private_validation=validate(identity_cells)
    elif identity_gate:limit=identity_cut(identity_cells)
    elif transfer:limit,checks=dose_audit(cells)
    else:limit=confidence_gate(cells) if wilson else (gate(cells,10 if folded else 20) if individual else fit_rescue(scores,active,good))
    glyph_limits=glyph_train(glyph_doses) if glyph else None
    hold={}; private={}; audits={}
    for name,ids in roster:
        y=np.array([rows[i][0] for i in ids]);d={}; identity={}
        for k in (-2,-1,0,1,2):
            if admission:p,g,ok,gates=evidence(ids,k,True)
            else:p,g,ok=evidence(ids,k)
            if runner_concordance:g=rank_runner(runner_ref,g)
            if normalize:g=rank(g)
            if neighbors and limit is not None:g=neighbor_rank(neighbor_model,g)
            if contest_rank and limit is not None:g=contest_ordinal(g,rank_weights)
            if (trained or contest_fit or training_ids is not None) and limit is not None:g=model.predict_proba(g)[:,1]
            yes=ok&(g>=limit) if limit is not None else ok&False
            if glyph:yes=glyph_apply(p,g,ok,glyph_limits)
            if trace:identity[str(k)]={i:int(a.classes_[j]) for i,j,t in zip(ids,p,yes) if t}
            if admission:
                breakdown=admission_audit([chr(65+int(i)) for i in a.classes_],p,*gates,g,limit,a.classes_[p]==y)
                assert all(sum(v.get("added_"+q,0) for v in breakdown.values())==int(sum(yes&mask)) for q,mask in [("correct",a.classes_[p]==y),("wrong",a.classes_[p]!=y)])
                audits.setdefault(name,{})[str(k)]=breakdown
            d[str(k)]=[int(sum(yes&(a.classes_[p]==y))),int(sum(yes&(a.classes_[p]!=y)))]
        hold[name]=d
        if trace:private[name]=identity
    report={'development_observations':len(scores),'development_eligible':int(sum(active)),
            'threshold':limit,'held_added_correct_wrong':hold}
    if training_ids is not None:report["train_side_calibration"]=training_audit
    if neighbors:report["identity_balanced_neighborhood_calibration"]=neighbor_audit
    if contest_rank:report["identity_disjoint_rank_calibration"]=rank_audit
    if contest_fit:report["identity_disjoint_calibration"]=contest_audit
    if widen or (contest and not contest_fit and not contest_rank and not neighbors and training_ids is None):report["maximum_development_minimum_support_at_90_percent"]=wide_support(cells)
    if admission:report["admission_by_predicted_letter_quartile"]=audits
    if individual:report["eligible_by_dev_dose"]=[len(x[1]) for x in fitted] if trained or contest_fit or contest_rank or neighbors or training_ids is not None else [len(x) for x in cells]
    if glyph:report["predicted_letter_bucket_cutoffs"]=glyph_limits
    if validate_identity:report["identity_validation"]=private_validation
    if identity_gate:report["unique_eligible_ids"]=len({int(i) for row in identity_cells for i,_,_ in row})
    if transfer:report["development_transfer"]=checks
    return (report,private) if trace else report
