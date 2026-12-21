"""Matched same-identity two-view validation of a frozen development route."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from class_routing import mix
from view_b_rescue import evaluate as view_rescue
from policy_pairs import compare
from contest_oof import prepare as oof_prepare
from contest_local_anchor import align as align_oof
from contest_oof_pool import combine as pool_oof

def fuse(a,b):
    if a.shape!=b.shape:raise ValueError('misaligned view batches')
    return (a+b)/2

def evaluate(models,rows,train,dev,held,cols,cols_b,weights,matrix):
    a,s=models['duplicated_clean'],models['signed_training']
    b=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1)
    b.fit(matrix(rows,train,cols_b,0),[rows[i][0] for i in train])
    if not np.array_equal(a.classes_,b.classes_) or not np.array_equal(a.classes_,s.classes_):raise ValueError('mismatched classes')
    def scores(p):
        q=np.sort(p,axis=1);return a.classes_[np.argmax(p,axis=1)],q[:,-1]-q[:,-2]
    d0=matrix(rows,dev,cols,0);d1=matrix(rows,dev,cols_b,0)
    bp=b.predict_proba(d1);clean=fuse(a.predict_proba(d0),bp)
    target=len(dev)*85//100; cutoff=float(sorted(scores(clean)[1],reverse=True)[target-1])
    roster=[('all',held),('mild',[i for i in held if i%5!=0 and i%7!=1]),
            ('dense',[i for i in held if i%2!=0 and i%3!=1])]
    table={}
    for name,ids in roster:
        y=np.array([rows[i][0] for i in ids]);pb=b.predict_proba(matrix(rows,ids,cols_b,0));scenario={}
        for dose in (-2,-1,0,1,2):
            h=matrix(rows,ids,cols,dose);hc=a.predict_proba(h);hs=s.predict_proba(h)
            found={}
            for k,p in [('control',fuse(hc,pb)),('routed',fuse(mix(hc,hs,weights),pb))]:
                label,margin=scores(p);acc=margin>=cutoff
                found[k]=[int(sum(acc&(label==y))),int(sum(acc&(label!=y)))]
            scenario[str(dose)]=found
        table[name]={'paired_rows':len(ids),'held_correct_wrong':scenario}
    rescue=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff)
    by_cell=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True)
    triple=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True)
    folded=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,True)
    independent_rank=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,True)
    geom=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,False,True)
    harm=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,False,False,True)
    trained=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,False,False,False,True)
    norm,left=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,False,False,False,False,True,trace=True)
    glyph=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,False,False,False,False,True,True)
    spread=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,False,False,False,False,True,False,True)
    env,right=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,False,False,False,False,False,True,False,False,True,True)
    audit={block:{dose:compare(left[block][dose],right[block][dose]) for dose in left[block]} for block in left}
    wil=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,wilson=True)
    transfer=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,transfer=True)
    identity_gate=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,identity_gate=True)
    validation=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,identity_gate=True,validate_identity=True)
    safe=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,preserve_baseline=True)
    cap=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,preserve_baseline=True,baseline_ceiling=True)
    dist=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,preserve_baseline=True,distribution_rank=True)
    entropy=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,preserve_baseline=True,entropy=True)
    rival=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,preserve_baseline=True,rival=True)
    admission=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,normalize=True,preserve_baseline=True,rival=True,admission=True)
    runner=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,runner_up=True)
    runner_joint=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,runner_up=True,runner_concordance=True)
    runner_wide=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,runner_up=True,widen=True)
    contest=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True)
    contest_fit=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,contest_fit=True)
    contest_rank=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,contest_rank=True)
    nearby=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,neighbors=True)
    train_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train)
    views=list(oof_prepare(rows,train,cols,cols_b,matrix))
    oof_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views)
    id_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,identity_weighted=True)
    class_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,class_conditioned=True)
    pair_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,pair_conditioned=True)
    three_views=list(oof_prepare(rows,train,cols,cols_b,matrix,kfold=3))
    triple_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=three_views,pair_conditioned=True)
    aligned_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=align_oof(rows,three_views,cols,cols_b,matrix),pair_conditioned=True)
    pooled_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True)
    swapped_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,swap_training=True)
    conditional_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,conditional_pair=True)
    joint_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True)
    tied_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True)
    brier_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,use_brier=True)
    spherical_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,use_spherical=True)
    smooth_contender_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,contender_smoothing=True)
    preference_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,preference_ridge=True)
    coverage_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,coverage_ridge=True)
    interaction_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,disagreement_interaction=True)
    coverage_pair_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,disagreement_interaction=True,coverage_interaction=True)
    max_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,disagreement_interaction=True,coverage_interaction=True,max_disagreement=True)
    spread_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,disagreement_interaction=True,coverage_interaction=True,spread_interaction=True)
    coverage_spread_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,disagreement_interaction=True,coverage_interaction=True,coverage_spread=True)
    weak_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,disagreement_interaction=True,coverage_interaction=True,coverage_spread=True,coverage_weak_margin=True)
    dose_weighted_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,balance_identity_doses=True)
    regime_weighted_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,balance_identity_doses=True,balance_regime_doses=True)
    shrink_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,shrink_roles=True)
    pair_shrink_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,joint_roles=True,tied_softmax=True,shrink_pairs=True)
    adequacy_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,conditional_pair=True,pair_adequacy=True)
    dose_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,dose_robust=True)
    pairwise_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,pairwise=True)
    support_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,role_support=True)
    shape_roles_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,shape_roles=True)
    consistent_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,consistency=True)
    crossed_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,consistency=True,cross_regime=True)
    scaled_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,consistency=True,cross_regime=True,scaled_regime=True)
    bounded_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,consistency=True,cross_regime=True,scaled_regime=True,bounded_regime=True)
    coalesced_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,coalesced=True)
    envelope_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=pool_oof(train,views,three_views),pair_conditioned=True,identity_weighted=True,coalesced=True,enveloped=True)
    prior_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,pair_conditioned=True,empirical_prior=True)
    uncertain_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,pair_conditioned=True,uncertain_prior=True)
    hierarchy_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,pair_conditioned=True,hierarchical_prior=True)
    mono_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,monotone=True)
    spline_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,spline=True)
    directed_side=view_rescue(a,s,b,rows,dev,roster,cols,cols_b,weights,matrix,cutoff,True,True,preserve_baseline=True,contest=True,training_ids=train,oof_views=views,directed_conditioned=True)
    return {'contested_tied_coverage_weak_margin_rescue':weak_side,'contested_tied_coverage_spread_rescue':coverage_spread_side,'contested_tied_separate_disagreement_spread_rescue':spread_side,'contested_tied_max_disagreement_rescue':max_side,'contested_tied_coverage_interaction_rescue':coverage_pair_side,'contested_tied_disagreement_interaction_rescue':interaction_side,'contested_tied_coverage_ridge_rescue':coverage_side,'contested_tied_preference_ridge_rescue':preference_side,'contested_tied_smoothed_contender_rescue':smooth_contender_side,'contested_tied_spherical_rescue':spherical_side,'contested_tied_brier_rescue':brier_side,'contested_tied_regime_doses_rescue':regime_weighted_side,'contested_tied_identity_doses_rescue':dose_weighted_side,'contested_tied_pair_shrinkage_rescue':pair_shrink_side,'contested_tied_role_shrinkage_rescue':shrink_side,'contested_tied_softmax_rescue':tied_side,'contested_joint_roles_rescue':joint_side,'contested_pair_adequacy_rescue':adequacy_side,'contested_conditional_pair_rescue':conditional_side,'contested_swapped_training_rescue':swapped_side,'contested_bounded_regime_consistency_rescue':bounded_side,'contested_scaled_regime_consistency_rescue':scaled_side,'contested_cross_regime_consistency_rescue':crossed_side,'contested_matched_dose_consistency_rescue':consistent_side,'contested_shape_roles_rescue':shape_roles_side,'contested_role_support_rescue':support_side,'contested_pairwise_training_rescue':pairwise_side,'contested_dose_robust_rescue':dose_side,'contested_enveloped_regimes_rescue':envelope_side,'contested_coalesced_regimes_rescue':coalesced_side,'contested_pooled_regimes_rescue':pooled_side,'contested_3fold_anchor_rescue':aligned_side,'contested_3fold_symmetric_rescue':triple_side,'contested_oof_spline_rescue':spline_side,'contested_oof_monotone_rescue':mono_side,'contested_oof_hierarchical_pair_prior_rescue':hierarchy_side,'contested_oof_uncertain_pair_prior_rescue':uncertain_side,'contested_oof_empirical_pair_prior_rescue':prior_side,'contested_oof_directed_conditioned_rescue':directed_side,'contested_oof_pair_conditioned_rescue':pair_side,'contested_oof_class_conditioned_rescue':class_side,'contested_oof_identity_weight_rescue':id_side,'contested_oof_rescue':oof_side,'contested_train_side_rescue':train_side,'contested_neighborhood_rescue':nearby,'contested_rank_rescue':contest_rank,'contested_fit_rescue':contest_fit,'contested_margin_rescue':contest,'widened_rank_rescue':runner_wide,'runner_up_concordance_rescue':runner_joint,'strict_runner_up_rescue':runner,'admissibility_audit':admission,'rival_pressure_rescue':rival,'entropy_concentration_rescue':entropy,'distribution_concentration_rescue':dist,'baseline_ceiling_rescue':cap,'baseline_preserved_rescue':safe,'identity_validation_rescue':validation,'identity_gate_rescue':identity_gate,'transfer_rescue':transfer,'wilson_rescue':wil,'reference_identity_audit':audit,'reference_envelope_rescue':env,'spread_penalty_rescue':spread,'glyph_bucket_rescue':glyph,'source_percentile_rank':norm,'crossfit_source_rank':trained,'harmonic_source_rank':harm,'geometric_source_rank':geom,'view_b_only_rank':independent_rank,'partition_rescue':folded,'three_agree_rescue':triple,'cellwise_rescue':by_cell,'view_b_rescue':rescue,'common_cutoff':cutoff,'dev_target':target,'view_b_features':list(cols_b),'synthetic_aligned':table}
