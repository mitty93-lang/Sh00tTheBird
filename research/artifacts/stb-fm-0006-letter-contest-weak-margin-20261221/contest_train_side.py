"""Fit a disputed class scorer on training rows only; no dev refit."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from cell_gate import gate
from widened_rank import support
from contest_identity_weight import weights
from contested_pair_prior import PairPrior
from contested_pair_uncertainty import UncertainPairPrior
from contested_pair_hierarchy import HierarchicalPairPrior
from contested_monotone import model as monotone_model
from contested_spline import Spline
from contest_dose_robust import DoseRobust
from contest_pairwise_fit import PairRank
from contest_role_support import RoleSupport
from contest_shape_roles import ShapeRoles
from contest_identity_doses import dose_weights,regime_dose_weights
from contest_tied_softmax import TiedSoftmax
from contest_joint_roles import JointRoles
from contest_pair_adequacy import Candidate
from contest_consistency import Consistency

def calibrate(training,development,identity_weighted=False,empirical_prior=False,uncertain_prior=False,hierarchical_prior=False,monotone=False,spline=False,dose_robust=False,pairwise=False,role_support=False,shape_roles=False,consistency=False,cross_regime=False,scaled_regime=False,bounded_regime=False,conditional_pair=False,coverage_batches=None,joint_roles=False,tied_softmax=False,shrink_roles=False,shrink_pairs=False,balance_identity_doses=False,balance_regime_doses=False,use_brier=False,use_spherical=False,contender_smoothing=False,preference_ridge=False,coverage_ridge=False,disagreement_interaction=False,coverage_interaction=False,max_disagreement=False,spread_interaction=False,coverage_spread=False,coverage_weak_margin=False):
    x,y,i=[np.concatenate([c[j] for c in training]) for j in range(3)]
    settings=[set(c[2]) for c in development]
    if any(set(i).intersection(ids) for ids in settings):
        raise ValueError('training and calibration identities overlap')
    meta=dict(fit_identities=len(set(i)),fit_rows=len(y),fit_correct=int((y==1).sum()) if joint_roles else int(y.sum()),
              dev_identities=len(set().union(*settings)),dev_rows_by_dose=[len(c[1]) for c in development],
              support_ceiling=0)
    if len(set(y))<2:return None,None,meta
    model=Consistency() if consistency else ShapeRoles() if shape_roles else RoleSupport() if role_support else PairRank() if pairwise else DoseRobust() if dose_robust else Spline() if spline else monotone_model() if monotone else HierarchicalPairPrior() if hierarchical_prior else UncertainPairPrior() if uncertain_prior else PairPrior() if empirical_prior else LogisticRegression(C=1,solver='lbfgs',fit_intercept=not conditional_pair)
    if joint_roles:
        if balance_identity_doses:
            if not tied_softmax:raise ValueError("dose balancing requires tied softmax")
            dose=np.concatenate([np.full(len(c[1]),j%3-1) for j,c in enumerate(training)])
            if balance_regime_doses:
                if len(training)!=15:raise ValueError("twofold and threefold OOF batches required")
                regime=np.concatenate([np.full(len(c[1]),int(j>=6)) for j,c in enumerate(training)])
                w=regime_dose_weights(i,dose,regime)
                meta["training_weight_by_regime"]=[float(w[regime==k].sum()) for k in (0,1)]
                meta["training_identity_regime_dose_groups"]=len(set(zip(i,regime,dose)))
            else:w=dose_weights(i,dose)
            model=TiedSoftmax().fit(x,y,i,sample_weight=w)
            meta["training_weight_by_dose"]=[float(w[dose==k].sum()) for k in (-1,0,1)]
            meta["training_identity_dose_groups"]=len(set(zip(i,dose)))
        else:
            model=(TiedSoftmax(shrink_roles=shrink_roles,shrink_pairs=shrink_pairs,use_brier=use_brier,use_spherical=use_spherical,contender_smoothing=contender_smoothing,preference_ridge=preference_ridge,coverage_ridge=coverage_ridge,disagreement_interaction=disagreement_interaction,coverage_interaction=coverage_interaction,max_disagreement=max_disagreement,spread_interaction=spread_interaction,coverage_spread=coverage_spread,coverage_weak_margin=coverage_weak_margin) if tied_softmax else JointRoles()).fit(x,y,i)
        meta.update(training_outcomes_neither_nominee_rival=np.bincount(y,minlength=3).tolist(),total_fit_weight=float(weights(i).sum()))
    elif consistency:
        g=np.concatenate([np.full(len(c[1]),j%3) for j,c in enumerate(training)])
        w=weights(i)
        if cross_regime:
            if len(training)!=15:raise ValueError("expected exact twofold and threefold OOF batches")
            r=np.concatenate([np.full(len(c[1]),int(j>=6)) for j,c in enumerate(training)])
            model.fit(x,y,i,g,w,regime=r,scaled_regime=scaled_regime,bounded_regime=bounded_regime)
            meta["matched_cross_regime_training_groups"]=model.regime_groups
            if scaled_regime:meta["training_regime_weight"]=model.regime_weight
        else:model.fit(x,y,i,g,w)
        meta.update(matched_cross_dose_training_groups=model.paired_groups,total_fit_weight=float(w.sum()))
    elif shape_roles:
        w=weights(i);model.fit(x,y,w)
        meta.update(constrained_numeric_axes=4,numeric_axes_at_zero=int((model.w[1:5]==0).sum()),total_fit_weight=float(w.sum()))
    elif role_support:
        w=weights(i);model.fit(x,y,i,w)
        c=model.counts
        meta.update(nonzero_role_features=int((c>0).sum()),sparse_role_features=int(((c>0)&(c<8)).sum()),total_fit_weight=float(w.sum()))
    elif dose_robust or pairwise:
        g=np.concatenate([np.full(len(c[1]),j%3) for j,c in enumerate(training)])
        w=weights(i);model.fit(x,y,g,w)
        meta.update(training_dose_weights=[float(w[g==j].sum()) for j in range(3)],total_fit_weight=float(w.sum()))
        if pairwise:meta["training_pairs_by_informative_dose"]=[len(p)*len(n) for p,n,_ in model.pairs]
    elif identity_weighted:
        w=weights(i); model.fit(x,y,sample_weight=w)
        meta.update(positive_fit_weight=float(w[y==1].sum()),negative_fit_weight=float(w[y==0].sum()),total_fit_weight=float(w.sum()))
    else:model.fit(x,y)
    if coverage_batches is not None:
        if any(set(c[2]).intersection(ids) for c in coverage_batches for ids in settings):
            raise ValueError('coverage training and calibration identities overlap')
        model=Candidate(model,x.shape[1],coverage_batches)
        meta.update(model.metrics)
    buckets=[]
    for fx,z,_ in development:
        bins=model.predict_proba(fx)[:,1] if len(z) else []
        buckets.append(list(zip(bins,z)))
    meta['support_ceiling']=support(buckets)
    return gate(buckets),model,meta
