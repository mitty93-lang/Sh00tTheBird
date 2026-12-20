"""Matched fixed-budget view-A tree fits with or without signed perturbations."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from dose_drift import signed_dose
from specialist_rescue import evaluate as rescue_evaluation
from robust_mix import evaluate as robust_evaluation
from clean_contract import evaluate as acceptance_evaluation
from class_routing import evaluate as routed_evaluation
from two_layout_routing import evaluate as two_layout

def matrix(rows,ids,features,dose):
    return np.asarray([[signed_dose(rows[i][1:],i,dose)[j] for j in features] for i in ids],dtype=np.float32)/15

def fit_pair(rows,train,features):
    y=np.array([rows[i][0] for i in train])
    grids={q:matrix(rows,train,features,q) for q in (-1,0,1)}
    return {name:ExtraTreesClassifier(n_estimators=48,min_samples_leaf=1,random_state=12321,n_jobs=1)
            .fit(np.vstack([grids[q] for q in doses]),np.tile(y,3))
            for name,doses in [('duplicated_clean',(0,0,0)),('signed_training',(-1,0,1))]}

def score(m,x):
    p=m.predict_proba(x);top=np.argmax(p,axis=1);q=np.sort(p,axis=1)
    return m.classes_[top],q[:,-1]-q[:,-2]

def select_cut(scores,n):
    if not 1<=n<=len(scores):raise ValueError('invalid requested coverage')
    return float(sorted(scores,reverse=True)[n-1])

def evaluate(rows,train,dev,held,features,features_b):
    models=fit_pair(rows,train,features)
    clean=matrix(rows,dev,features,0);n=len(dev)*85//100
    thresholds={k:select_cut(score(m,clean)[1],n) for k,m in models.items()}
    labels=np.array([rows[i][0] for i in held]);res={}
    for dose in (-2,-1,0,1,2):
        h=matrix(rows,held,features,dose); table={}
        for k,m in models.items():
            pred,margin=score(m,h);ok=pred==labels; accept=margin>=thresholds[k]
            table[k]={'all_correct':int(ok.sum()),'accepted_correct':int((ok&accept).sum()),'accepted_wrong':int((~ok&accept).sum())}
        res[str(dose)]=table
    routing=routed_evaluation(models,rows,dev,held,features,matrix,thresholds['duplicated_clean'],.6)
    two=two_layout(models,rows,train,dev,held,features,features_b,routing['weights'],matrix)
    return {'two_layout_routing':two,'thresholds':thresholds,'tree_count_each':48,'training_rows_each':3*len(train),'test_rows':len(held),'view_features':list(features),'dev_target':n,'held_doses':res,'specialist_rescue':rescue_evaluation(models,rows,dev,held,features,thresholds,matrix,score),'robust_mixture':robust_evaluation(models,rows,dev,held,features,matrix),'clean_acceptance_contract':acceptance_evaluation(models,rows,dev,held,features,matrix),'class_routing':routing}
