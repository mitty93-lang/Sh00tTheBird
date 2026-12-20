"""Route specialist weight by clean model's predicted class, never true held label."""
import numpy as np

def select(options,correct_floor,wrong_ceiling):
    return min((x for x in options if x[2]>=correct_floor and x[3]<=wrong_ceiling),key=lambda x:(x[1],x[0]))

def mix(p,q,weights):
    w=np.asarray(weights)[np.argmax(p,axis=1)][:,None]
    return (1-w)*p+w*q

def evaluate(models,rows,dev,held,features,matrix,baseline_cut,global_weight):
    a,b=models['duplicated_clean'],models['signed_training']
    if not np.array_equal(a.classes_,b.classes_):raise ValueError('incompatible classes')
    def probs(ids,dose):
        x=matrix(rows,ids,features,dose);return a.predict_proba(x),b.predict_proba(x)
    def rank(p):
        vals=np.sort(p,axis=1);return a.classes_[np.argmax(p,axis=1)],vals[:,-1]-vals[:,-2]
    def scores(p,y,cut):
        k,g=rank(p);ok=g>=cut
        return int((ok&(k==y)).sum()),int((ok&(k!=y)).sum())
    dy=np.array([rows[i][0] for i in dev]); cells={k:probs(dev,k) for k in (-1,0,1)}
    weights=[0.0]*len(a.classes_)
    sy=[]
    for i,k in enumerate(a.classes_):
        groups={j:np.argmax(x,axis=1)==i for j,(x,_) in cells.items()}
        if min(int(mask.sum()) for mask in groups.values())<25:continue
        clean=groups[0]
        choices=[]
        for w in (0.,.3,.6):
            ps={j:((1-w)*x+w*y)[groups[j]] for j,(x,y) in cells.items()}
            loss=max(float(-np.log(np.maximum(1e-8,p[np.arange(len(p)),dy[groups[j]]])).mean()) for j,p in ps.items())
            c,e=scores(ps[0],dy[clean],baseline_cut)
            choices.append((w,loss,c,e))
        w,loss,c,e=select(choices,*choices[0][2:]);weights[i]=w
        sy.append({'predicted_letter':chr(int(k)+65),'clean_dev_support':int(clean.sum()),'selected_weight':w,
                   'clean_dev_control':list(choices[0][2:]),'clean_dev_routed':[c,e]})
    hold=np.array([rows[i][0] for i in held]);h={}
    for d in (-2,-1,0,1,2):
        p,q=probs(held,d)
        h[str(d)]={'control':list(scores(p,hold,baseline_cut)),
                   'fixed_0_6_at_same_margin':list(scores((1-global_weight)*p+global_weight*q,hold,baseline_cut)),
                   'routed':list(scores(mix(p,q,weights),hold,baseline_cut))}
    return {'common_margin':baseline_cut,'weights':weights,'dev_routes':sy,'held_correct_wrong':h}
