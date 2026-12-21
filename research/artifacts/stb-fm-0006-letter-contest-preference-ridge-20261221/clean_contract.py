"""Fixed view-A mixture subject to exact clean-development acceptance floors."""
import numpy as np

def select(grid,base_correct,base_wrong):
    legal=[x for x in grid if x[2]>=base_correct and x[3]<=base_wrong]
    if not legal:raise ValueError('no valid baseline')
    return min(legal,key=lambda x:(x[1],x[0]))

def evaluate(models,rows,dev,held,cols,matrix):
    a,b=models['duplicated_clean'],models['signed_training']
    if not np.array_equal(a.classes_,b.classes_):raise ValueError('incompatible classes')
    def probs(ids,k):
        data=matrix(rows,ids,cols,k);return a.predict_proba(data),b.predict_proba(data)
    def margin(p):
        z=np.sort(p,axis=1);return z[:,-1]-z[:,-2]
    def metrics(p,labels,cut):
        truth=(a.classes_[np.argmax(p,axis=1)]==labels);ok=margin(p)>=cut
        return int((ok&truth).sum()),int((ok&~truth).sum())
    d={k:probs(dev,k) for k in (-1,0,1)}
    labels=np.array([rows[i][0] for i in dev]);idx=np.arange(len(dev));target=len(dev)*85//100
    options=[]
    for q in range(11):
        w=q/10
        p={k:(1-w)*x+w*y for k,(x,y) in d.items()}
        cut=float(sorted(margin(p[0]),reverse=True)[target-1])
        correct,wrong=metrics(p[0],labels,cut)
        loss=max(float(-np.mean(np.log(np.maximum(1e-8,p[k][idx,labels])))) for k in d)
        options.append((w,loss,correct,wrong,cut))
    w,loss,c,e,cut=select(options,options[0][2],options[0][3])
    y=np.array([rows[i][0] for i in held]); result={}
    for k in (-2,-1,0,1,2):
        x,v=probs(held,k)
        result[str(k)]={'control':list(metrics(x,y,options[0][4])),'accepted_floor_mixture':list(metrics((1-w)*x+w*v,y,cut))}
    return {'weight':w,'dev_loss':loss,'margin_cut':cut,'dev_correct_wrong':[c,e],
            'dev_baseline_correct_wrong':list(options[0][2:4]),'dev_grid':options,'held_correct_wrong':result}
