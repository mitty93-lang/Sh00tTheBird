"""Choose one fixed convex specialist weight using only development log loss."""
import numpy as np

def choose(cells,clean_tolerance=.01):
    if len(cells)!=3:raise ValueError('expected negative, clean and positive development cells')
    def score(w):
        return [float(-np.mean(np.log(np.maximum(1e-8,(1-w)*a+w*b)))) for a,b in cells]
    original=score(0.0)
    plans=[]
    for i in range(11):
        w=i/10;loss=score(w)
        if loss[1]<=original[1]+clean_tolerance:
            plans.append(((max(loss),i),loss))
    (value,idx),loss=min(plans)
    return idx/10,original,loss

def evaluate(models,rows,dev,held,cols,matrix):
    a,b=models['duplicated_clean'],models['signed_training']
    if not np.array_equal(a.classes_,b.classes_):raise ValueError('incompatible labels')
    def probabilities(ids,dose):
        x=matrix(rows,ids,cols,dose)
        return a.predict_proba(x),b.predict_proba(x)
    def marg(P):
        s=np.sort(P,axis=1);return s[:,-1]-s[:,-2]
    yu=np.array([rows[i][0] for i in dev]);r=np.arange(len(dev))
    cells=[(x[r,yu],y[r,yu]) for x,y in [probabilities(dev,k) for k in (-1,0,1)]]
    w,old,d=choose(cells);u,v=probabilities(dev,0)
    target=len(dev)*85//100
    def cut(P):return float(sorted(marg(P),reverse=True)[target-1])
    c=(cut(u),cut((1-w)*u+w*v));truth=np.array([rows[i][0] for i in held]);z=np.arange(len(held));result={}
    for k in (-2,-1,0,1,2):
        x,y=probabilities(held,k);agg={}
        for name,P,t in [('clean',x,c[0]),('robust_mix',(1-w)*x+w*y,c[1])]:
            correct=a.classes_[np.argmax(P,axis=1)]==truth;accepted=marg(P)>=t
            agg[name]={'all_correct':int(correct.sum()),'correct_accepted':int((correct&accepted).sum()),
                       'wrong_accepted':int((~correct&accepted).sum()),
                       'log_loss':float(-np.mean(np.log(np.maximum(1e-8,P[z,truth]))))}
        result[str(k)]=agg
    return {'signed_weight':w,'dev_clean_tolerance':.01,'dev_order':[-1,0,1],'dev_log_loss_clean':old,'dev_log_loss_mix':d,'clean_dev_margin_cutoffs':list(c),'held':result}
