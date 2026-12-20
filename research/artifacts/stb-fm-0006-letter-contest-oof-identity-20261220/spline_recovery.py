"""Calibrate an abstention recovery threshold on development alone."""
def cutoff(scores,correct,eligible,min_count=10):
    groups={}
    for score,hit,ok in zip(scores,correct,eligible):
        if ok:
            n,k=groups.get(float(score),(0,0))
            groups[float(score)]=(n+1,k+int(hit))
    total=hits=0;best=None
    for score,(n,k) in sorted(groups.items(),reverse=True):
        total+=n;hits+=k
        if total>=min_count and hits*10>=9*total:
            best=score
    return best
