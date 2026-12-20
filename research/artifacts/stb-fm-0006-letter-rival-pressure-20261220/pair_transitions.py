"""Outcome transitions on an identical pair roster; aggregate only."""
from collections import Counter

def compare(pairs,left,right,labels):
    roster=set(pairs)
    if len(roster)!=len(pairs):raise ValueError('duplicate pair')
    def map_out(rows):
        out={}
        for label,i,j in rows:
            p=(i,j)
            if p not in roster or p in out:raise ValueError('non-unique or unmatched prediction')
            out[p]='right' if label==labels[i] else 'wrong'
        return out
    a,b=map_out(left),map_out(right)
    states=('skip','right','wrong')
    counts=Counter((a.get(p,'skip'),b.get(p,'skip')) for p in roster)
    return {i:{j:counts[i,j] for j in states} for i in states}
