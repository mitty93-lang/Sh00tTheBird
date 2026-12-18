"""Reciprocal unique joins for two finite recorded streams."""
from collections import defaultdict
def unique_pairs(left,right):
    def group(rows):
        out=defaultdict(list);seen=set()
        for i,k in rows:
            if i in seen:raise ValueError('repeated stream identity')
            seen.add(i);out[k].append(i)
        return out
    a,b=group(left),group(right)
    return sorted((v[0],b[k][0]) for k,v in a.items() if len(v)==1 and len(b.get(k,()))==1)
