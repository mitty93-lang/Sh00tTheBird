"""Offline diagnostics for complementary descriptor observations that may be mispaired."""
from collections import defaultdict
def cyclic_groups(keys):
    d=defaultdict(list)
    for i,k in enumerate(keys):d[k].append(i)
    result=list(range(len(keys)))
    for group in d.values():
        for i,j in zip(group,group[1:]+group[:1]):result[i]=j
    return result
def union(a,b,route,left_id,right_id):
    if route=='identity' and left_id!=right_id:return None
    if route in ('identity','strict') and any(x is not None and y is not None and x!=y for x,y in zip(a,b,strict=True)):return None
    return [x if x is not None else y for x,y in zip(a,b,strict=True)]
