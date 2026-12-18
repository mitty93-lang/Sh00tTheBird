"""Propose capture shifts from observed equal-key pairs; require reciprocal support."""
from collections import defaultdict
from calibrate import infer

def propose(left,right):
    right_by_key=defaultdict(list)
    for _,k,t in right:right_by_key[k].append(t)
    # Independent contract: bounded shifts and minimum supported correspondences.
    options={rt-lt for _,k,lt in left for rt in right_by_key[k] if abs(rt-lt)<=100}
    if not options:return None,[]
    # Unattainable bounded shift serves as zero-support comparator if singleton.
    return infer(left,right,sorted(options) if len(options)>1 else sorted(options|{201}),3)

def blocks(left,right):
    a,b=defaultdict(list),defaultdict(list)
    for label,row in left:a[label].append(row)
    for label,row in right:b[label].append(row)
    out=[]; offsets={}
    for label in sorted(a.keys()|b.keys()):
        shift, pairs=propose(a[label],b[label]);offsets[label]=shift;out.extend(pairs)
    return sorted(out),offsets
