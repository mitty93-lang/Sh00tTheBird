"""Summarize repeated recovery predictions by canonical held-example identity."""
from collections import defaultdict
def cohort(rows):
    examples=defaultdict(list); counts=set()
    for cell,i,j,good in rows:
        if (cell,i,j) in counts:raise ValueError('duplicate pair within cell')
        counts.add((cell,i,j));examples[i].append((cell,i==j,bool(good)))
    return dict(trace_count=len(counts),unique_examples=len(examples),
        ever_wrong=sum(any(not good for _,_,good in q) for q in examples.values()),
        ever_mispaired=sum(any(not aligned for _,aligned,_ in q) for q in examples.values()),
        consistently_correct=sum(all(good for _,_,good in q) for q in examples.values()),
        repeat_examples=sum(len(q)>1 for q in examples.values()),
        support_histogram={str(n):sum(len(q)==n for q in examples.values()) for n in sorted({len(q) for q in examples.values()})})
