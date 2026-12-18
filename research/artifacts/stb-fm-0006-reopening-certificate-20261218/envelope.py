"""Find exact terminal outputs of the published reopening guard under allowed histories."""
def envelope(steps):
    if not steps or len(steps)>64 or any(not step or len(step)>27 or any(x is not None and(type(x)is not int or not 0<=x<26) for x in step) for step in steps):
        raise ValueError('supply 1 to 64 nonempty sets of possible labels or null')
    states={(False,False,None,None)}
    for opts in steps:
        fresh=set()
        for seen,lost,prev,_ in states:
            for v in opts:
                next_loss=lost or (seen and v is None)
                output=v if not next_loss or v==prev else None
                fresh.add((seen or v is not None,next_loss,v,output))
        states=fresh
    return {v for *_,v in states}

def certificate(steps):
    out=envelope(steps)
    return dict(possible_labels=sorted(v for v in out if v is not None),abstention_possible=None in out,
        invariant_admitted_label=next(iter(out)) if len(out)==1 else None)
