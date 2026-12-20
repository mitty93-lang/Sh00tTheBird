"""Disjoint source identity audit: assign identical observations to the same fold."""
def partition(ids, scores, eligible, correct):
    return [[(float(s),int(c)) for i,s,e,c in zip(ids,scores,eligible,correct) if e and i%2==fold] for fold in (0,1)]
