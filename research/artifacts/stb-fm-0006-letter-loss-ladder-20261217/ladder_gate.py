"""Frozen nested descriptor-loss audit utilities."""
def ladder(mask):
    rest=tuple(i for i in range(16) if i not in mask)
    return ((),tuple(mask[:2]),tuple(mask),tuple(sorted(tuple(mask)+rest[:2])),tuple(sorted(tuple(mask)+rest[:4])))
def audit(labels):
    previous=None;seen=False;withheld=False
    reopened=flips=dropped=0
    for i,x in enumerate(labels):
        if x is None:
            if previous is not None:dropped+=1
            if seen:withheld=True
        else:
            if i and previous is None and withheld:reopened+=1
            if previous is not None and x!=previous:flips+=1
            seen=True
        previous=x
    return reopened,flips,dropped
