"""Combine OOF regimes after checking that each covers the training universe once."""
from collections import Counter

def combine(training,*regimes):
    expected=Counter(training)
    if not expected or any(n!=1 for n in expected.values()) or len(regimes)<2:
        raise ValueError('unique training universe and at least two regimes required')
    merged=[]
    for regime in regimes:
        groups=list(regime)
        confirmed=Counter(i for ids,_ in groups for i in ids)
        if confirmed!=expected:
            raise ValueError('fold regime omits, repeats or adds a training identity')
        merged.extend(groups)
    return merged
