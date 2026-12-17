"""Development-only class-conditioned consensus for UCI uppercase descriptors."""
from itertools import groupby

def select(triples, minimum):
    triples = sorted(triples, key=lambda item: item[0], reverse=True)
    selected = good = 0
    cutoff = None
    for score, group in groupby(triples, key=lambda item: item[0]):
        for _, correct in group:
            selected += 1
            good += bool(correct)
        if selected >= minimum and good * 100 >= 98 * selected:
            cutoff = float(score)
    return cutoff

def thresholds(frames, minimum=20):
    groups=[[] for _ in range(26)]
    for letter, score, correct in frames:
        groups[letter].append((score,correct))
    return [select(group,minimum) for group in groups]

def accept(letter, score, matched, cutoffs):
    cut=cutoffs[letter]
    return bool(matched and cut is not None and score>=cut)
