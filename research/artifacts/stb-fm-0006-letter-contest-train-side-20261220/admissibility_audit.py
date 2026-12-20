"""Count mutually exclusive admission decisions by stable predicted-letter group."""
from collections import Counter

def audit(labels, candidates, baseline_seen, b_agrees, a_agrees, specialist_agrees, baseline_agrees, scores, cutoff, correct):
    buckets = {k: Counter() for k in ('A-F', 'G-M', 'N-S', 'T-Z')}
    for p, seen, b, a, s, original, score, good in zip(candidates, baseline_seen, b_agrees, a_agrees, specialist_agrees, baseline_agrees, scores, correct, strict=True):
        c = labels[int(p)]
        if not isinstance(c, str) or len(c)!=1 or not 'A'<=c<='Z':
            raise ValueError('expected a predicted uppercase letter')
        bucket = buckets['A-F' if c <= 'F' else 'G-M' if c <= 'M' else 'N-S' if c <= 'S' else 'T-Z']
        # Order is fixed in advance; overlapping causes are counted at the first stage.
        reason = ('baseline_already_admitted' if seen else 'B_disagreement' if not b else
                  'A_disagreement' if not a else 'specialist_disagreement' if not s else
                  'original_label_disagreement' if not original else
                  'below_development_cutoff' if cutoff is None or score < cutoff else 'added')
        bucket[reason + ('_correct' if good else '_wrong')] += 1
    return {k: dict(v) for k,v in buckets.items()}
