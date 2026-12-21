"""Conditional OOF comparison between two nominated labels, never a truth-free assumption."""
import numpy as np

def contrast(forward, reverse):
    return forward-reverse

def exclusive(forward, reverse, eligible, nominee, rival, truth, ids):
    p, r = nominee == truth, rival == truth
    use = eligible & np.logical_xor(p,r)
    d = contrast(forward[use],reverse[use])
    return np.concatenate((d,-d)), np.r_[p[use],r[use]].astype(int), np.tile(ids[use],2)
