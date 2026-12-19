"""Reciprocal-unique overlap match with bounded absolute capture-time skew."""
from bisect import bisect_left, bisect_right
from collections import defaultdict


def unique_interval(left, right, tolerance):
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError('nonnegative integer tolerance required')
    def candidates(a, b):
        groups = defaultdict(list)
        for i, key, t in b:
            groups[key].append((t, i))
        table = {k: tuple(zip(*sorted(v))) for k, v in groups.items()}
        out = {}
        for i, key, t in a:
            times, ids = table.get(key, ((), ()))
            lo = bisect_left(times, t - tolerance)
            hi = bisect_right(times, t + tolerance)
            if hi - lo == 1:
                out[i] = ids[lo]
        return out
    fwd = candidates(left, right)
    rev = candidates(right, left)
    return sorted((i, j) for i, j in fwd.items() if rev.get(j) == i)
