"""Equal-weight cross-view vote vectors and development-only coverage calibration."""
def fused(vectors):
    if len(vectors)!=3 or not vectors[0] or any(len(a)!=len(vectors[0]) for a in vectors):
        raise ValueError('three aligned vectors required')
    scores=[sum(s) for s in zip(*vectors)]
    k=max(range(len(scores)),key=scores.__getitem__)
    return k,scores[k]
def threshold(confidences,target_count):
    if type(target_count)is not int or not 1<=target_count<=len(confidences):
        raise ValueError('invalid development coverage target')
    return sorted(confidences,reverse=True)[target_count-1]
