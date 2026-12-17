"""Select a confidence score on search rows, then fit its cutoff on disjoint rows."""
from mask_gate import robust,counts

GRID=(0,1,2,3,4)
def features_to_score(confidence,margin,weight):
    if weight not in GRID:raise ValueError('unsupported prespecified margin weight')
    return ((4-weight)*confidence+weight*margin)/4

def split_development(row_ids):
    # Prior source assigns globally unique rows before this split.
    return [i for i in row_ids if i%3!=0],[i for i in row_ids if i%3==0]

def frames_for_weight(features,weight):
    return [[(features_to_score(conf,margin,weight),good) for conf,margin,good in rows] for rows in features]

def select_weight(features,minimum=25):
    options=[]
    for w in GRID:
        masks=frames_for_weight(features,w)
        cutoff=robust(masks,minimum)
        if cutoff is None:continue
        support=[sum(counts(frame,cutoff).values()) for frame in masks]
        options.append((min(support),sum(support),-w))
    return -max(options)[2] if options else 0
