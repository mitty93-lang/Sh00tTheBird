"""Eight fixed dispersed four-feature masks; each coordinate occurs twice."""
def reserve_grid():
    return [(i,i+4,i+8,i+12) for i in range(4)]+[tuple(4*j+(i+j)%4 for j in range(4)) for i in range(4)]

def paired(a,b):
    both=sum(x and y for x,y in zip(a,b,strict=True))
    return dict(both=both,only_confidence=sum(a)-both,only_mixed=sum(b)-both,neither=len(a)-sum(a)-sum(b)+both)
