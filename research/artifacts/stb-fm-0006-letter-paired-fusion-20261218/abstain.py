"""Choose broadest admissible confidence bin threshold, grouping exact ties."""
def select(rows,minimum=100):
    hist=[[0,0] for _ in range(49)]
    for score,correct in rows:
        hist[score][0]+=1;hist[score][1]+=bool(correct)
    n=g=0;threshold=None
    for i in range(48,-1,-1):
        a,b=hist[i];n+=a;g+=b
        if a and n>=minimum and 20*g>=19*n:threshold=i
    return threshold
def count(rows,cut):
    y=[b for n,b in rows if cut is not None and n>=cut]
    return dict(correct=sum(y),wrong=len(y)-sum(y),held=len(rows)-len(y))
