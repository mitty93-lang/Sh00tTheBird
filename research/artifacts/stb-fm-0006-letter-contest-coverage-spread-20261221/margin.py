"""Top-two weighted vote margin, with deterministic ordering on class ties."""
def margin(vectors,w):
    q=[sum(x*y for x,y in zip(w,col)) for col in zip(*vectors)]
    if len(q)<2:raise ValueError('two aligned classes required')
    order=sorted(range(len(q)),key=lambda i:(-q[i],i))
    return order[0],q[order[0]]-q[order[1]]
