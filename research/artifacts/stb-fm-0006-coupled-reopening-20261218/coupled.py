"""Exact terminal outputs and witness paths for a layered transition graph."""
def reachable(layers,edges):
    if type(layers)is not list or not 1<=len(layers)<=64 or len(edges)!=len(layers)-1:
        raise ValueError('invalid layered path length')
    for layer in layers:
        if type(layer)is not dict or not 1<=len(layer)<=128 or any(type(k)is not str or not k or (v is not None and(type(v)is not int or not 0<=v<26)) for k,v in layer.items()):
            raise ValueError('invalid node labels')
    states={(k,v is not None,False,v):(k,) for k,v in layers[0].items()}
    for i,arcs in enumerate(edges):
        adj={}
        for a,b in arcs:
            if a not in layers[i] or b not in layers[i+1]:raise ValueError('edge crosses unknown node')
            targets=adj.setdefault(a,set())
            if b in targets:raise ValueError('duplicate edge')
            targets.add(b)
        nxt={}
        for (node,seen,lost,_),history in states.items():
            previous=layers[i][node]
            for dest in adj.get(node,()):
                value=layers[i+1][dest];lost2=lost or(seen and value is None)
                emitted=value if not lost2 or previous==value else None
                key=(dest,seen or value is not None,lost2,emitted)
                seq=history+(dest,)
                if key not in nxt or seq<nxt[key]:nxt[key]=seq
        states=nxt
    outcomes={}
    for (*_,out),w in states.items():
        if out not in outcomes or w<outcomes[out]:outcomes[out]=w
    return outcomes
