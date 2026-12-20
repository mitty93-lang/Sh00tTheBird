"""Give repeated perturbations one vote per identity and treat any mistake as failure."""
def choose(cells):
    for q in sorted({s for row in cells for _,s,_ in row}):
        seen={}
        for row in cells:
            for i,s,ok in row:
                if s>=q:seen[i]=seen.get(i,True) and bool(ok)
        if len(seen)>=25 and sum(seen.values())*10>=9*len(seen):
            return float(q)
    return None
