"""Hold out each development dose from threshold selection; no held labels."""
from cell_gate import gate
def audit(cells):
    details=[]
    for i,cell in enumerate(cells):
        cut=gate([c for j,c in enumerate(cells) if j!=i])
        yes=[ok for s,ok in cell if cut is not None and s>=cut]
        good=int(sum(yes));n=len(yes)
        details.append({'threshold':cut,'correct':good,'wrong':n-good,'pass':n>=20 and 10*good>=9*n})
    return (gate(cells) if details and all(q['pass'] for q in details) else None),details
