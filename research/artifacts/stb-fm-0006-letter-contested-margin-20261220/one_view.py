"""Single constituent descriptor drift, with unchanged opposite view."""
from descriptor_stress import drift

def rows_by_view(pairs,rows,ids,mode,side):
    if side not in ('A','B'):raise ValueError('unknown view')
    a,b=[],[]
    for i,j in pairs:
        a.append(drift(rows[i],ids[i],mode) if side=='A' else rows[i])
        b.append(drift(rows[j],ids[j],mode) if side=='B' else rows[j])
    return a,b
