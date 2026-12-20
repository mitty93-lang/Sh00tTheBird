"""Hold colliding descriptor proposals unless both methods independently agree."""
from collections import Counter
from reconcile import reconcile

def guarded(exact,tolerant,left,right):
    a=dict(left);b=dict(right)
    ca=Counter(a.values());cb=Counter(b.values())
    overlap=set(exact)&set(tolerant)
    return [(i,j) for i,j in reconcile(exact,tolerant) if
            (ca[a[i]]==1 and cb[b[j]]==1) or (i,j) in overlap]
