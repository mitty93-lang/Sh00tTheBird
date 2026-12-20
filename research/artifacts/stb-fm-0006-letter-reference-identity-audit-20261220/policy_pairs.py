"""Compare aggregate policy changes paired by source identity, never export identities."""
def compare(a,b):
    l,r=set(a),set(b)
    return {'same':sum(a[k]==b[k] for k in l&r),'changed_label':sum(a[k]!=b[k] for k in l&r),'left_only':len(l-r),'right_only':len(r-l)}
