"""Prefix-causal admission guards after an admitted label is first withheld."""
def guards(labels):
    admitted=lost=False
    previous=None
    latch=[];confirm=[]
    for label in labels:
        if label is None and admitted:lost=True
        if not lost:
            latch.append(label);confirm.append(label)
        else:
            latch.append(None)
            confirm.append(label if label is not None and label==previous else None)
        admitted=admitted or label is not None
        previous=label
    return latch,confirm
