"""Label-blind simulated descriptor quantization drift, never changes join keys."""
def drift(values,row,mode):
    out=list(values)
    if mode=='sparse_down':
        for j in (0,5,10,15):
            if (row+3*j)%11<3:out[j]=max(0,out[j]-1)
    elif mode=='alternating':
        for j in (0,5,10,15):
            if (row+j)%3==0:out[j]=max(0,min(15,out[j]+(-1 if (row+j)%2 else 1)))
    elif mode=='paired_offset':
        for j in (11,12,13,14):
            if (row//7)%4==0:out[j]=max(0,min(15,out[j]+(1 if j%2 else -1)))
    else:raise ValueError('unknown drift schedule')
    return out
