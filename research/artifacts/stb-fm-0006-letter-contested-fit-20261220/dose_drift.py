"""Signed dose on the frozen sparse support used in the one-view audit."""
def signed_dose(values,row,delta):
    if type(delta) is not int or delta not in (-2,-1,0,1,2):
        raise ValueError('invalid drift dose')
    out=list(values)
    for j in (0,5,10,15):
        if (row+3*j)%11<3:
            out[j]=min(15,max(0,out[j]+delta))
    return out
