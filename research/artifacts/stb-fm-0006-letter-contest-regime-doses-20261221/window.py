"""Add an explicit coarse capture window to overlap keys."""
def window_rows(indices,keys,ticks,width,shift=0):
    if type(width)is not int or width<=0 or type(shift)is not int:raise ValueError('invalid capture grid')
    return [(i,(keys[i],(ticks[i]+shift)//width)) for i in indices]
