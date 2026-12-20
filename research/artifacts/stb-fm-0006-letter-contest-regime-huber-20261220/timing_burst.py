"""Predeclared row-index timing perturbations; no labels or calibration."""
def burst(row,mode):
    if mode=="stagger":return ((row//5)%3-1)*3
    if mode=="pulse":return 5 if row%23<3 else 0
    if mode=="bipolar":return (-4,4)[(row//7)%2] if row%19<5 else 0
    raise ValueError('unknown stress mode')
