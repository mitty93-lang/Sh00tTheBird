"""Compare consensus support for proposed merged letter predictions."""
def support(merged,left,right):
    return 1+int(merged==left)+int(merged==right)
def accepts(merged,left,right,minimum):
    if minimum not in (1,2,3):
        raise ValueError('invalid support threshold')
    return support(merged,left,right)>=minimum
