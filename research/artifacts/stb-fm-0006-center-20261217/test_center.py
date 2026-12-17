import ast,itertools
from pathlib import Path
import numpy as np
path=Path(__file__).with_name('mfcc_center.py')
t=ast.parse(path.read_text())
f=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='center')
ns=dict(np=np)
exec(compile(ast.Module(body=[f],type_ignores=[]),str(path),'exec'),ns)
center=ns['center']; checks=0
shifts=(0,1,-1,2,-2,4,-4,8)
for offset,scale,phase in itertools.product(shifts,range(1,9),range(16)):
    x=((np.arange(416).reshape(1,32,13)*scale+phase)%31)/16
    additive=offset*(np.arange(13)%3-1) + (np.arange(13)-6)/8
    expected=np.array([[(row[i]-sum(z[i] for z in x[0])/32) for i in range(13)] for row in x[0]])
    assert np.array_equal(center(x)[0],expected)
    assert np.array_equal(center(x+additive)[0],expected)
    checks+=1
print(f'{checks} exact temporal-centering and translation-invariance controls')
