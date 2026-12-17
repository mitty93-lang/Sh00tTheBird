import ast,itertools
from pathlib import Path
import numpy as np
fn=Path(__file__).with_name('mfcc_scale.py')
tree=ast.parse(fn.read_text()); body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('center','standard')]
ns=dict(np=np)
exec(compile(ast.Module(body=body,type_ignores=[]),str(fn),'exec'),ns)
ref=np.arange(1,14)/8
count=0
for factor,delta,phase in itertools.product((.25,.5,1,2,4,8),range(-8,9),range(16)):
    x=((np.arange(416).reshape(32,13)+phase)%23)/16
    x[:,0]=3
    a=x-x.mean(axis=0); r=np.linalg.norm(a,axis=0)/np.sqrt(32)
    expected=np.column_stack([a[:,i]*ref[i]/r[i] if r[i] else np.zeros(32) for i in range(13)])
    shifted=x*factor*(1+np.arange(13)/8)+delta*(np.arange(13)-5)/4
    z=ns['standard'](shifted[None],ref)[0]
    assert np.array_equal(z[:,0],np.zeros(32)) and np.max(np.abs(z-expected))<3e-7
    count+=1
print(f'{count} independent normalized-trajectory controls including constant columns')
