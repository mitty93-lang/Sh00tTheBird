import ast,itertools
from pathlib import Path
import numpy as np,hashlib
source=ast.parse(Path(__file__).with_name('letter_descriptors.py').read_text())
ns={'np':np,'hashlib':hashlib}
exec(compile(ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in ('encode','remove','split','sha')],type_ignores=[]),'test subset','exec'),ns)
encode,remove,split=[ns[k] for k in ('encode','remove','split')]
n=0
for v in range(16):
 for i,j in itertools.combinations(range(16),2):
  x,mask=encode([[v]*16]);q=remove(x,[i,j])
  assert mask.tolist()==[16.] and (q[0,16:]==0).sum()==2
  assert (q[0,[i,j]]==0).all() and all(q[0,k]==x[0,k] for k in range(16) if k not in (i,j))
  n+=1
for bad in ([True]*16,[0]*15,[16]*16,[-1]*16,[0.0]*16, list(range(16))+[0]):
 try:encode([bad])
 except ValueError:pass
 else:raise AssertionError(bad)
fixture=[(0,)+(0,)*16]*16000+[(1,)+(0,)*16,(2,)+(1,)*16,(2,)+(1,)*16]
sp=split(fixture)
assert sum(map(len,sp))==2 and sp[2]==[16001]
print(f'{n} synthetic two-slot descriptor masks + 6 invalid-input and 1 exact-vector leakage check')
