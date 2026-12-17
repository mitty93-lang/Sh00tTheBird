"""Execute the exact published mask function on generated inputs without any private dependencies."""
import ast,hashlib
from pathlib import Path
import numpy as np
s=Path(__file__).with_name('mfcc_coefficients.py').read_text()
tree=ast.parse(s)
fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='mask')
ns={'np':np,'sha':lambda b:hashlib.sha256(b).hexdigest()}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'exact-mask','exec'),ns)
g=np.random.default_rng(1553)
a=g.uniform(.1,1,(256,32,13)).astype(np.float32)
reserved={2,5,9,12}
for m in ('fit','cal','held'):
 b=ns['mask'](a,m)
 old=a.copy()
 for i,row in enumerate(b):
  removed={j for j in range(13) if np.all(row[:,j]==0)}
  assert (len(removed)==2 and removed<=reserved and len(removed & {2,5})==1) if m=='held' else (len(removed)==1 and not removed & reserved)
  for j in set(range(13))-removed:assert np.array_equal(row[:,j],a[i,:,j])
 assert np.array_equal(a,old)
try:ns['mask'](a,'unknown')
except ValueError:pass
else:raise AssertionError('unknown view unexpectedly accepted')
print('768 synthetic exact mask invariant cases + unrecognized regime held')
