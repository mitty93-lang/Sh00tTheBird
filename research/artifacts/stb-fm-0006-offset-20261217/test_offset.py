"""Execute the exact published stress routine against an independent synthetic oracle."""
import ast,hashlib
from pathlib import Path
import numpy as np
x=Path(__file__).with_name('mfcc_common_offset.py').read_text()
f=next(n for n in ast.parse(x).body if isinstance(n,ast.FunctionDef) and n.name=='mask')
sha=lambda b:hashlib.sha256(b).hexdigest()
q={'np':np,'sha':sha};exec(compile(ast.Module(body=[f],type_ignores=[]),'exact-offset','exec'),q)
rng=np.random.default_rng(162321);a=rng.normal(size=(256,32,13)).astype(np.float32)
for m,amp,cols in [('fit',.28,list(range(0,13,2))),('cal',.45,list(range(0,13,2))),('held',.8,list(range(1,13,2)))]:
 b=q['mask'](a,m)
 for row,result in zip(a,b):
  bits=f'{int(sha(row.tobytes())[:8],16):032b}'[::-1]
  expected=np.zeros(13,dtype=np.float32)
  for c in cols:expected[c]=amp if bits[c]=='1' else -amp
  assert np.allclose(result-row,expected[None],atol=3e-7,rtol=0)
try:q['mask'](a,'unknown')
except ValueError:pass
else:raise AssertionError('unknown regime accepted')
print('768 independently calculated stress inputs and malformed regime held')
