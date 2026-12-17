import ast,itertools
from pathlib import Path
from collections import Counter
import numpy as np
p=Path(__file__).with_name('letter_triplet.py')
ns={'np':np}
selected=[x for x in ast.parse(p.read_text()).body if (isinstance(x,ast.Assign) and x.targets[0].id in {'FRESH','EDGE'}) or (isinstance(x,ast.FunctionDef) and x.name in {'remove','diverse_masks'})]
exec(compile(ast.Module(body=selected,type_ignores=[]),str(p),'exec'),ns)
allowed=set(itertools.combinations(range(16),3))-{(12,13,14)}
n=0
for seed in range(8):
 fixture=np.arange(1,33,dtype=np.float32)[None,:].repeat(2*len(allowed),axis=0); before=fixture.copy()
 counts=Counter()
 for original,masked in zip(before,ns['diverse_masks'](fixture,seed)):
  dropped=tuple(np.flatnonzero(masked[:16]==0))
  assert dropped in allowed and tuple(np.flatnonzero(masked[16:]==0))==dropped
  assert all(masked[k]==original[k] for k in range(32) if k%16 not in dropped)
  counts[dropped]+=1;n+=1
 assert set(counts)==allowed and set(counts.values())=={2} and np.array_equal(fixture,before)
print(f'{n} independent exactly balanced controls; edge block [12, 13, 14] absent in every permutation')
