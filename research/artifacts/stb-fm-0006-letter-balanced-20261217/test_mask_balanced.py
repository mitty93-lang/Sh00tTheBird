import ast
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
p=Path(__file__).with_name('letter_mask_balanced.py')
ns={'np':np}
selected=[x for x in ast.parse(p.read_text()).body if (isinstance(x,ast.Assign) and x.targets[0].id in {'FRESH','EDGE'}) or (isinstance(x,ast.FunctionDef) and x.name in {'remove','diverse_masks'})]
exec(compile(ast.Module(body=selected,type_ignores=[]),str(p),'exec'),ns)
all_pairs={tuple(p) for p in combinations(range(16),2)}
checks=0
for seed in range(16):
 src=np.ones((238,32),np.float32)
 edited=ns['diverse_masks'](src,seed)
 uses=Counter()
 for row in edited:
  a=tuple(np.flatnonzero(row[:16]==0));b=tuple(np.flatnonzero(row[16:]==0))
  assert a==b and len(a)==2
  uses[a]+=1;checks+=1
 assert set(uses)==all_pairs-{ns['FRESH']} and set(uses.values())=={2}
 assert np.all(src==1)
print(f'{checks} independent pair masks; equal counts in 16 different permutations; exact reserved pair never present')
