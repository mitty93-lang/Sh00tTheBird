import ast,itertools
from pathlib import Path
import numpy as np
p=Path(__file__).with_name('letter_consensus.py'); ns={'np':np}
exec(compile(ast.Module(body=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='gate'],type_ignores=[]),str(p),'exec'),ns)
n=0
for bits in itertools.product(range(2),repeat=8):
 v=np.repeat([.2,.4,.6,.8],32); good=np.repeat(bits[:4],32); match=np.repeat(bits[4:],32).astype(bool)
 choices=[]
 for c in (.2,.4,.6,.8):
  t=[i for i in range(len(v)) if v[i]>=c and match[i]]
  if len(t)>=100 and sum(int(good[i]) for i in t)*100>=98*len(t):choices.append(c)
 assert ns['gate'](v,good,match)==(min(choices) if choices else None)
 n+=1
print(n,'exhaustive policy controls')
