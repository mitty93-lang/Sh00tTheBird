"""Exact retrospective utility of fixed letter-descriptor policies; no model selection."""
import hashlib,json
from fractions import Fraction as F
from pathlib import Path
import sys
PIN='e3ec89b5d291d79bd40481b438fbf481b17f1879db286f42f28b4204c10874b4'
KEYS=('continued','frozen_prior','matched_extra_trees')
def sweep(rows):
 def u(k,w):return rows[k]['correct']-w*rows[k]['wrong']
 cuts={F(0)}
 for i,k in enumerate(KEYS):
  for l in KEYS[:i]:
   dc=rows[k]['correct']-rows[l]['correct'];dw=rows[k]['wrong']-rows[l]['wrong']
   if dw and F(dc,dw)>0:cuts.add(F(dc,dw))
 def choose(w):
  v={k:u(k,w) for k in KEYS}|{'abstain_all':F(0)}
  best=max(v.values());return [k for k in v if v[k]==best]
 cuts.update(F(v['correct'],v['wrong']) for v in rows.values() if v['wrong'])
 c=sorted(cuts);out=[]
 for i,x in enumerate(c):
  nxt=c[i+1] if i+1<len(c) else None; w=(x+nxt)/2 if nxt is not None else x+1
  out.append([str(x),choose(x),choose(w)])
 return out
def analyze(raw):
 if hashlib.sha256(raw).hexdigest()!=PIN:raise ValueError('exact public aggregate required')
 q=json.loads(raw)
 assert q['held_rows']==3597 and q['held_cohort_previously_measured']
 o={}
 for name,rows in q['results'].items():
  assert set(rows)==set(KEYS) and all(v['correct']+v['wrong']==v['issued']<=q['held_rows'] for v in rows.values())
  o[name]=sweep(rows)
 return o
if __name__=='__main__':
 raw=Path(sys.argv[1]).read_bytes();o=analyze(raw)
 if '--check' in sys.argv:
  q=json.loads(raw);n=0
  assert ['617/17',['continued','matched_extra_trees'],['continued']] in o['held_clean_retrospective']
  assert ['1289/42',['continued','matched_extra_trees'],['continued']] in o['held_edge_count_loss_retrospective']
  assert all('continued' not in row[1] and 'continued' not in row[2] for row in o['held_unseen_pair'])
  for k,rows in q['results'].items():
   cuts=o[k]
   for i in range(2001):
    x=F(i,10); last=max((r for r in cuts if F(r[0])<=x),key=lambda r:F(r[0]))
    ranking={j:10*v['correct']-i*v['wrong'] for j,v in rows.items()}|{'abstain_all':0}
    assert set(last[1 if F(last[0])==x else 2])=={j for j,s in ranking.items() if s==max(ranking.values())}
    n+=1
  try:analyze(raw+b' ')
  except ValueError:pass
  else:raise AssertionError('pin')
  print(n,'independent direct score checks and one substituted source hold',file=sys.stderr)
 print(json.dumps(o,sort_keys=True,separators=(',',':')))
