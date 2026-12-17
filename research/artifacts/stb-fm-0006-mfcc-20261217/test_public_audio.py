"""Independent input-bound, gap interpolation, artifact identity, and CLI checks."""
import json,re,subprocess,sys,tempfile
from hashlib import sha256
from itertools import product
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from stb_arabic_experimental import ROOT, SOURCE, resize, transform, optimum
def h(x): return sha256(x).hexdigest()
rng=np.random.default_rng(15)
x=rng.uniform(-2,2,(128,32,13)).astype(np.float32)
out=transform(x,'held_burst')
for i,r in enumerate(x):
    j=5+int(h(r.tobytes())[:8],16)%16
    ok=list(range(0,j))+list(range(j+8,32))
    assert np.array_equal(out[i,ok],r[ok])
    for k in range(8):
        wt=(k+1)/9
        assert np.max(np.abs(out[i,j+k]-((1-wt)*r[j-1]+wt*r[j+8])))<1e-6
# Independent check of admissibility via direct enumeration over small unique scores.
for x0,y0 in product(range(2),range(2)):
    y=np.zeros(200,int);p=np.zeros(200,int);p[0:3+x0+y0]=1;s=np.linspace(0,1,200)
    rr=[(s,p,y),(s,p,y)]
    take=[]
    for c in s:
        chosen=s>=c;n=int(chosen.sum());g=int((chosen&(p==y)).sum())
        if n>=100 and 100*g>=98*n:take.append((2*g,-2*n,c))
    assert optimum(rr)==max(take)[-1]
with tempfile.TemporaryDirectory() as tmp:
    t=Path(tmp)/'input.json'
    t.write_text(json.dumps([[0]*13]*4))
    p=subprocess.run([sys.executable,'-B',str(ROOT/'stb_arabic_experimental.py'),'infer',str(t)],capture_output=True,check=True)
    assert json.loads(p.stdout)=={'status':'held_empty','digit':None}
    t.write_text(json.dumps([[1]*12]*4))
    bad=subprocess.run([sys.executable,'-B',str(ROOT/'stb_arabic_experimental.py'),'infer',str(t)],capture_output=True)
    assert bad.returncode and not bad.stdout and b'13 finite bounded' in bad.stderr
r=json.loads((ROOT/'audio-evaluation.json').read_text())
assert r['source_archive_sha256']==SOURCE and not r['inherited_weights_used']
assert r['official_clean_comparison']['samples']==2175
print('1024 gap interpolation checks, 4 independent threshold cases, 2 extracted CLI boundary cases and published-evidence checks')
