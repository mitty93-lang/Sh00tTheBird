"""Check canonical research receipts and an optional append-only base revision."""
import argparse,hashlib,json,re,subprocess
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCHEMA='sh00tthebird.cycle-index.v1'
RECEIPT='sh00tthebird.cycle-receipt.v1'
ID=re.compile(r'STB-FM-[0-9]{4}-[0-9]{8}T[0-9]{6}Z')
HEX=re.compile(r'[0-9a-f]{64}')
LINKS=('catalogue/manifest-v0.1.0.json','publication/index.json','project/continuation.json')
CORRECTION_RECEIPT = '82e4ee5ea9fdeb150815e5c7a53b416c315d9b5d0d02af0c3d4f3f414591c020'
CORRECTION_PATH = 'research/corrections/STB-FM-0006-20261217T185321Z.json'
CORRECTION_SHA = 'f4f897e9881a9fe0c62ac40866bf2dec8ae64277a01dfe79f6be1621d7b3535c'
CORRECTION_EVIDENCE_SHA = 'ea77f96d9b17f5199122b4d7d0e94ad95c1aeb0466f7a209eb8cdf6c7b1c3dae'
CORRECTION_EVIDENCE_PATH = 'research/analyses/stb-fm-0006-fixed-policy-20261217/RESULT.json'
CORRECTION_INPUT = 'research/artifacts/stb-fm-0006-letter-balanced-20261217/letter-balanced-results.json'
CORRECTION_INPUT_SHA = 'e3ec89b5d291d79bd40481b438fbf481b17f1879db286f42f28b4204c10874b4'
def read(rev,path):
    return (ROOT/path).read_bytes() if not rev else subprocess.check_output(['git','show',rev+':'+path],cwd=ROOT,stderr=subprocess.DEVNULL)
def need(ok,label):
    if not ok:raise ValueError(label)
def clean(b):
    text=b.decode()
    need(not re.search(r'(?:libfile_|/tmp/|/workspace/|api[_-]?key|bearer\s|files.oaiusercontent)',text,re.I),'private data marker')
def normalize_exact_receipt(path, raw, data):
    if path != 'research/cycles/STB-FM-0006-20261217T185321Z.json':
        return data
    need(hashlib.sha256(raw).hexdigest() == CORRECTION_RECEIPT, 'correction original differs')
    amendment = read(None, CORRECTION_PATH)
    need(hashlib.sha256(amendment).hexdigest() == CORRECTION_SHA, 'correction sidecar differs')
    clean(amendment)
    note = json.loads(amendment)
    need(note['original_path'] == path and note['original_sha256'] == CORRECTION_RECEIPT, 'correction identity mismatch')
    need(hashlib.sha256(read(None, CORRECTION_EVIDENCE_PATH)).hexdigest() == CORRECTION_EVIDENCE_SHA and
         hashlib.sha256(read(None, CORRECTION_INPUT)).hexdigest() == CORRECTION_INPUT_SHA, 'correction evidence differs')
    need(data['evidence_level'] == 'verified_public_aggregate_analysis' and
         all(k not in data for k in ('public_model_download','checkpoint_content_sha256','evidence_report_sha256')),
         'correction must only normalize exact legacy fields')
    return data | note['normalized_fields']
def verify(old=None):
    data=read(None,'research/index.json')
    clean(data); idx=json.loads(data)
    need(idx['schema']==SCHEMA,'bad index schema')
    cycles=idx['cycles'];by={}
    need(len(cycles)>0 and idx['cycle_count']==len(cycles) and idx['latest']==cycles[-1],'wrong count/latest')
    previous=''
    for r in cycles:
        name=r['cycle_id']; p=r['path']
        need(ID.fullmatch(name) and p=='research/cycles/'+name+'.json','bad receipt identifier/path')
        need(name not in by and HEX.fullmatch(r['sha256']),'duplicate ID or invalid SHA')
        b=read(None,p); clean(b); d=json.loads(b)
        need(hashlib.sha256(b).hexdigest()==r['sha256'] and d['schema']==RECEIPT,'bad fingerprint or schema')
        d=normalize_exact_receipt(p,b,d)
        ts=r['scheduled_for_utc']; date=datetime.strptime(ts,'%Y-%m-%dT%H:%M:%SZ')
        need(name==d['objective_id']+'-'+date.strftime('%Y%m%dT%H%M%SZ'),'slot/identifier mismatch')
        need(ts>previous and all(r[k]==d[k] for k in ('cycle_id','title','state','scheduled_for_utc')),'index mismatch')
        need(d['state']=='research_evidence_only' and d['whole_model_release'] is False and d['frontier_claim'] is False and
             d['default_changed'] is False and d['public_model_download'] is None,'unqualified research assertion')
        need(d['evidence_level'] in ('local_verified_checkpoint','measured_result_no_available_archive'),'invalid evidence state')
        for k in ('checkpoint_content_sha256','evidence_report_sha256'):
            need(d[k] is None or HEX.fullmatch(d[k]),'bad source evidence checksum')
        if d['evidence_level']=='local_verified_checkpoint':need(d['checkpoint_content_sha256'] is not None,'absent checkpoint fingerprint')
        previous=ts;by[name]=r
    need({p.name for p in (ROOT/'research/cycles').glob('*.json')}=={Path(r['path']).name for r in cycles},'missing/orphan receipt')
    for f in LINKS:
        d=json.loads(read(None,f));need(d['research_cycle_index']=='research/index.json','bad discovery pointer')
    for f in ('README.md','llms.txt'):
        need(b'research/index.json' in read(None,f),'missing reader navigation')
    for artifact in idx.get('public_source_artifacts',[]):
        import zipfile,io
        ap=artifact['path']; mp=artifact['manifest_path']
        need(ap.startswith('research/artifacts/') and ap.endswith('.zip') and '..' not in ap,'invalid artifact path')
        need(mp==ap[:-4]+'/SHA256SUMS' and artifact['related_cycle_id'] in by and not artifact['whole_model_release']
             and not artifact['contains_source_data'] and not artifact['contains_weights'],'wrong artifact scope or path')
        binary=read(None,ap); manifest=read(None,mp)
        need(len(binary)==artifact['size_bytes'] and hashlib.sha256(binary).hexdigest()==artifact['sha256']
             and hashlib.sha256(manifest).hexdigest()==artifact['manifest_sha256'],'artifact fingerprint mismatch')
        with zipfile.ZipFile(io.BytesIO(binary)) as z:
            record={}
            for line in manifest.decode().splitlines():
                digest,leaf=line.split('  ',1)
                need(re.fullmatch(r'[A-Za-z0-9_.-]+',leaf) and not leaf.endswith(('.npz','.pt','.wav','.csv','.mat')),'unexpected artifact asset')
                data=z.read(leaf);clean(data)
                need(data==read(None,ap[:-4]+'/'+leaf) and hashlib.sha256(data).hexdigest()==digest,'source/archive byte mismatch')
                record[leaf]=digest
            need(len(z.namelist())==1+len(record) and set(z.namelist())=={'SHA256SUMS',*record}
                 and z.read('SHA256SUMS')==manifest,'unexpected bundle membership')
    if 'historical_anchors' in idx:
        a=idx['historical_anchors']; need(a['path']=='research/archival-checkpoints.json','unexpected archive anchors path')
        b=read(None,a['path']);clean(b);hist=json.loads(b)
        need(hashlib.sha256(b).hexdigest()==a['sha256'] and a['count']==len(hist['anchors']),'historical anchors mismatch')
        if old:
            present=subprocess.run(['git','cat-file','-e',old+':'+a['path']],cwd=ROOT,capture_output=True).returncode==0
            if present:
                verified=json.loads(read(old,a['path']))['anchors']
                need(hist['anchors'][:len(verified)]==verified,'historical anchor edited')
    if old:
        try:prev=json.loads(read(old,'research/index.json'))
        except subprocess.CalledProcessError:prev={'cycles':[]}
        for a in prev.get('public_source_artifacts',[]):
            need(a in idx.get('public_source_artifacts',[]),'published source artifact record changed')
        for r in prev['cycles']:
            need(by.get(r['cycle_id'])==r,'prior row edited or removed')
            need(read(old,r['path'])==read(None,r['path']),'prior receipt changed')
        for f,k in (('catalogue/manifest-v0.1.0.json','entries'),('publication/index.json','releases')):
            before=json.loads(read(old,f))[k];after=json.loads(read(None,f))[k]
            need(before==after[:len(before)],'existing model/release records changed')
    print(f'{len(cycles)} pinned cycle receipts; latest {previous}')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--against')
    verify(p.parse_args().against)
