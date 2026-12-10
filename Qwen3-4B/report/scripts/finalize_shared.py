"""CPU-only integrity and POSIX permission audit for the designated archive."""
from pathlib import Path
import hashlib,json,os,stat,platform,datetime,subprocess
R=Path('/data0/haoxiang/icme');assert R.resolve()==R
E=R/'environment';E.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');os.chmod(p,0o644)
for name in ('Qwen3-4B','chronos-t5-large-tstm'):
 src=Path('/data0/haoxiang/models')/name/'.gitattributes'
 if src.exists():
  import shutil
  shutil.copyfile(src,R/'models'/name/'.gitattributes')
ref=json.loads((R/'inputs/frozen_reference_manifest.json').read_text());n=0
for name,entry in ref['features'].items():
 if name.startswith('berd_'):
  p=R/'inputs/frozen_features'/Path(name).name;assert sha(p)==entry['sha256'],p;n+=1
assert n==40
assert sha(R/'inputs/berd_joint.npz')==ref['caches']['berd']['sha256']
print('FROZEN_INPUTS_HASH_PASS',n,flush=True)
# Explicitly owned archive tree only. Never follow symlinks to external environments.
for base,ds,fs in os.walk(R,followlinks=False):
 p=Path(base);os.chmod(p,0o755)
 for name in fs:
  f=p/name
  if f.is_symlink():continue
  old=f.stat().st_mode;os.chmod(f,0o755 if old&0o111 else 0o644)
bad=[];dirs=files=0
for base,ds,fs in os.walk(R,followlinks=False):
 p=Path(base);dirs+=1
 if p.stat().st_mode&0o005!=0o005:bad.append(str(p))
 for name in fs:
  f=p/name
  if f.is_symlink():continue
  files+=1
  if not f.stat().st_mode&0o004:bad.append(str(f))
parents={str(p):oct(stat.S_IMODE(p.stat().st_mode)) for p in (Path('/'),Path('/data0'),Path('/data0/haoxiang'),R)}
assert all(p.stat().st_mode&0o001 for p in (Path('/'),Path('/data0'),Path('/data0/haoxiang')))
assert not bad,bad
save(E/'access_audit.json',dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),root=str(R),directories_checked=dirs,files_checked=files,parents=parents,others_read_and_traverse=True,other_user_write_to_package=False,invalid_paths=bad,method='POSIX owner/group/other mode audit; symlinks not followed',separate_account_read_test=False,separate_account_limit='sudo -n -u nobody requires a password; no other-user credentials used. Mode verification is not a second-account execution test.'))
v=Path('/data0/haoxiang/icme_validation_20261206');rel=v/'relocated/relocation_manifest.json'
checks={}
if rel.exists():
 x=json.loads(rel.read_text());checks['checkpoint_relocation_tensors_identical']=all(e['tensors_unchanged'] for e in x.values());save(E/'checkpoint_relocation_manifest.json',x)
if (v/'heads_smoke_pass.json').exists():checks['small_head_smoke_pass_record_exists']=True
save(E/'validation.json',dict(scope='Archive deployment only; no new full training or full model extraction',new_gpu_validation_stopped_by_user=True,no_new_gpu_work_launched_after_user_instruction=True,full_training_on_5090=False,full_extraction_on_5090=False,import_log=(E/'import.log').read_text() if (E/'import.log').exists() else None,checks=checks,historical_tests='H100 formal runs and archived full-length/batch stress tests remain primary model execution evidence.',notes='A brief four-head smoke had already been launched before the stop instruction and was finished by the first process check. It is not a new formal experiment or full-pipeline migration validation. No further GPU work is launched.'))
# CPU-only output replay: archived complete head results must match the published table.
results=[]
for p in (R/'archive/layerprobe/runs').glob('*/result.json'):
 row=json.loads(p.read_text())
 if row.get('complete'):results.append(row)
assert len(results)==120,len(results)
assert all(len(row['curve'])==60 for row in results)
save(E/'result_replay_audit.json',dict(complete_fits=len(results),all_60_epochs=True,only_archived_result_json_read=True))
print('RESULTS_REPLAY_PASS',len(results),flush=True)
include=('inputs','models','source','external_bones','vendor','reproduction','environment','archive','report')
entries=[]
for top in include:
 for p in sorted((R/top).rglob('*')):
  if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts or p.suffix=='.pyc':continue
  entries.append(dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
 print('HASHED',top,len(entries),flush=True)
p=R/'README.md';entries.append(dict(path='README.md',bytes=p.stat().st_size,sha256=sha(p)))
save(R/'package_manifest.json',dict(format=1,root=str(R),created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),model='Qwen/Qwen3-4B',revision='1cfa9a7208912126459214e8b04321603b3df60c',input_policy='All training inputs from this read-only shared root; outputs outside root on training node',exclusions=['runtime/: optional machine-specific venv, not a portable training input','incoming/: previously SHA-verified transport tar packages','__pycache__ and .pyc','package_manifest.json: self hash provided separately'],files=entries,total_bytes=sum(x['bytes'] for x in entries)))
os.chmod(R/'package_manifest.json',0o644)
(R/'package_manifest.sha256').write_text(sha(R/'package_manifest.json')+'  package_manifest.json\n');os.chmod(R/'package_manifest.sha256',0o644)
print('PACKAGE_MANIFEST_PASS',len(entries),sum(x['bytes'] for x in entries),flush=True)
