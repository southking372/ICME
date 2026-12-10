#!/usr/bin/env python3
"""Portable Qwen3-4B reproduction. No raw-data processing or network access."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
LAYERS=(24,27,32,36)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,default=str)+'\n')
def setup(a):
 a.root=a.root.resolve();a.workdir=a.workdir.resolve()
 if a.workdir==a.root or a.workdir.is_relative_to(a.root):raise ValueError('Workdir must be outside shared read-only root')
 a.workdir.mkdir(parents=True,exist_ok=True)
 sys.path[:0]=[str(a.root/'source'),str(a.root/'vendor')]
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
 os.environ['PYTHONPATH']=os.pathsep.join([str(a.root/'source'),str(a.root/'vendor'),os.environ.get('PYTHONPATH','')])
 os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
def tensor_hashes(obj,prefix=''):
 import torch
 out={}
 if isinstance(obj,torch.Tensor):
  v=obj.detach().cpu().contiguous();out[prefix]=dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
 elif isinstance(obj,dict):
  for k,v in obj.items():out.update(tensor_hashes(v,prefix+'/'+str(k)))
 elif isinstance(obj,(tuple,list)):
  for k,v in enumerate(obj):out.update(tensor_hashes(v,prefix+'/'+str(k)))
 return out
def relocate(a):
 import torch
 dest=a.workdir/'relocated';dest.mkdir(exist_ok=True)
 mapping={}
 for stage in ('stage1','stage2'):
  source=a.root/'archive'/stage/'adapter.pt';target=dest/stage/'adapter.pt';target.parent.mkdir(exist_ok=True)
  cp=torch.load(source,map_location='cpu',weights_only=False);before=tensor_hashes(cp)
  assert cp['stage']==('align' if stage=='stage1' else 'classify') and cp.get('smoke_only') is False
  original=dict(cp['recipe']);r=cp['recipe'];r.update(data=str(a.root/'inputs/bundle'),llm=str(a.root/'models/Qwen3-4B'),chronos=str(a.root/'models/chronos-t5-large-tstm'),output=str(target.parent))
  if r.get('alignment_qa_cache'):r['alignment_qa_cache']=str(a.root/'inputs/qa_cache_200k')
  if r.get('alignment'):r['alignment']=str(dest/'stage1/adapter.pt')
  torch.save(cp,target);loaded=torch.load(target,map_location='cpu',weights_only=False);assert tensor_hashes(loaded)==before
  ref=a.root/'archive'/stage/'results.json'
  if ref.exists():
   result=json.loads(ref.read_text());result['recipe']=r;save(target.with_name('results.json'),result)
  mapping[stage]=dict(source=str(source),source_sha256=sha(source),target=str(target),target_sha256=sha(target),original_recipe=original,relocated_recipe=r,tensor_hashes=before,tensors_unchanged=True)
 save(dest/'relocation_manifest.json',mapping);return dest

def train(a,stage):
 base=a.root;w=a.workdir
 cmd=[sys.executable,'-u','-m','sensorllm_audit.tstm.train','--mode','align' if stage==1 else 'classify','--dataset','berd','--data',str(base/'inputs/bundle'),'--llm',str(base/'models/Qwen3-4B'),'--llm-kind','auto','--chronos',str(base/'models/chronos-t5-large-tstm'),'--batch-size','8','--grad-accum','4','--lr','.002','--weight-decay','0','--warmup-ratio','.03','--max-grad-norm','1','--seed','42','--defer-test','--device',a.device]
 if stage==1:
  cmd+=['--qa-types','both','--align-val-metric','task_macro_loss','--align-sensor-check','64','--max-length','4096','--checkpointing' if a.memory_safe else '--no-checkpointing','--epochs','1' if a.smoke else '8','--early-stop-patience','3','--shuffle-buffer','200000']
  if not a.smoke:cmd+=['--alignment-qa-cache',str(base/'inputs/qa_cache_200k')]
 else:
  align=relocate(a)/'stage1/adapter.pt' if a.route=='archive' else w/'stage1/adapter.pt'
  cmd+=['--alignment',str(align),'--window-points','50','--stride','50','--max-length','8192','--checkpointing','--epochs','1' if a.smoke else '10','--early-stop-patience','3','--shuffle-buffer','3080']
 if a.smoke:cmd+=['--limit-clips','2']
 cmd+=['--output',str(w/(f'stage{stage}_smoke' if a.smoke else f'stage{stage}'))]
 save(w/f'command_stage{stage}{"_smoke" if a.smoke else ""}.json',cmd);subprocess.run(cmd,check=True)

def prepare(a):
 import numpy as np
 from sklearn.preprocessing import StandardScaler
 from sensorllm_audit.tstm.classical_readouts import sha256
 ref=json.loads((a.root/'inputs/frozen_reference_manifest.json').read_text());m=dict(ref);m['datasets']=['berd'];m['jobs']=[];m['features']={};m['layer_features']={}
 for name,old in ref['features'].items():
  if not name.startswith('berd_'):continue
  p=a.root/'inputs/frozen_features'/Path(name).name
  assert sha(p)==old['sha256'],p
  m['features'][name]=dict(path=str(p),sha256=sha(p))
 assert len(m['features'])==40
 joint=a.root/'inputs/berd_joint.npz';assert sha(joint)==ref['caches']['berd']['sha256']
 m['caches']={'berd':dict(path=str(joint),sha256=sha(joint))}
 source=a.root/'archive/layers.npz' if a.route=='archive' else a.workdir/'extracted/layers.npz'
 cache_dir=a.workdir/'qwen_features';cache_dir.mkdir(exist_ok=True)
 with np.load(source,allow_pickle=False) as z,np.load(joint,allow_pickle=False) as identity:
  for split in ('train','val','test'):
   assert np.array_equal(z[split+'_clip_ids'],identity[split+'_clip_ids']) and np.array_equal(z[split+'_labels'],identity[split+'_labels'])
  for layer in LAYERS:
   first=StandardScaler().fit(z[f'train_L{layer}']);second=StandardScaler().fit(first.transform(z[f'train_L{layer}']));arrays={}
   for split in ('train','val','test'):
    x=second.transform(first.transform(z[f'{split}_L{layer}'])).astype(np.float32);assert np.isfinite(x).all() and x.shape[1]==2560
    arrays[split+'_qwen_mean']=x
   p=cache_dir/f'berd_qwen_L{layer}.npz';np.savez(p,**arrays);m['layer_features'][p.name]=dict(path=str(p),sha256=sha(p))
   for bone in m['bones']:
    for seed in range(42,52):m['jobs'].append(dict(id=f'berd_{bone}_L{layer}_s{seed}',arm='layer_head',dataset='berd',bone=bone,layer=f'L{layer}',seed=seed,config=None))
 m['layers']={'berd':{'layers_resolved':{f'L{l}':l for l in LAYERS}}};m['protocol']='Qwen3-4B BERD frozen-branch four-layer probe; 120 fits; VAL seeds42-44 selection; no TEST-based layer selection'
 m['portable_source_hashes']={str(p.relative_to(a.root)):sha(p) for p in [a.root/'source/sensorllm_audit/experiments/layerprobe4_20261130/head3.py',a.root/'source/sensorllm_audit/experiments/layerprobe4_20261130/configs.py']}
 m['layer_source']=dict(path=str(source),sha256=sha(source));m.pop('manifest_sha256',None);m['manifest_sha256']=hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest();save(a.workdir/'head_manifest.json',m)

def check_manifest(a):
 m=json.loads((a.workdir/'head_manifest.json').read_text());v=dict(m);expected=v.pop('manifest_sha256');assert hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()==expected
 for rel,h in m['portable_source_hashes'].items():assert sha(a.root/rel)==h
 return m

def report(a):
 import numpy as np
 rows=[json.loads(f.read_text()) for f in (a.workdir/'heads').glob('*/result.json')];rows=[r for r in rows if r.get('complete')];assert len(rows)==120
 m=check_manifest(a);assert {r['job']['id'] for r in rows}=={j['id'] for j in m['jobs']}
 selection={f'L{l}':float(np.mean([r['val_selected_validation']['macro_f1'] for r in rows if r['job']['layer']==f'L{l}' and r['job']['seed'] in (42,43,44)])) for l in LAYERS};groups={}
 for bone in m['bones']:
  for layer in selection:
   rr=[r for r in rows if r['job']['bone']==bone and r['job']['layer']==layer];assert len(rr)==10
   values=[r['val_selected_test']['macro_f1'] for r in rr];groups[bone+'/'+layer]=dict(n=10,mean_test=float(np.mean(values)),std_test=float(np.std(values,ddof=1)),best_test=float(max(values)))
 save(a.workdir/'summary.json',dict(completed=120,selected_layer=max(selection,key=selection.get),selection_VAL_seeds42_44=selection,groups=groups))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['verify','relocate-checkpoints','stage1','stage2','extract','prepare-heads','smoke-heads','heads','heads-worker','report']);p.add_argument('--root',type=Path,default=Path('/data0/haoxiang/icme'));p.add_argument('--workdir',type=Path,required=True);p.add_argument('--route',choices=['archive','retrain'],default='archive');p.add_argument('--smoke',action='store_true');p.add_argument('--memory-safe',action='store_true',help='Stage1 only: enable nonreentrant gradient checkpointing; retain batch8 x accum4; optional unvalidated memory adaptation');p.add_argument('--device',default='cuda:0');p.add_argument('--devices',default='0');p.add_argument('--workers',type=int,default=12);p.add_argument('--worker',type=int,default=0);a=p.parse_args();setup(a)
 if a.command=='verify':
  j=json.loads((a.root/'package_manifest.json').read_text());files=j['files']
  if isinstance(files,dict):files=[dict(path=k,**v) if isinstance(v,dict) else dict(path=k,sha256=v) for k,v in files.items()]
  for r in files:
   f=(a.root/r['path']).resolve();assert f.is_relative_to(a.root) and f.is_file();assert sha(f)==r['sha256'],f
  save(a.workdir/'verification.json',dict(passed=True,files=len(files)));print('VERIFY_PASS',len(files));return
 if a.command=='relocate-checkpoints':relocate(a);return
 if a.command in ('stage1','stage2'):train(a,int(a.command[-1]));return
 if a.command=='extract':
  cp=relocate(a)/'stage2/adapter.pt' if a.route=='archive' else a.workdir/'stage2/adapter.pt'
  dest=a.workdir/('extracted_smoke' if a.smoke else 'extracted')
  cmd=[sys.executable,'-u',str(a.root/'source/qwen4b_extract.py'),'extract','--root',str(dest),'--checkpoint',str(cp)]
  if a.smoke:cmd+=['--smoke']
  subprocess.run(cmd,check=True);return
 if a.command=='prepare-heads':prepare(a);return
 if a.command=='report':report(a);return
 from types import SimpleNamespace
 from sensorllm_audit.experiments.layerprobe4_20261130.head3 import worker,run_head_fit
 m=check_manifest(a)
 if a.command=='smoke-heads':
  import torch
  torch.set_num_threads(1);args=SimpleNamespace(output=a.workdir/'heads_smoke',worker=0,smoke=True);args.output.mkdir(exist_ok=True)
  for l in LAYERS:
   job=next(j for j in m['jobs'] if j['layer']==f'L{l}');run_head_fit(args,m,job,a.device)
   result=json.loads((args.output/job['id']/'result.json').read_text());assert result['smoke'] and all(v>0 for v in result['gradient_proof'].values())
  save(a.workdir/'heads_smoke_pass.json',dict(passed=True));return
 if a.command=='heads-worker':
  args=SimpleNamespace(output=a.workdir/'heads',worker=a.worker,workers=a.workers,device=a.device,cpu_threads=1,smoke=False);args.output.mkdir(exist_ok=True);worker(args,m);return
 assert json.loads((a.workdir/'heads_smoke_pass.json').read_text())['passed']
 devices=a.devices.split(',');children=[];logs=[]
 for i in range(a.workers):
  log=(a.workdir/f'head_worker_{i}.log').open('a');logs.append(log);env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=devices[i%len(devices)]
  cmd=[sys.executable,'-u',__file__,'heads-worker','--root',str(a.root),'--workdir',str(a.workdir),'--workers',str(a.workers),'--worker',str(i),'--device','cuda:0']
  children.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
 codes=[c.wait() for c in children]
 for log in logs:log.close()
 save(a.workdir/'head_exit_codes.json',codes);assert not any(codes),codes;report(a)
if __name__=='__main__':main()


