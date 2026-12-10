import argparse,json,hashlib,subprocess,sys,os,time
from pathlib import Path
import numpy as np
BASE=Path('/data/user/hfan870/icme27_llm')
def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','smoke','run','worker','report']);p.add_argument('--root',type=Path,required=True);p.add_argument('--worker',type=int,default=0);a=p.parse_args();root=a.root
 from sensorllm_audit.tstm.classical_readouts import sha256,atomic_json
 from sensorllm_audit.experiments.layerprobe4_20261130.head3 import worker,run_head_fit
 from types import SimpleNamespace
 if a.phase=='prepare':
  old=json.loads((BASE/'frozen10_20261130/experiment_lp.json').read_text());m=dict(old)
  m['datasets']=['berd'];m['jobs']=[];m['layer_features']={};m['layers']={'berd':{'layers_resolved':{f'L{l}':l for l in [24,27,32,36]}}}
  m['caches']={'berd':old['caches']['berd']};m['features']={k:v for k,v in old['features'].items() if k.startswith('berd_')}
  for v in m['features'].values():assert sha256(v['path'])==v['sha256']
  with np.load(m['caches']['berd']['path'],allow_pickle=False) as oldcache:
   for l in [24,27,32,36]:
    f=BASE/f'berd_fourlayer_fullfit_20261205/L{l}_cache.npz'
    with np.load(f,allow_pickle=False) as z:
     for s in ['train','val','test']:
      assert np.array_equal(z[s+'_clip_ids'],oldcache[s+'_clip_ids']) and np.array_equal(z[s+'_labels'],oldcache[s+'_labels'])
    m['layer_features'][f'berd_qwen_L{l}.npz']={'path':str(f),'sha256':sha256(f)}
    for bone in m['bones']:
     for seed in range(42,52):m['jobs'].append(dict(id=f'berd_{bone}_L{l}_s{seed}',dataset='berd',bone=bone,layer=f'L{l}',seed=seed,arm='layer_head',config=None))
  m['protocol']='BERD only; original frozen bone/CNN inputs; four new full-clip Qwen layers; original fusion head,60epochs,10pairedseeds; selection only VAL seeds42-44 averaged equally over three bones.'
  m.pop('manifest_sha256',None);m['manifest_sha256']=hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest();atomic_json(root/'manifest.json',m);print('PREPARED',len(m['jobs']),flush=True);return
 m=json.loads((root/'manifest.json').read_text())
 if a.phase=='smoke':
  import torch
  torch.set_num_threads(1)
  args=SimpleNamespace(output=root/'smoke',worker=0,smoke=True);args.output.mkdir(exist_ok=True)
  for l in ['L24','L27','L32','L36']:
   job=next(j for j in m['jobs'] if j['layer']==l);run_head_fit(args,m,job,'cuda:0')
   j=json.loads((args.output/job['id']/'result.json').read_text());assert j['smoke'] and all(v>0 for v in j['gradient_proof'].values())
  atomic_json(root/'smoke_pass.json',dict(passed=True,layers=4));return
 if a.phase=='worker':
  args=SimpleNamespace(output=root/'runs',worker=a.worker,workers=12,device='cuda:0',cpu_threads=1,smoke=False)
  worker(args,m);return
 if a.phase=='run':
  assert json.loads((root/'smoke_pass.json').read_text())['passed'];(root/'runs').mkdir(exist_ok=True);cpus=sorted(os.sched_getaffinity(0));children=[];logs=[]
  for i in range(12):
   f=(root/f'worker{i}.log').open('a');logs.append(f)
   children.append(subprocess.Popen(['taskset','-c',str(cpus[i%len(cpus)]),sys.executable,'-u',__file__,'worker','--root',str(root),'--worker',str(i)],stdout=f,stderr=subprocess.STDOUT))
  codes=[p.wait() for p in children]
  for f in logs:f.close()
  atomic_json(root/'exit_codes.json',codes);assert not any(codes),codes
 if a.phase in ['run','report']:
  rows=[json.loads(f.read_text()) for f in (root/'runs').glob('*/result.json')];rows=[r for r in rows if r.get('complete')]
  selection={l:float(np.mean([r['val_selected_validation']['macro_f1'] for r in rows if r['job']['layer']==l and r['job']['seed'] in [42,43,44]])) for l in ['L24','L27','L32','L36']}
  groups={}
  for bone in m['bones']:
   for l in selection:
    rs=[r for r in rows if r['job']['bone']==bone and r['job']['layer']==l];v=[r['val_selected_test']['macro_f1'] for r in rs]
    groups[bone+'/'+l]=dict(n=len(rs),mean_test=float(np.mean(v)),std_test=float(np.std(v,ddof=1)))
  atomic_json(root/'summary.json',dict(completed=len(rows),expected=120,selection_VAL_seeds42_44=selection,selected_layer=max(selection,key=selection.get),groups=groups));assert len(rows)==120
if __name__=='__main__':main()
