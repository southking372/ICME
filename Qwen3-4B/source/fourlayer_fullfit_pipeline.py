import argparse,json,hashlib,subprocess,sys,copy
from pathlib import Path
import numpy as np
LAYERS=[24,27,32,36]
BASE=Path('/data/user/hfan870/icme27_llm')
OLD=BASE/'joint_concat16_fresh_20261129'
def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['extract','derive','smoke','fits']);p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();root=a.root
 from sensorllm_audit.tstm.classical_readouts import sha256,atomic_json
 if a.phase=='extract':
  import torch
  from sensorllm_audit.tstm.data import load_bundle,classification_windows,CLASSES
  from sensorllm_audit.tstm.model import load_language_model,ChronosEncoder,SensorLLM
  from sensorllm_audit.tstm.train import bundle_signature,metrics
  cp=BASE/'berd_qwen3_4b_stage2_fullclip_20261205/runs/1002732_classify/adapter.pt'
  saved=torch.load(cp,map_location='cpu',weights_only=False);r=saved['recipe'];assert saved['epoch']==9 and not saved['smoke_only']
  meta,clips=load_bundle(r['data']);clips=[c for c in clips if c['dataset']=='berd'];assert bundle_signature(meta,clips)==r['signature']
  backbone,head,tok=load_language_model(r['llm'],'cuda:0',torch.bfloat16,'auto','sdpa');assert backbone.config.num_hidden_layers==36
  model=SensorLLM(backbone,head,tok,ChronosEncoder(r['chronos'],'cuda:0',torch.bfloat16),meta['channels'],max_length=8192)
  model.load_adapter(saved['adapter']);model.set_stage('classify');model.requires_grad_(False);model.eval();arrays={};checks={}
  for split in ['train','val','test']:
   cs=[c for c in clips if c['split']==split];rows=classification_windows(cs,50,50);assert len(rows)==len(cs)
   if a.smoke:rows=rows[:8]
   for row in rows:row['classes']=CLASSES
   collected={l:[] for l in LAYERS}
   with torch.no_grad():
    for start in range(0,len(rows),2):
     batch=rows[start:start+2];h=model(batch,hidden_layers=LAYERS)
     for l in LAYERS:assert h[l].shape==(len(batch),2560) and torch.isfinite(h[l]).all();collected[l].append(h[l].numpy())
     if start==0:
      direct=model(batch).float().cpu();cached=model.classifier(h[36].to(model.device,model.classifier.weight.dtype)).float().cpu();assert torch.allclose(direct,cached,atol=.02,rtol=.01)
     if start%200==0:print('EXTRACT',split,start,len(rows),flush=True)
   for l in LAYERS:arrays[f'{split}_L{l}']=np.concatenate(collected[l])
   arrays[split+'_clip_ids']=np.array([x['clip_id'] for x in rows]);arrays[split+'_labels']=np.array([x['label'] for x in rows])
   if split=='val':
    with torch.no_grad():prob=model.classifier(torch.tensor(arrays['val_L36'],device=model.device,dtype=model.classifier.weight.dtype)).float().softmax(1).cpu().numpy()
    checks=metrics(arrays['val_labels'],prob)
    if not a.smoke:
     expected=json.loads(cp.with_name('results.json').read_text())['selected_validation']
     for k in ['accuracy','macro_f1']:assert abs(checks[k]-expected[k])<1e-6,(checks,expected)
  dest=root/('smoke_layers.npz' if a.smoke else 'layers.npz');np.savez(dest,**arrays)
  atomic_json(dest.with_suffix('.json'),dict(layers=LAYERS,checkpoint=str(cp),checkpoint_sha256=sha256(cp),epoch=9,one_clip_one_input=True,window_points=50,stride=50,max_length=8192,smoke=a.smoke,validation=checks,sha256=sha256(dest)))
  print('EXTRACTION_PASS',str(dest),flush=True);return
 if a.phase=='derive':
  from sklearn.preprocessing import StandardScaler
  from sensorllm_audit.tstm.joint_train import new_manifest,make_jobs
  oldmeta=json.loads((OLD/'experiment.json').read_text());assert sha256(oldmeta['caches']['berd']['path'])==oldmeta['caches']['berd']['sha256']
  with np.load(oldmeta['caches']['berd']['path'],allow_pickle=False) as z:original={k:np.array(z[k]) for k in z.files}
  with np.load(root/'layers.npz',allow_pickle=False) as z:layers={k:np.array(z[k]) for k in z.files}
  for s in ['train','val','test']:
   assert np.array_equal(original[s+'_clip_ids'],layers[s+'_clip_ids']) and np.array_equal(original[s+'_labels'],layers[s+'_labels'])
  plans=[]
  for key in ['baseline']+['L'+str(l) for l in LAYERS]:
   arrays={k:v.copy() for k,v in original.items()}
   if key!='baseline':
    scaler=StandardScaler().fit(layers['train_'+key]);train=scaler.transform(layers['train_'+key]);second=StandardScaler().fit(train)
    for s in ['train','val','test']:arrays[s+'_qwen_mean']=second.transform(scaler.transform(layers[s+'_'+key])).astype(np.float32)
   cache=root/(key+'_cache.npz');np.savez(cache,**arrays)
   manifest=new_manifest({'berd':cache},Path(oldmeta['bone_root']))
   manifest['jobs']=[j for j in make_jobs() if j['dataset']=='berd' and ((j['arm']!='skeleton_cnn_qwen') if key=='baseline' else (j['arm']=='skeleton_cnn_qwen'))]
   manifest['feature_layer']=key;assert len(manifest['jobs'])==(195 if key=='baseline' else 180)
   file=root/(key+'_manifest.json');atomic_json(file,manifest);plans.append(str(file))
   smoke_arrays={k:(v[:64] if k.startswith('train_') else v[:32]) for k,v in arrays.items()};scache=root/(key+'_smoke_cache.npz');np.savez(scache,**smoke_arrays)
   sm=copy.deepcopy(manifest);sm['caches']['berd']={'path':str(scache),'sha256':sha256(scache)}
   sm['jobs']=[j for j in sm['jobs'] if j['seed']==42 and (j['config'] is None or j['config']['name']=='orig')]
   atomic_json(root/(key+'_smoke_manifest.json'),sm)
  atomic_json(root/'fit_plan.json',dict(manifests=plans,total_fits=915,epochs=60,seeds=list(range(42,47)),layers=LAYERS,selection='VAL only; historical TEST peaks diagnostic'))
  print('DERIVE_PASS 915 fits',flush=True);return
 if a.phase=='smoke':
  from sensorllm_audit.tstm.joint_train import worker
  from types import SimpleNamespace
  proof=[]
  for key in ['baseline']+['L'+str(l) for l in LAYERS]:
   m=json.loads((root/(key+'_smoke_manifest.json')).read_text())
   for index in range(len(m['jobs'])):
    args=SimpleNamespace(output=root/'fit_smoke'/key,worker=index,workers=len(m['jobs']),device='cuda:0',cpu_threads=2,min_free_mib=3000,smoke=True,max_jobs=1)
    # worker sets interop threads once; separate processes are required.
    cmd=[sys.executable,'-m','sensorllm_audit.tstm.joint_train','--manifest',str(root/(key+'_smoke_manifest.json')),'--output',str(args.output),'--worker',str(index),'--workers',str(len(m['jobs'])),'--device','cuda:0','--cpu-threads','2','--min-free-mib','3000','--smoke']
    subprocess.run(cmd,check=True)
    f=args.output/m['jobs'][index]['id']/'result.json';j=json.loads(f.read_text());assert j['smoke'] and not j['complete'] and all(v>0 for v in j['gradient_proof'].values());proof.append(str(f))
  atomic_json(root/'fit_smoke_pass.json',dict(passed=True,cases=len(proof),results=proof));print('FIT_SMOKE_PASS',len(proof),flush=True);return
 if a.phase=='fits':
  assert json.loads((root/'fit_smoke_pass.json').read_text())['passed']
  for key in ['baseline']+['L'+str(l) for l in LAYERS]:
   subprocess.run([sys.executable,'-u','-m','sensorllm_audit.tstm.joint_hpc_launch','--manifest',str(root/(key+'_manifest.json')),'--output',str(root/'fits'/key),'--workers','12'],check=True)
  atomic_json(root/'all_fits_complete.json',dict(complete=True,total=915))
if __name__=='__main__':main()
