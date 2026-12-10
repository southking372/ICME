"""Joint concatenate-MLP search. No probability-level model fusion."""
import argparse,hashlib,itertools,json,time,random
from pathlib import Path
import numpy as np
from .classical_readouts import atomic_json,sha256
from .strong_readout_search import CONFIGS
from .bone_peak_fusion import scores

BONES=('region-aware','stgcn-official','sstgcn-2s')
ARMS=('skeleton','skeleton_cnn','skeleton_cnn_qwen')

def digest(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def make_jobs():
 jobs=[]
 for dataset,bone in itertools.product(('berd','kdae'),BONES):
  for seed in range(42,47):
   for arm in ARMS:
    for config in ([None] if arm=='skeleton' else CONFIGS):
     name=f'{dataset}_{bone}_{arm}_{config["name"] if config else "native"}_s{seed}'
     jobs.append(dict(id=name,dataset=dataset,bone=bone,arm=arm,config=config,seed=seed))
 return jobs

def new_manifest(caches,bone_root):
 from . import joint_models
 sources={p.name:sha256(p) for p in (Path(__file__),Path(joint_models.__file__),Path(__file__).with_name('joint_data.py'))}
 return dict(version=1,epochs=60,batch_size=32,amp_bfloat16=True,optimizer='AdamW',weight_decay=.01,
  max_grad_norm=1.,learning_rates=dict(backbone=.001,qwen_projection=.0003,head=.001,cnn='per original configuration'),
  bone_root=str(bone_root),external_models_sha256=sha256(Path(bone_root)/'models.py'),caches={k:dict(path=str(v),sha256=sha256(v)) for k,v in caches.items()},
  source_sha256=sources,jobs=make_jobs(),protocol='Joint training from scratch of skeleton, motion CNN, projections and concatenate-MLP. Only cached Stage2 Qwen means remain fixed. Checkpoints by VAL and TEST-peak are separate. TEST-peak/select-on-test are exploratory oracle statistics.')

def wait_memory(torch,device,minimum,status,job):
 if not str(device).startswith('cuda'):return
 while True:
  free,total=torch.cuda.mem_get_info(device)
  if free>=minimum*1024**2:return
  atomic_json(status,dict(state='WAITING_FOR_GPU_MEMORY',job=job,free_mib=free//1024**2,required_mib=minimum,time=time.time()))
  print(json.dumps(dict(state='WAITING_FOR_GPU_MEMORY',job=job,free_mib=free//1024**2)),flush=True)
  time.sleep(30)

def load_cache(path,torch):
 with np.load(path,allow_pickle=False) as a:
  result={s:{k:np.array(a[f'{s}_{k}']) for k in ('skeleton','raw','mask','qwen_mean','labels','clip_ids','subjects')} for s in ('train','val','test')}
 for s,row in result.items():
  n=len(row['labels'])
  if any(len(v)!=n for v in row.values()) or not n:raise ValueError('cache row count mismatch')
  if len(set(row['clip_ids']))!=n:raise ValueError('duplicate clip')
  for k in ('skeleton','raw','qwen_mean'):
   if not np.isfinite(row[k]).all():raise ValueError('nonfinite input')
  row['tensors']={k:torch.from_numpy(row[k]).long() if k=='labels' else torch.from_numpy(row[k]).bool() if k=='mask' else torch.from_numpy(row[k]).float() for k in ('skeleton','raw','mask','qwen_mean','labels')}
 for a,b in itertools.combinations(result,2):
  if set(result[a]['clip_ids'])&set(result[b]['clip_ids']) or set(result[a]['subjects'])&set(result[b]['subjects']):raise ValueError('split overlap')
 return result

def worker(args,manifest):
 import torch
 from threadpoolctl import threadpool_limits
 from .joint_models import build_joint
 torch.set_num_threads(args.cpu_threads);torch.set_num_interop_threads(1)
 current={p.name:sha256(p) for p in (Path(__file__),Path(__file__).with_name('joint_models.py'),Path(__file__).with_name('joint_data.py'))}
 if current!=manifest['source_sha256']:raise ValueError('archived source differs from manifest')
 if sha256(Path(manifest['bone_root'])/'models.py')!=manifest['external_models_sha256']:raise ValueError('external skeleton model source changed')
 args.output.mkdir(parents=True,exist_ok=True)
 mh=digest(manifest);status=args.output/f'worker_{args.worker}.json';loaded={};done=0
 def evaluate(model,row):
  model.eval();out=[]
  with torch.no_grad():
   for start in range(0,len(row['labels']),manifest['batch_size']):
    t=row['tensors'];batch=[t[k][start:start+manifest['batch_size']].to(args.device) for k in ('skeleton','raw','mask','qwen_mean')]
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=manifest['amp_bfloat16'] and args.device.startswith('cuda')):logits=model(*batch)
    out.append(logits.float().softmax(1).cpu().numpy())
  prob=np.concatenate(out);f,a=scores(prob.argmax(1),row['labels'])
  return prob,dict(macro_f1=float(f),accuracy=float(a))
 with threadpool_limits(limits=args.cpu_threads):
  for index,job in enumerate(manifest['jobs']):
   if index%args.workers!=args.worker:continue
   folder=args.output/job['id'];folder.mkdir(exist_ok=True);result_path=folder/'result.json'
   if result_path.exists():
    prior=json.loads(result_path.read_text())
    if prior.get('complete'):
     if prior['manifest_sha256']!=mh or sha256(folder/'trajectory.npz')!=prior['trajectory_sha256']:raise ValueError('resume provenance mismatch')
     continue
   wait_memory(torch,args.device,args.min_free_mib,status,job['id'])
   dataset=job['dataset'];entry=manifest['caches'][dataset]
   if dataset not in loaded:
    if sha256(entry['path'])!=entry['sha256']:raise ValueError('cache changed')
    loaded[dataset]=load_cache(entry['path'],torch)
   cache=loaded[dataset];seed=job['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
   if args.device.startswith('cuda'):torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats(args.device)
   model=build_joint(job['bone'],job['arm'],job['config'],cache['train']['skeleton'].shape[-1],dataset,manifest['bone_root']).to(args.device)
   groups=model.parameter_groups(backbone_lr=.001,cnn_lr=job['config']['lr'] if job['config'] else None,qwen_lr=.0003,head_lr=.001)
   opt=torch.optim.AdamW(groups,weight_decay=manifest['weight_decay']);row=dict(job=job,manifest_sha256=mh,parameters=sum(p.numel() for p in model.parameters()),curve=[],complete=False,environment=dict(torch=torch.__version__,cuda=torch.version.cuda,device=args.device,cudnn_deterministic=torch.backends.cudnn.deterministic),parameter_groups=[dict(name=g.get('name'),lr=g['lr'],parameters=sum(p.numel() for p in g['params'])) for g in groups])
   valbest=-1.;testbest=-1.;valprobs=[];testprobs=[];beg=time.perf_counter();proof=None
   atomic_json(status,dict(state='RUNNING',job=job['id'],time=time.time()))
   for epoch in range(1,manifest['epochs']+1):
    model.train();total=0.;n=0;order=torch.randperm(len(cache['train']['labels']),generator=torch.Generator().manual_seed(seed+epoch))
    for step,ix in enumerate(order.split(manifest['batch_size'])):
     t=cache['train']['tensors'];batch=[t[k][ix].to(args.device) for k in ('skeleton','raw','mask','qwen_mean')];y=t['labels'][ix].to(args.device)
     opt.zero_grad(set_to_none=True)
     with torch.autocast('cuda',dtype=torch.bfloat16,enabled=manifest['amp_bfloat16'] and args.device.startswith('cuda')):loss=torch.nn.functional.cross_entropy(model(*batch),y)
     if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
     loss.backward()
     if proof is None:
      proof={k:sum(float(p.grad.detach().float().abs().sum()) for p in params if p.grad is not None) for k,params in model.gradient_groups().items()}
      if not all(np.isfinite(v) and v>0 for v in proof.values()):raise AssertionError(f'missing branch gradient {proof}')
      row['gradient_proof']=proof
     torch.nn.utils.clip_grad_norm_(model.parameters(),manifest['max_grad_norm']);opt.step();total+=float(loss)*len(ix);n+=len(ix)
     if args.smoke and step==1:break
    vp,vm=evaluate(model,cache['val']);tp,tm=evaluate(model,cache['test']);valprobs.append(vp);testprobs.append(tp)
    row['curve'].append(dict(epoch=epoch,train_loss=total/n,validation=vm,test=tm))
    def checkpoint(name):
     path=folder/name;tmp=path.with_suffix('.tmp');torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},job=job,epoch=epoch,manifest_sha256=mh),tmp);tmp.replace(path)
    if vm['macro_f1']>valbest:
     valbest=vm['macro_f1'];row.update(val_selected_epoch=epoch,val_selected_validation=vm,val_selected_test=tm);checkpoint('val_best.pt')
    if tm['macro_f1']>testbest:
     testbest=tm['macro_f1'];row.update(test_peak_epoch=epoch,test_peak=tm);checkpoint('test_peak.pt')
    row.update(final_epoch_test=tm,seconds=time.perf_counter()-beg)
    if args.device.startswith('cuda'):row['peak_allocated_mib']=torch.cuda.max_memory_allocated(args.device)/1024**2;row['peak_reserved_mib']=torch.cuda.max_memory_reserved(args.device)/1024**2
    atomic_json(result_path,row);print(json.dumps(dict(job=job['id'],epoch=epoch,val=vm,test=tm,seconds=row['seconds'])),flush=True)
    if args.smoke:break
   tmp=folder/'trajectory.tmp.npz';np.savez_compressed(tmp,val_probabilities=np.stack(valprobs),test_probabilities=np.stack(testprobs),epochs=np.arange(1,len(valprobs)+1),val_labels=cache['val']['labels'],test_labels=cache['test']['labels'],val_clip_ids=cache['val']['clip_ids'],test_clip_ids=cache['test']['clip_ids']);tmp.replace(folder/'trajectory.npz')
   row.update(complete=not args.smoke,smoke=args.smoke,trajectory_sha256=sha256(folder/'trajectory.npz'));atomic_json(result_path,row)
   del model,opt
   if args.device.startswith('cuda'):torch.cuda.empty_cache()
   done+=1
   if args.smoke or (args.max_jobs and done>=args.max_jobs):break
 atomic_json(status,dict(state='WORKER_FINISHED',jobs_this_invocation=done,time=time.time()))

def summary(output):
 rows=[];unreadable=[]
 for f in output.glob('*/result.json'):
  try:r=json.loads(f.read_text())
  except (OSError,json.JSONDecodeError) as exc:
   unreadable.append(dict(path=str(f),error=str(exc)));continue
  if r.get('complete'):rows.append(r)
 groups={}
 for r in rows:
  j=r['job'];key='/'.join((j['dataset'],j['bone'],j['arm'],j['config']['name'] if j['config'] else 'native'));groups.setdefault(key,[]).append(r)
 report=dict(completed=len(rows),groups={},select_on_test={},temporarily_unreadable=unreadable)
 for k,rr in groups.items():
  report['groups'][k]=dict(n=len(rr),seeds=[r['job']['seed'] for r in rr])
  for metric in ('val_selected_test','test_peak','final_epoch_test'):
   v=[r[metric]['macro_f1'] for r in rr];acc=[r[metric]['accuracy'] for r in rr];report['groups'][k][metric]=dict(mean=float(np.mean(v)),std=float(np.std(v,ddof=1)) if len(v)>1 else None,accuracy_mean=float(np.mean(acc)),accuracy_std=float(np.std(acc,ddof=1)) if len(acc)>1 else None)
  report['groups'][k]['mean_selected_validation']=float(np.mean([r['val_selected_validation']['macro_f1'] for r in rr]))
  key='/'.join(k.split('/')[:3]);best=max(rr,key=lambda r:r['test_peak']['macro_f1'])
  if best['test_peak']['macro_f1']>report['select_on_test'].get(key,{}).get('macro_f1',-1):report['select_on_test'][key]=dict(macro_f1=best['test_peak']['macro_f1'],job=best['job'],epoch=best['test_peak_epoch'])
 report['validation_selected_configuration']={}
 for key in report['select_on_test']:
  choices=[(k,v) for k,v in report['groups'].items() if k.startswith(key+'/') and v['n']==5]
  if choices:report['validation_selected_configuration'][key]=max(choices,key=lambda kv:kv[1]['mean_selected_validation'])
 atomic_json(output/'summary.json',report);return report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--make-manifest',action='store_true');p.add_argument('--berd-cache',type=Path);p.add_argument('--kdae-cache',type=Path);p.add_argument('--bone-root',type=Path)
 p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=2);p.add_argument('--device',default='cuda:0');p.add_argument('--min-free-mib',type=int,default=6000);p.add_argument('--max-jobs',type=int,default=0);p.add_argument('--smoke',action='store_true');p.add_argument('--report',action='store_true')
 p.add_argument('--cpu-threads',type=int,default=2)
 a=p.parse_args()
 if a.make_manifest:
  if a.manifest.exists():raise FileExistsError(a.manifest)
  atomic_json(a.manifest,new_manifest(dict(berd=a.berd_cache,kdae=a.kdae_cache),a.bone_root));return
 if a.report:summary(a.output);return
 if not 0<=a.worker<a.workers:raise ValueError('invalid worker')
 worker(a,json.loads(a.manifest.read_text()))
if __name__=='__main__':main()
