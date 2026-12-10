"""Short, barrier-synchronized single-GPU concurrency capacity/throughput probe."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path

def save(path,obj):
 path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def child(a):
 import numpy as np,torch
 from .joint_train import load_cache
 from .joint_models import build_joint
 root=a.output;index=a.child;result=dict(index=index,status='initializing')
 try:
  manifest=json.loads(a.manifest.read_text());job=manifest['probe_jobs'][index]
  available=sorted(os.sched_getaffinity(0));pair=[available[index%len(available)]]
  if pair:os.sched_setaffinity(0,pair)
  torch.set_num_threads(1);torch.set_num_interop_threads(1)
  from threadpoolctl import threadpool_limits
  threadpool_limits(limits=1)
  torch.manual_seed(42+index);torch.cuda.manual_seed_all(42+index)
  cache=load_cache(manifest['caches'][job['dataset']]['path'],torch)['train']['tensors']
  model=build_joint(job['bone'],job['arm'],job['config'],cache['skeleton'].shape[-1],job['dataset'],manifest['bone_root']).cuda().train()
  groups=model.parameter_groups(backbone_lr=.001,cnn_lr=job['config']['lr'],qwen_lr=.0003,head_lr=.001)
  opt=torch.optim.AdamW(groups,weight_decay=.01)
  batchsize=32;n=len(cache['labels'])
  def step(k):
   ix=(torch.arange(batchsize)+k*batchsize)%n
   x=[cache[key][ix].cuda() for key in ('skeleton','raw','mask','qwen_mean')];y=cache['labels'][ix].cuda()
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss=torch.nn.functional.cross_entropy(model(*x),y)
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
  for k in range(3):step(k)
  torch.cuda.synchronize()
  result.update(job=job,cpu_affinity=sorted(os.sched_getaffinity(0)),status='ready',gpu=torch.cuda.get_device_name(),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
  save(root/f'ready_{index}.json',result)
  deadline=time.monotonic()+300
  while not (root/'GO').exists():
   if time.monotonic()>deadline:raise TimeoutError('parent barrier timeout')
   time.sleep(.1)
  torch.cuda.reset_peak_memory_stats();beg=time.perf_counter()
  for k in range(a.steps):step(k+3)
  torch.cuda.synchronize();seconds=time.perf_counter()-beg
  result.update(status='complete',steps=a.steps,batch_size=batchsize,seconds=seconds,samples_per_second=a.steps*batchsize/seconds,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2)
 except Exception as exc:
  result.update(status='error',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
  traceback.print_exc()
 save(root/f'result_{index}.json',result)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
 p.add_argument('--processes',type=int,default=16);p.add_argument('--steps',type=int,default=50);p.add_argument('--child',type=int,default=-1)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 if a.child>=0:child(a);return
 if (a.output/'GO').exists():raise FileExistsError('probe output already used')
 inventory=dict(cpu_count=os.cpu_count(),cpu_affinity=sorted(os.sched_getaffinity(0)),slurm_cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),slurm_job_id=os.environ.get('SLURM_JOB_ID'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader'],text=True),lscpu=subprocess.check_output(['lscpu'],text=True))
 save(a.output/'hardware.json',inventory)
 children=[];logs=[]
 for i in range(a.processes):
  log=(a.output/f'child_{i}.log').open('w');logs.append(log)
  children.append(subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'--manifest',str(a.manifest),'--output',str(a.output),'--child',str(i),'--steps',str(a.steps)],stdout=log,stderr=subprocess.STDOUT))
 deadline=time.monotonic()+300
 while time.monotonic()<deadline:
  ready=len(list(a.output.glob('ready_*.json')));failed=sum(c.poll() is not None for c in children)
  if ready+failed>=a.processes:break
  time.sleep(1)
 ready=len(list(a.output.glob('ready_*.json')));beg=time.perf_counter();(a.output/'GO').write_text(str(time.time()))
 print(json.dumps(dict(event='barrier_release',ready=ready,requested=a.processes)),flush=True)
 deadline=time.monotonic()+600
 with (a.output/'gpu_samples.jsonl').open('w') as f:
  while any(c.poll() is None for c in children) and time.monotonic()<deadline:
   sample=dict(time=time.time(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu,utilization.memory','--format=csv,noheader'],text=True))
   f.write(json.dumps(sample)+'\n');f.flush();time.sleep(2)
 for c in children:
  if c.poll() is None:c.terminate()
  c.wait()
 for log in logs:log.close()
 wall=time.perf_counter()-beg;rows=[json.loads(f.read_text()) for f in a.output.glob('result_*.json')];ok=[r for r in rows if r['status']=='complete']
 report=dict(requested=a.processes,ready_at_barrier=ready,completed=len(ok),failed=a.processes-len(ok),measurement_wall_seconds=wall,aggregate_samples_per_second=sum(r['steps']*r['batch_size'] for r in ok)/wall,workers=rows,protocol='Single GPU, independent joint training processes; batch32 BF16, three warmup steps, synchronized barrier, fixed measured steps. Not a production training result.')
 save(a.output/'summary.json',report);print(json.dumps({k:v for k,v in report.items() if k!='workers'}),flush=True)
if __name__=='__main__':main()
