"""Run sixteen independent, CPU-pinned joint-search workers on one GPU."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--workers',type=int,default=16);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 cpus=sorted(os.sched_getaffinity(0));children=[];logs=[]
 hardware=dict(cpu_affinity=cpus,workers=a.workers,cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),job_id=os.environ.get('SLURM_JOB_ID'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader'],text=True))
 (a.output/'hardware.json').write_text(json.dumps(hardware,indent=2))
 for i in range(a.workers):
  log=(a.output/f'worker{i}.log').open('a');logs.append(log)
  cmd=['taskset','-c',str(cpus[i%len(cpus)]),sys.executable,'-u','-m','sensorllm_audit.tstm.joint_train','--manifest',str(a.manifest),'--output',str(a.output),'--worker',str(i),'--workers',str(a.workers),'--device','cuda:0','--cpu-threads','1','--min-free-mib','3000']
  children.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT))
  (a.output/f'worker{i}.pid').write_text(str(children[-1].pid))
 from .joint_train import summary
 def best_effort_summary():
  try:summary(a.output)
  except Exception as exc:
   print(json.dumps(dict(event='NONFATAL_MONITOR_ERROR',error=repr(exc))),flush=True)
 while any(c.poll() is None for c in children):
  best_effort_summary()
  status=dict(time=time.time(),running=sum(c.poll() is None for c in children),exit_codes=[c.poll() for c in children])
  try:(a.output/'launcher_status.json').write_text(json.dumps(status,indent=2))
  except OSError as exc:print(json.dumps(dict(event='NONFATAL_STATUS_ERROR',error=repr(exc))),flush=True)
  print(json.dumps(status),flush=True);time.sleep(30)
 for log in logs:log.close()
 best_effort_summary();codes=[c.returncode for c in children]
 (a.output/'launcher_exit_codes.json').write_text(json.dumps(codes));print('WORKER_EXIT_CODES',codes,flush=True)
 if any(codes):raise SystemExit(1)
if __name__=='__main__':main()
