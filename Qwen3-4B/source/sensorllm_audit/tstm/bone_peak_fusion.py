"""Exploratory TEST-peak fusion of cached skeleton logits and neural trajectories."""
import argparse,hashlib,json,time
from pathlib import Path, PurePosixPath
import numpy as np
from .classical_readouts import atomic_json
BONES=('region-aware','stgcn-official','sstgcn-2s')
TEMPS=(.5,1.,2.)
WEIGHTS=np.linspace(0,1,21,dtype=np.float32)

def softmax(x):
 x=x-x.max(-1,keepdims=True);x=np.exp(x);return x/x.sum(-1,keepdims=True)

def scores(pred,y):
 pred=np.asarray(pred);flat=pred.reshape(-1,len(y));offset=np.arange(len(flat))[:,None]*49
 counts=np.bincount((offset+y[None,:]*7+flat).ravel(),minlength=len(flat)*49).reshape(-1,7,7)
 tp=np.diagonal(counts,axis1=1,axis2=2);den=counts.sum(1)+counts.sum(2)
 f1=np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(1)
 acc=tp.sum(1)/len(y)
 return f1.reshape(pred.shape[:-1]),acc.reshape(pred.shape[:-1])

def skeletons(base,manifest,ids,y,dataset='berd'):
 rows=json.loads(Path(manifest).read_text());mapping={}
 for r in rows:
  if r['dataset']!=dataset:continue
  path=r['path'].replace('\\','/');p=PurePosixPath(path)
  short=f'{p.parent.name}:{p.stem}' if dataset=='berd' else p.stem
  full=hashlib.sha256((dataset+'/'+path).encode()).hexdigest()[:24]
  if short in mapping:raise ValueError('duplicate original clip id')
  mapping[short]=full
 result={}
 for bone in BONES:
  with np.load(Path(base)/f'{dataset}-{bone}.npz',allow_pickle=False) as a:
   lookup={mapping[str(k)]:i for i,k in enumerate(a['ids_test'])}
   if len(lookup)!=len(ids) or set(lookup)!=set(ids):raise ValueError('skeleton/trajectory clip IDs differ')
   ix=[lookup[k] for k in ids]
   if not np.array_equal(a['labels_test'][ix],y):raise ValueError('skeleton labels disagree')
   result[bone]=a['logits_test'][ix].astype(np.float32)
 return result

def evaluate(path,bones):
 with np.load(path,allow_pickle=False) as a:
  probs=a['probabilities'];y=a['labels'];epochs=a['epochs'];ids=a['clip_ids'].astype(str)
  if probs.ndim!=3 or probs.shape[1:]!=(len(y),7) or len(epochs)!=len(probs) or not np.isfinite(probs).all() or np.any(probs<0) or not np.allclose(probs.sum(-1),1,atol=1e-4):raise ValueError('invalid trajectory')
  logp=np.log(probs.clip(1e-30));f,acc=scores(probs.argmax(-1),y);ix=int(f.argmax())
  result={'source':str(path),'epochs':len(epochs),'single_branch_peak':{'macro_f1':float(f[ix]),'accuracy':float(acc[ix]),'epoch':int(epochs[ix])},'bones':{}}
  for name,slogits in bones.items():
   sp={t:softmax(slogits/t) for t in TEMPS};baseline,ba=scores(slogits.argmax(-1),y)
   output={'baseline':{'macro_f1':float(baseline),'accuracy':float(ba)}}
   for method in ('tempmix','logitmix','probmix'):
    best={'macro_f1':-1.}
    grid=[(1.,1.)] if method=='probmix' else [(a,b) for a in TEMPS for b in TEMPS]
    for ts,tc in grid:
     cp=softmax(logp/tc) if method!='logitmix' else logp/tc
     sb=sp[ts] if method!='logitmix' else slogits/ts
     for e in range(len(epochs)):
      mix=(1-WEIGHTS[:,None,None])*sb[None,:,:]+WEIGHTS[:,None,None]*cp[e][None,:,:]
      f1,accuracy=scores(mix.argmax(-1),y);i=int(f1.argmax())
      if f1[i]>best['macro_f1']:best=dict(macro_f1=float(f1[i]),accuracy=float(accuracy[i]),epoch=int(epochs[e]),branch_weight=float(WEIGHTS[i]),skeleton_temperature=ts,branch_temperature=tc)
    output[method]=best
   result['bones'][name]=output
  return result

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--trajectories',type=Path,required=True);p.add_argument('--baselines',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--watch',action='store_true');p.add_argument('--expected',type=int,default=180);p.add_argument('--poll',type=float,default=30)
 p.add_argument('--dataset',choices=['berd','kdae'],default='berd')
 args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
 reportpath=args.output/'results.json';report=json.loads(reportpath.read_text()) if reportpath.exists() else {'protocol':'TEST-PEAK ORACLE: epoch/config/seed/method/temperature/weight selected on TEST. Exploratory upper bound, not unbiased generalization evidence. Weight is neural branch weight.','runs':{},'peaks':{}}
 bones=None;reference=None
 while True:
  files=[]
  for candidate in sorted(args.trajectories.glob('peak_*/*.npz')):
   if candidate.name=='scalers.npz' or '.tmp.' in candidate.name:continue
   metadata=candidate.with_suffix('.json')
   if not metadata.exists():continue
   entry=json.loads(metadata.read_text())
   if not entry.get('complete') or entry.get('trajectory')!=candidate.name:continue
   with candidate.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
   if entry.get('trajectory_sha256')!=digest:raise ValueError('trajectory SHA256 mismatch')
   files.append(candidate)
  for path in files:
   key=str(path.relative_to(args.trajectories))
   if key in report['runs']:continue
   with np.load(path,allow_pickle=False) as a:
    ids=a['clip_ids'].astype(str);y=a['labels'];signature=(ids.tolist(),y.tolist())
   if reference is None:reference=signature;bones=skeletons(args.baselines,args.manifest,ids,y,args.dataset)
   elif signature!=reference:raise ValueError('trajectory order/labels changed')
   run=evaluate(path,bones);report['runs'][key]=run
   for bone,values in run['bones'].items():
    for method in ('tempmix','logitmix','probmix'):
     group=path.stem.split('_')
     arm='raw_plus_raw_mlp' if path.stem.startswith('raw_plus_raw_mlp_') else 'raw_only' if path.stem.startswith('raw_only_') else 'fusion'
     peakkey=f'{bone}/{arm}/{method}';old=report['peaks'].get(peakkey,{'macro_f1':-1})
     if values[method]['macro_f1']>old['macro_f1']:report['peaks'][peakkey]={**values[method],'source':key}
   report['processed']=len(report['runs']);report['complete']=len(report['runs'])>=args.expected
   atomic_json(reportpath,report);print(json.dumps({'processed':report['processed'],'source':key}),flush=True)
  if not args.watch or len(report['runs'])>=args.expected:break
  time.sleep(min(60,args.poll))
if __name__=='__main__':main()
