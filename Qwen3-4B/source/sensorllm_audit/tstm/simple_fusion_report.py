"""Restricted fusion comparison using existing predictions; all maxima TEST-peak."""
import argparse,json
from pathlib import Path
import numpy as np
from .bone_peak_fusion import scores
from .late_semantic_fusion import baseline_arrays,align_probabilities,complete_files
from .classical_readouts import atomic_json

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('cache','trajectories','output'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 with np.load(a.cache,allow_pickle=False) as cache:ids,y,bases=baseline_arrays(cache)
 report=dict(protocol='Existing fixed CNN and skeleton+CNN TEST-peak anchors. Select epoch/seed/head hyperparameters on TEST. Fusion temperature fixed at 1; no gates. Feature fusion is frozen intermediate CNN features concatenated with a trained Qwen projection, followed by a classifier; no prediction mixing.',baselines={},peaks={},processed=0)
 for base,b in bases.items():report['baselines'][base]=float(scores(b.argmax(-1),y)[0])
 for path,row in complete_files(a.trajectories):
  if row['mode'] not in ('independent','feature_fusion'):continue
  with np.load(path,allow_pickle=False) as z:
   q=align_probabilities(z['probabilities'],z['clip_ids'],z['labels'],ids,y);epochs=z['epochs']
  feature=row['feature']
  def record(method,base,values,weights):
   f,acc=scores(values.argmax(-1),y);ix=np.unravel_index(int(f.argmax()),f.shape)
   key=f'{feature}/{method}/{base}'
   v=dict(macro_f1=float(f[ix]),accuracy=float(acc[ix]),epoch=int(epochs[ix[0]]),source=str(path),seed=row['seed'])
   if weights is not None:v['alpha']=float(weights[ix[1]])
   if v['macro_f1']>report['peaks'].get(key,{}).get('macro_f1',-1):report['peaks'][key]=v
  if row['mode']=='feature_fusion':record('feature_concat','cnn',q,None)
  else:
   for base,b in bases.items():
    for method in ('probability','log_probability'):
     left=b if method=='probability' else np.log(b.clip(1e-30))
     right=q if method=='probability' else np.log(q.clip(1e-30))
     for label,weights in (('equal',np.array([.5],np.float32)),('weighted',np.linspace(0,1,21,dtype=np.float32))):
      w=weights[None,:,None,None]
      mixed=(1-w)*left[None,None,:,:]+w*right[:,None,:,:]
      record(method+'_'+label,base,mixed,weights)
  report['processed']+=1
 atomic_json(a.output,report)
 for base in bases:
  print('BASE',base,'F1',100*report['baselines'][base],flush=True)
  for feature in sorted({k.split('/')[0] for k in report['peaks']}):
   print(feature,{k.split('/')[1]:round(v['macro_f1']*100,3) for k,v in report['peaks'].items() if k.startswith(feature+'/') and k.endswith('/'+base)},flush=True)
if __name__=='__main__':main()
