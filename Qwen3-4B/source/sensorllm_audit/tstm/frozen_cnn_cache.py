"""Cache a frozen CNN and independently standardized semantic representations."""
import argparse,json
from pathlib import Path
import numpy as np
from .strong_readout_search import prepare,build_model
from .classical_readouts import sha256,atomic_json
from .bone_peak_fusion import skeletons,softmax,scores,BONES
from .data import load_bundle

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('features1','features2','bundle','checkpoint','peakroot','baselines','manifest','output'):p.add_argument('--'+k,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 import torch
 from sklearn.preprocessing import StandardScaler
 from threadpoolctl import threadpool_limits
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 with threadpool_limits(limits=4):
  x,records,m1,s1=prepare(a.features1,a.bundle);z,records2,m2,s2=prepare(a.features2,a.bundle)
  if records!=records2:raise ValueError('feature groups disagree on clip identities/labels')
  cp=torch.load(a.checkpoint,weights_only=True,map_location='cpu')
  if cp['arm']!='raw_only':raise ValueError('anchor must be raw_only')
  model=build_model('raw_only',cp['config']);model.load_state_dict(cp['model']);model.eval();model.requires_grad_(False)
  gathered=[]
  hook=model.output.register_forward_pre_hook(lambda _,inputs:gathered.append(inputs[0].detach().numpy().copy()))
  arrays={};cnn={};stats={}
  _,clips=load_bundle(a.bundle);lookup={c['id']:c for c in clips}
  for split in ('train','val','test'):
   gathered.clear();logits=[]
   with torch.no_grad():
    for start in range(0,len(x[split][0]),128):
     raw,mask,q,_=[t[start:start+128] for t in x[split]]
     logits.append(model(raw,mask,q).numpy())
   cnn[split]=np.concatenate(gathered)
   arrays[split+'_cnn_logits']=np.concatenate(logits)
   arrays[split+'_qwen1']=x[split][2].numpy();arrays[split+'_qwen2']=z[split][2].numpy()
   arrays[split+'_labels']=x[split][3].numpy()
   arrays[split+'_clip_ids']=np.array([r['clip_id'] for r in records[split]])
   arrays[split+'_subjects']=np.array([r['subject'] for r in records[split]])
   ss=[]
   for r in records[split]:
    c=lookup[r['clip_id']];values=np.where(c['valid'],c['values'],np.nan)
    ss.append(np.r_[np.nanmean(values,axis=0),np.nanstd(values,axis=0)])
   stats[split]=np.nan_to_num(np.asarray(ss,np.float32))
  hook.remove()
  normalizers={}
  for name,data in (('cnn_features',cnn),('raw_stats',stats)):
   scaler=StandardScaler().fit(data['train']);normalizers[name]=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist())
   for split in data:arrays[split+'_'+name]=scaler.transform(data[split]).astype(np.float32)
  report=json.loads((a.peakroot/'bone_fusion/results.json').read_text());bone_records={}
  for bone in BONES:
   key,entry=max(((k,v) for k,v in report['peaks'].items() if k.startswith(bone+'/raw_only/')),key=lambda kv:kv[1]['macro_f1'])
   method=key.split('/')[-1]
   with np.load(a.peakroot/'runs'/entry['source'],allow_pickle=False) as arc:
    ids=arc['clip_ids'].astype(str);y=arc['labels'];prob=arc['probabilities'][np.flatnonzero(arc['epochs']==entry['epoch'])[0]]
   slogits=skeletons(a.baselines,a.manifest,ids,y)[bone]
   ts=entry['skeleton_temperature'];tc=entry['branch_temperature'];w=entry['branch_weight']
   logp=np.log(prob.clip(1e-30))
   mixed=(1-w)*(slogits/ts if method=='logitmix' else softmax(slogits/ts))+w*(logp/tc if method=='logitmix' else softmax(logp/tc))
   actual=float(scores(mixed.argmax(-1),y)[0])
   if abs(actual-entry['macro_f1'])>1e-10:raise ValueError(f'{bone} baseline reconstruction mismatch {actual}')
   if method=='logitmix':mixed=softmax(mixed)
   index={s:i for i,s in enumerate(ids)};order=[index[s] for s in arrays['test_clip_ids']]
   if not np.array_equal(y[order],arrays['test_labels']):raise ValueError('baseline label mismatch')
   arrays['bone_'+bone+'_probabilities']=mixed[order].astype(np.float32)
   bone_records[bone]=dict(method=method,**entry,reconstructed_macro_f1=actual)
  # Verify the CNN cached probabilities reproduce the saved peak.
  f1=float(scores(arrays['test_cnn_logits'].argmax(-1),arrays['test_labels'])[0])
  if abs(f1-cp['test']['macro_f1'])>1e-10:raise ValueError('CNN checkpoint prediction mismatch')
  a.output.parent.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(a.output,**arrays)
  atomic_json(a.output.with_suffix('.json'),dict(protocol='Frozen CNN; TRAIN-only scalers; exploratory TEST-peak anchors retained exactly.',checkpoint=str(a.checkpoint),checkpoint_sha256=sha256(a.checkpoint),cnn_epoch=cp['epoch'],cnn_config=cp['config'],cnn_test_macro_f1=f1,feature1_manifest=m1,feature2_manifest=m2,normalizers=normalizers,qwen1_normalizers={k:v.tolist() for k,v in s1.items() if k.startswith('qwen_')},qwen2_normalizers={k:v.tolist() for k,v in s2.items() if k.startswith('qwen_')},bones=bone_records,shapes={k:list(v.shape) for k,v in arrays.items()},cache_sha256=sha256(a.output),code_sha256=sha256(__file__)))
  print('CACHE_COMPLETE',a.output, a.output.stat().st_size,'CNN F1',f1,flush=True)

if __name__=='__main__':main()
