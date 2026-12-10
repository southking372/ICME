"""Frozen KDAE CNN anchors and variable-window Qwen clip representations."""
import argparse,json
from pathlib import Path
import numpy as np
from .classical_readouts import sha256,atomic_json,load_features
from .data import load_bundle
from .bone_peak_fusion import skeletons,softmax,scores,BONES
from .strong_readout_search import build_model


def pool_windows(features,windows,clip_ids,durations):
    """Global mean and ordered thirds; empty thirds use nearest real window."""
    groups={}
    for i,w in enumerate(windows):groups.setdefault(w['clip_id'],[]).append(i)
    if set(groups)!=set(clip_ids):raise ValueError('clip feature identities differ')
    means=[];thirds=[]
    for cid,duration in zip(clip_ids,durations):
        ix=sorted(groups[cid],key=lambda i:windows[i]['start'])
        centers=np.array([(windows[i]['start']+windows[i]['end'])/2 for i in ix])
        x=np.asarray(features)[ix];means.append(x.mean(0));parts=[]
        bins=np.minimum((centers/max(duration,1e-8)*3).astype(int),2)
        for j in range(3):
            selected=x[bins==j]
            parts.append(selected.mean(0) if len(selected) else x[np.argmin(abs(centers-(j+.5)*duration/3))])
        thirds.append(np.concatenate(parts))
    return np.asarray(means,np.float32),np.asarray(thirds,np.float32)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('features','bundle','search','bone-results','baselines','manifest','output'):p.add_argument('--'+k,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 import torch
 from sklearn.preprocessing import StandardScaler
 from threadpoolctl import threadpool_limits
 from .kdae_cnn_peak import prepare
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 with threadpool_limits(limits=4):
  x,records,manifest,raw_scalers=prepare(a.features,a.bundle)
  caches,feature_manifest=load_features(a.features)
  _,clips=load_bundle(a.bundle);lookup={c['id']:c for c in clips if c['dataset']=='kdae'}
  results=[]
  for f in a.search.glob('peak_*/raw_only_*.json'):
   r=json.loads(f.read_text())
   if r.get('complete'):results.append((r,f.parent))
  if len(results)!=60:raise ValueError('require completed 12 configurations x 5 seeds')
  result,parent=max(results,key=lambda item:item[0]['best_test']['macro_f1'])
  checkpoint=parent/(result.get('checkpoint') or (result['trajectory'].removesuffix('.npz')+'.pt'))
  cp=torch.load(checkpoint,weights_only=True,map_location='cpu')
  if cp['arm']!='raw_only':raise ValueError('anchor must be raw_only')
  model=build_model('raw_only',cp['config']);model.load_state_dict(cp['model']);model.eval();model.requires_grad_(False)
  gathered=[];hook=model.output.register_forward_pre_hook(lambda _,inputs:gathered.append(inputs[0].detach().numpy().copy()))
  arrays={};cnn={};stats={};pooled={};temporal={}
  window_scaler=StandardScaler().fit(caches['train']['features'])
  for split in ('train','val','test'):
   gathered.clear();logits=[]
   with torch.no_grad():
    for start in range(0,len(x[split][0]),128):
     raw,mask,q,_=[t[start:start+128] for t in x[split]]
     logits.append(model(raw,mask,q).numpy())
   cnn[split]=np.concatenate(gathered);arrays[split+'_cnn_logits']=np.concatenate(logits)
   arrays[split+'_labels']=x[split][3].numpy()
   ids=[r['clip_id'] for r in records[split]]
   arrays[split+'_clip_ids']=np.array(ids);arrays[split+'_subjects']=np.array([r['subject'] for r in records[split]])
   durations=[(len(lookup[cid]['values'])-1)/10 for cid in ids]
   pooled[split],temporal[split]=pool_windows(window_scaler.transform(caches[split]['features']),caches[split]['windows'],ids,durations)
   ss=[]
   for cid in ids:
    c=lookup[cid];values=np.where(c['valid'],c['values'],np.nan)
    ss.append(np.r_[np.nanmean(values,axis=0),np.nanstd(values,axis=0)])
   stats[split]=np.nan_to_num(np.asarray(ss,np.float32))
  hook.remove();normalizers={}
  for name,data in (('cnn_features',cnn),('raw_stats',stats),('qwen_mean',pooled),('qwen_temporal',temporal)):
   scaler=StandardScaler().fit(data['train']);normalizers[name]=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist())
   for split in data:arrays[split+'_'+name]=scaler.transform(data[split]).astype(np.float32)
  report=json.loads(a.bone_results.read_text());bone_records={}
  for bone in BONES:
   key,entry=max(((k,v) for k,v in report['peaks'].items() if k.startswith(bone+'/raw_only/')),key=lambda kv:kv[1]['macro_f1'])
   method=key.split('/')[-1]
   with np.load(a.search/entry['source'],allow_pickle=False) as arc:
    ids=arc['clip_ids'].astype(str);y=arc['labels'];prob=arc['probabilities'][np.flatnonzero(arc['epochs']==entry['epoch'])[0]]
   slogits=skeletons(a.baselines,a.manifest,ids,y,dataset='kdae')[bone]
   ts=entry['skeleton_temperature'];tc=entry['branch_temperature'];w=entry['branch_weight'];logp=np.log(prob.clip(1e-30))
   mixed=(1-w)*(slogits/ts if method=='logitmix' else softmax(slogits/ts))+w*(logp/tc if method=='logitmix' else softmax(logp/tc))
   actual=float(scores(mixed.argmax(-1),y)[0])
   if abs(actual-entry['macro_f1'])>1e-10:raise ValueError('bone baseline reconstruction mismatch')
   if method=='logitmix':mixed=softmax(mixed)
   index={s:i for i,s in enumerate(ids)};order=[index[s] for s in arrays['test_clip_ids']]
   if not np.array_equal(y[order],arrays['test_labels']):raise ValueError('bone labels mismatch')
   arrays['bone_'+bone+'_probabilities']=mixed[order].astype(np.float32);bone_records[bone]=dict(method=method,**entry,reconstructed_macro_f1=actual)
  f1=float(scores(arrays['test_cnn_logits'].argmax(-1),arrays['test_labels'])[0])
  if abs(f1-cp['test']['macro_f1'])>1e-10:raise ValueError('CNN cached prediction mismatch')
  a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**arrays)
  atomic_json(a.output.with_suffix('.json'),dict(protocol='KDAE fixed CNN; TRAIN-only scaling; TEST-PEAK exploratory anchors.',checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),cnn_epoch=cp['epoch'],cnn_config=cp['config'],cnn_test_macro_f1=f1,feature_manifest=feature_manifest,raw_scalers={k:np.asarray(v).tolist() for k,v in raw_scalers.items()},normalizers=normalizers,window_scaler=dict(mean=window_scaler.mean_.tolist(),scale=window_scaler.scale_.tolist()),feature_definitions=dict(qwen_mean='Mean of all actual window hidden states',qwen_temporal='Ordered clip thirds means of window hidden states; empty third uses nearest window midpoint',raw_stats='Full-clip channel mean and population std'),bones=bone_records,shapes={k:list(v.shape) for k,v in arrays.items()},cache_sha256=sha256(a.output),code_sha256=sha256(__file__)))
  print('CACHE_COMPLETE',a.output,a.output.stat().st_size,'CNN F1',f1,flush=True)
if __name__=='__main__':main()
