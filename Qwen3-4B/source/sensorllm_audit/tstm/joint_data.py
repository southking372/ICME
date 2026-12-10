"""Prepare strictly aligned skeleton/TSTM/Qwen inputs for joint feature training."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
from .classical_readouts import load_features,sha256,atomic_json
from .data import load_bundle,classification_windows
from .neural_readouts import raw_statistics
from .kdae_cnn_peak import padded_raw
from .train import bundle_signature

def clip_identity(dataset,path):
 return hashlib.sha256((dataset+'/'+str(path).replace('\\','/')).encode()).hexdigest()[:24]

def validate_windows(metadata,clips,caches):
 p=caches['train']['provenance']
 if (bundle_signature(metadata,clips)!=p['signature'] or metadata['channels']!=p['channels'] or metadata['classes']!=p['classes'] or metadata['ruleset']!=p['ruleset']):raise ValueError('feature/bundle provenance mismatch')
 keys=('clip_id','label','dataset','subject','split','start','end','channel_indices')
 for split in ('train','val','test'):
  expected=classification_windows([c for c in clips if c['split']==split],p['window_points'],p['stride'])
  got=caches[split]['windows']
  if len(expected)!=len(got) or any(any(a[k]!=b[k] for k in keys) for a,b in zip(expected,got)):raise ValueError('feature window identity/order mismatch')

def align_skeletons(dataset,bone_root,clips):
 import torch
 from torch.nn import functional as F
 root=Path(bone_root).resolve();source=root/'preprocess.py'
 spec=importlib.util.spec_from_file_location('_joint_preprocess',source)
 module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
 packed=module.packed_records(dataset.upper());wanted={c['id']:c for c in clips};found={};sources={}
 for filename,rows in packed.items():
  file=root/'processed'/dataset.upper()/filename
  arr=np.load(file,allow_pickle=False,mmap_mode='r')
  if len(rows)!=len(arr):raise ValueError('skeleton packed row count mismatch')
  sources[str(file)]=dict(bytes=file.stat().st_size,sha256=sha256(file))
  for i,(path,label,original_split) in enumerate(rows):
   relative=Path(path).resolve().relative_to(root/'Dataset').as_posix();cid=clip_identity(dataset,relative)
   if cid not in wanted:continue
   c=wanted[cid]
   if cid in found or c['path'].replace('\\','/')!=relative or int(arr['y'][i])!=label or label!=c['label']:raise ValueError('skeleton clip identity/label mismatch')
   subject=f'{Path(path).parent.name}:{Path(path).stem.split("_")[0]}' if dataset=='berd' else Path(path).parent.name
   if subject!=c['subject']:raise ValueError('skeleton subject mismatch')
   pose=np.array(arr['x'][i],dtype=np.float32,copy=True)
   if pose.ndim!=3 or pose.shape[0]!=3 or not np.isfinite(pose).all():raise ValueError('invalid skeleton shape/values')
   if pose.shape[1]!=64:
    # Identical to prior baseline_clip_fusion.skeleton_tensors.
    channels,t,nodes=pose.shape
    v=torch.from_numpy(pose)[None]
    pose=F.interpolate(v.permute(0,1,3,2).reshape(1,channels*nodes,t),size=64,mode='linear',align_corners=True).reshape(1,channels,nodes,64).transpose(-1,-2)[0].contiguous().numpy()
   found[cid]=pose
 if set(found)!=set(wanted):raise ValueError(f'missing skeleton clips: {len(set(wanted)-set(found))}')
 return found,dict(preprocess_code_sha256=sha256(source),processed=sources)

def prepare(dataset,bone_root,bundle,features):
 from sklearn.preprocessing import StandardScaler
 metadata,allclips=load_bundle(bundle);clips=[c for c in allclips if c['dataset']==dataset]
 caches,manifest=load_features(features);validate_windows(metadata,clips,caches)
 skeletons,skeleton_provenance=align_skeletons(dataset,bone_root,clips)
 mean,scale=raw_statistics(clips);longest=max(len(c['values']) for c in clips)
 window_scaler=StandardScaler().fit(caches['train']['features']);q={};arrays={}
 for split in ('train','val','test'):
  cs=[c for c in clips if c['split']==split];ids=[c['id'] for c in cs]
  x,mask=padded_raw(cs,mean,scale,longest)
  arrays[split+'_skeleton']=np.stack([skeletons[cid] for cid in ids]).astype(np.float32)
  arrays[split+'_raw']=x;arrays[split+'_mask']=mask
  arrays[split+'_labels']=np.array([c['label'] for c in cs],np.int64)
  arrays[split+'_clip_ids']=np.array(ids);arrays[split+'_subjects']=np.array([c['subject'] for c in cs])
  window_values=window_scaler.transform(caches[split]['features']);groups={}
  for i,w in enumerate(caches[split]['windows']):groups.setdefault(w['clip_id'],[]).append(i)
  if set(groups)!=set(ids):raise ValueError('clip Qwen window grouping mismatch')
  q[split]=np.stack([window_values[groups[cid]].mean(0) for cid in ids]).astype(np.float32)
 clip_scaler=StandardScaler().fit(q['train'])
 for split in q:arrays[split+'_qwen_mean']=clip_scaler.transform(q[split]).astype(np.float32)
 report=dict(dataset=dataset,feature_manifest=manifest,skeleton_source=skeleton_provenance,bundle_signature=bundle_signature(metadata,clips),classes=metadata['classes'],channels=metadata['channels'],code_sha256=sha256(__file__),split_policy='Current formal bundle exclusively; original skeleton split is not used for assignment; unused original clips excluded.',skeleton_preprocessing='Existing centered/scaled packed coordinates; BERD temporal linear resampling150->64 align_corners=True, KDAE64 unchanged.',qwen='Frozen stage2 hidden states; TRAIN-fitted window scaling, mean all actual windows per clip, TRAIN-fitted clip scaling; no truncation or three-window assumption.',normalization=dict(raw_mean=mean.tolist(),raw_scale=scale.tolist(),window_mean=window_scaler.mean_.tolist(),window_scale=window_scaler.scale_.tolist(),clip_mean=clip_scaler.mean_.tolist(),clip_scale=clip_scaler.scale_.tolist()),shapes={k:list(v.shape) for k,v in arrays.items()})
 return arrays,report

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--dataset',choices=['berd','kdae'],required=True)
 for key in ('bone-root','bundle','features','output'):p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 import torch
 from threadpoolctl import threadpool_limits
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 with threadpool_limits(limits=4):arrays,report=prepare(a.dataset,a.bone_root,a.bundle,a.features)
 a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp.npz')
 np.savez_compressed(tmp,**arrays);tmp.replace(a.output)
 report['cache_sha256']=sha256(a.output);atomic_json(a.output.with_suffix('.json'),report)
 print(json.dumps(dict(dataset=a.dataset,output=str(a.output),shapes=report['shapes'])),flush=True)
if __name__=='__main__':main()
