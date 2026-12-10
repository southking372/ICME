#!/usr/bin/env python3
"""Extract last-valid-token states from an explicitly supplied formal checkpoint."""
import argparse, json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['extract']);p.add_argument('--root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
 import torch
 from sensorllm_audit.tstm.classical_readouts import sha256,atomic_json
 from sensorllm_audit.tstm.data import load_bundle,classification_windows,CLASSES
 from sensorllm_audit.tstm.model import load_language_model,ChronosEncoder,SensorLLM
 from sensorllm_audit.tstm.train import bundle_signature,metrics
 cp=a.checkpoint;saved=torch.load(cp,map_location='cpu',weights_only=False);r=saved['recipe'];layers=[24,27,32,36]
 assert saved['stage']=='classify' and saved.get('smoke_only') is False
 assert (r['window_points'],r['stride'],r['max_length'])==(50,50,8192)
 meta,clips=load_bundle(r['data']);clips=[c for c in clips if c['dataset']=='berd'];assert bundle_signature(meta,clips)==r['signature']
 backbone,head,tok=load_language_model(r['llm'],'cuda:0',torch.bfloat16,'auto','sdpa');assert (backbone.config.num_hidden_layers,backbone.config.hidden_size)==(36,2560)
 model=SensorLLM(backbone,head,tok,ChronosEncoder(r['chronos'],'cuda:0',torch.bfloat16),meta['channels'],max_length=8192)
 model.load_adapter(saved['adapter']);model.set_stage('classify');model.requires_grad_(False);model.eval();arrays={};checks={}
 for split in ['train','val','test']:
  cs=[c for c in clips if c['split']==split];rows=classification_windows(cs,50,50);assert len(rows)==len(cs)
  if a.smoke:rows=rows[:2]
  for row in rows:row['classes']=CLASSES
  collected={l:[] for l in layers}
  with torch.no_grad():
   for start in range(0,len(rows),2):
    batch=rows[start:start+2];h=model(batch,hidden_layers=layers)
    for l in layers:
     assert h[l].shape==(len(batch),2560) and torch.isfinite(h[l]).all();collected[l].append(h[l].numpy())
    if start==0:
     direct=model(batch).float().cpu();cached=model.classifier(h[36].to(model.device,model.classifier.weight.dtype)).float().cpu();assert torch.allclose(direct,cached,atol=.02,rtol=.01)
    if start%200==0:print('EXTRACT',split,start,len(rows),flush=True)
  for l in layers:arrays[f'{split}_L{l}']=np.concatenate(collected[l])
  arrays[split+'_clip_ids']=np.array([x['clip_id'] for x in rows]);arrays[split+'_labels']=np.array([x['label'] for x in rows])
  if split=='val':
   with torch.no_grad():prob=model.classifier(torch.tensor(arrays['val_L36'],device=model.device,dtype=model.classifier.weight.dtype)).float().softmax(1).cpu().numpy()
   checks=metrics(arrays['val_labels'],prob)
   if not a.smoke:
    expected=json.loads(cp.with_name('results.json').read_text())['selected_validation']
    for k in ['accuracy','macro_f1']:assert abs(checks[k]-expected[k])<1e-6,(checks,expected)
 dest=a.root/('smoke_layers.npz' if a.smoke else 'layers.npz');np.savez(dest,**arrays)
 atomic_json(dest.with_suffix('.json'),dict(layers=layers,checkpoint=str(cp),checkpoint_sha256=sha256(cp),epoch=saved['epoch'],one_clip_one_input=True,window_points=50,stride=50,max_length=8192,smoke=a.smoke,validation=checks,sha256=sha256(dest)))
 print('EXTRACTION_PASS',str(dest),flush=True)
if __name__=='__main__':main()
