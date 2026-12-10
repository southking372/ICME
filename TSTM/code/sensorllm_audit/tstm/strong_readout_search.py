"""Full-clip CNN search, fixed validation selection, then five-seed confirmation.

Raw data are TSTM's 61 measurements. Qwen features are chronological window
concatenations, not generated descriptions. No test predictions during search.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .classical_readouts import atomic_json, load_features, sha256
from .neural_readouts import match_raw_windows, raw_statistics, normalize_raw
from .data import load_bundle
from .evaluate_classifier import pool_clip_probabilities

ARMS=['raw_only','fusion','raw_plus_raw_mlp']
# Exact CNN configuration declarations from port/peak_fusion_search.py.
CONFIGS=[dict(name=n,width=w,kernel=k,dilation=d,thirds=t,lr=lr,dropout=drop)
 for n,w,k,d,t,lr,drop in [
 ('orig',16,5,(1,),False,.003,0.),('w32',32,5,(1,),False,.003,0.),
 ('w48',48,5,(1,),False,.003,0.),('w64',64,5,(1,),False,.003,0.),
 ('k9',16,9,(1,),False,.003,0.),('k3w32',32,3,(1,),False,.003,0.),
 ('dil124',32,3,(1,2,4),False,.003,0.),('dil124t',32,3,(1,2,4),True,.003,.15),
 ('thirds',16,5,(1,),True,.003,0.),('lr1',16,5,(1,),False,.001,0.),
 ('lr6',16,5,(1,),False,.006,0.),('w48do',48,5,(1,),False,.003,.2)]]

def prepare(features,bundle):
    import torch
    from sklearn.preprocessing import StandardScaler
    caches,manifest=load_features(features)
    metadata,clips=load_bundle(bundle)
    clips,_=match_raw_windows(metadata,clips,caches)
    if {len(c['values']) for c in clips}!={50}:
        raise ValueError('This experiment requires BERD fixed 50-point full clips')
    mean,scale=raw_statistics(clips)
    tensors={};records={};qwen={}
    for split in ('train','val','test'):
        cs=[c for c in clips if c['split']==split]
        grouped={}
        for i,r in enumerate(caches[split]['windows']):grouped.setdefault(r['clip_id'],[]).append(i)
        if set(grouped)!={c['id'] for c in cs}:raise ValueError('clip feature mismatch')
        qs=[]
        for c in cs:
            indices=sorted(grouped[c['id']],key=lambda i:caches[split]['windows'][i]['start'])
            if len(indices)!=3:raise ValueError('expected three chronological windows')
            qs.append(caches[split]['features'][indices].reshape(-1))
        qwen[split]=np.stack(qs)
        x,m=normalize_raw(np.stack([c['values'] for c in cs]),np.stack([c['valid'] for c in cs]),mean,scale)
        tensors[split]=[torch.from_numpy(x),torch.from_numpy(m),None,torch.tensor([c['label'] for c in cs])]
        records[split]=[dict(clip_id=c['id'],label=c['label'],subject=c['subject']) for c in cs]
    scaler=StandardScaler().fit(qwen['train'])
    for split in tensors:tensors[split][2]=torch.from_numpy(scaler.transform(qwen[split]).astype(np.float32))
    scalers=dict(raw_mean=mean,raw_scale=scale,qwen_mean=scaler.mean_,qwen_scale=scaler.scale_)
    return tensors,records,manifest,scalers

def build_model(arm,config):
    import torch
    from torch import nn
    class Model(nn.Module):
        def __init__(self):
            super().__init__();w=config['width'];k=config['kernel'];ds=config['dilation']
            self.layers=nn.ModuleList([nn.Conv1d(61 if i==0 else w,w,k,padding=d*(k//2),dilation=d,bias=False) for i,d in enumerate(ds)])
            self.drop=nn.Dropout(config['dropout']);pooled=w*(8 if config['thirds'] else 2)
            self.branch_width=None
            if arm!='raw_only':
                dim=7680 if arm=='fusion' else 3050
                # MLP dim->width->128 with matched parameter budget.
                self.branch_width=512 if arm=='fusion' else round(512*(7680+129)/(3050+129))
                self.branch=nn.Sequential(nn.Linear(dim,self.branch_width),nn.LayerNorm(self.branch_width),nn.GELU(),nn.Dropout(.3),nn.Linear(self.branch_width,128),nn.GELU())
            self.output=nn.Linear(pooled+(128 if arm!='raw_only' else 0),7)
        def forward(self,x,mask,q):
            h=x.transpose(1,2);valid=mask[:,None,:]
            for layer in self.layers:h=layer(h).relu()*valid
            def pool(section):
                return [((h*section).sum(2)/section.sum(2).clamp_min(1)),h.masked_fill(~section,0).amax(2)]
            vectors=pool(valid)
            if config['thirds']:
                section=3*torch.arange(mask.shape[1],device=x.device)[None,None,:]//valid.sum(2,keepdim=True).clamp_min(1)
                for i in range(3):vectors+=pool(valid&(section==i))
            vector=self.drop(torch.cat(vectors,1))
            if arm!='raw_only':vector=torch.cat([vector,self.branch(q if arm=='fusion' else x.flatten(1))],1)
            return self.output(vector)
    return Model()

def select_configs(searches):
    selected={}
    for arm in ARMS:
        rows=[r for report in searches for r in report['runs'] if r['arm']==arm]
        if len(rows)!=len(CONFIGS) or len({r['config']['name'] for r in rows})!=len(CONFIGS):
            raise ValueError('need exactly all twelve search configurations per arm')
        selected[arm]=max(sorted(rows,key=lambda r:next(i for i,c in enumerate(CONFIGS) if c['name']==r['config']['name'])),key=lambda r:r['validation']['macro_f1'])['config']
    return selected

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','bundle','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--phase',choices=['search','confirm','report'],required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2)
    p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=80);p.add_argument('--patience',type=int,default=15)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if not 0<=args.shard<args.shards:raise ValueError('invalid shard')
    if args.phase=='report':
        reports=[json.loads((args.output/f'confirm_{i}/results.json').read_text()) for i in range(args.shards)]
        if not all(r.get('complete') for r in reports):raise ValueError('confirmation unfinished')
        runs=[row for r in reports for row in r['runs']]
        summary={}
        for arm in ARMS:
            rows=[r for r in runs if r['arm']==arm]
            if len(rows)!=5 or {r['seed'] for r in rows}!=set(range(42,47)):raise ValueError('missing seeds')
            summary[arm]={split:{m:dict(mean=float(np.mean([r[split][m] for r in rows])),std=float(np.std([r[split][m] for r in rows],ddof=1))) for m in ('accuracy','macro_f1')} for split in ('validation','test')}
        paired={}
        for control in ('raw_only','raw_plus_raw_mlp'):
            diffs=[next(r['test']['macro_f1'] for r in runs if r['arm']=='fusion' and r['seed']==s)-next(r['test']['macro_f1'] for r in runs if r['arm']==control and r['seed']==s) for s in range(42,47)]
            paired[control]=dict(seeds=list(range(42,47)),fusion_minus_control=diffs,mean=float(np.mean(diffs)),std=float(np.std(diffs,ddof=1)),note='descriptive paired seed differences; not independent subject-level significance')
        atomic_json(args.output/'summary.json',dict(summary=summary,paired_test_differences=paired,runs=runs,selected=reports[0]['selected'],protocol=reports[0]['protocol']))
        print(json.dumps(summary),flush=True);return
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    folder=args.output/f'{args.phase}_{args.shard}'
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir();tensors,records,manifest,scalers=prepare(args.features,args.bundle)
    np.savez(folder/'scalers.npz',**scalers)
    selected=None
    if args.phase=='search':jobs=[(arm,c,42) for i,c in enumerate(CONFIGS) if i%args.shards==args.shard for arm in ARMS]
    else:
        searches=[json.loads((args.output/f'search_{i}/results.json').read_text()) for i in range(args.shards)]
        if not all(r.get('complete') for r in searches):raise ValueError('search incomplete')
        if any(r['feature_manifest']!=manifest for r in searches):raise ValueError('search feature provenance changed')
        selected=select_configs(searches)
        jobs=[j for i,j in enumerate((a,selected[a],s) for a in ARMS for s in range(42,47)) if i%args.shards==args.shard]
    report=dict(phase=args.phase,shard=args.shard,shards=args.shards,code_sha256=sha256(__file__),feature_manifest=manifest,selected=selected,runs=[],batch_size=64,epochs=args.epochs,patience=args.patience,weight_decay=.01,
        protocol='Full50point clips; original12CNN configs; train-only scaling; search seed42 selects config by VAL clip macroF1; confirmation five seeds use per-run bestVAL checkpoint then TEST; never select seeds/configs by TEST. Qwen chronological3window concatenation7680D. Raw=TSTM61channels.')
    atomic_json(folder/'results.json',report)
    def evaluate(model,split):
        model.eval();prob=[]
        with torch.no_grad():
            for start in range(0,len(tensors[split][0]),128):
                x,m,q,y=[t[start:start+128].to(args.device) for t in tensors[split]]
                prob.extend(model(x,m,q).softmax(1).cpu().tolist())
        return pool_clip_probabilities(records[split],prob)
    with threadpool_limits(limits=2):
        for arm,config,seed in jobs:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=build_model(arm,config).to(args.device)
            opt=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.01)
            row=dict(arm=arm,config=config,seed=seed,parameters=sum(p.numel() for p in model.parameters()),branch_width=model.branch_width,curve=[])
            best=-1;stale=0;beg=time.perf_counter();path=folder/f'{arm}_{config["name"]}_{seed}.pt'
            for epoch in range(1,args.epochs+1):
                model.train();loss_sum=0;n=0
                order=torch.randperm(len(tensors['train'][0]),generator=torch.Generator().manual_seed(seed+epoch))
                for ix in order.split(64):
                    x,m,q,y=[t[ix].to(args.device) for t in tensors['train']]
                    opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model(x,m,q),y)
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                    loss.backward();opt.step();loss_sum+=loss.item()*len(ix);n+=len(ix)
                val=evaluate(model,'val');val={k:v for k,v in val.items() if k!='predictions'}
                row['curve'].append(dict(epoch=epoch,loss=loss_sum/n,validation=val))
                if val['macro_f1']>best:
                    best=val['macro_f1'];stale=0;row.update(best_epoch=epoch,validation=val)
                    tmp=path.with_suffix('.tmp');torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,config=config,seed=seed,epoch=epoch,validation=val),tmp);tmp.replace(path)
                else:stale+=1
                print(json.dumps(dict(phase=args.phase,arm=arm,config=config['name'],seed=seed,epoch=epoch,val_f1=val['macro_f1'],best_epoch=row['best_epoch'])),flush=True)
                if stale>=args.patience:break
            row.update(seconds=time.perf_counter()-beg,checkpoint=path.name,checkpoint_sha256=sha256(path))
            report['runs'].append(row);atomic_json(folder/'results.json',report)
            del model,opt;torch.cuda.empty_cache()
        # All local validation checkpoint choices locked before confirmation TEST.
        report['validation_selection_complete']=True;atomic_json(folder/'results.json',report)
        if args.phase=='confirm':
            for row in report['runs']:
                model=build_model(row['arm'],row['config']).to(args.device)
                model.load_state_dict(torch.load(folder/row['checkpoint'],weights_only=True,map_location='cpu')['model'])
                row['test']=evaluate(model,'test');atomic_json(folder/'results.json',report)
                del model;torch.cuda.empty_cache()
    report['complete']=True;atomic_json(folder/'results.json',report)

if __name__=='__main__':main()
