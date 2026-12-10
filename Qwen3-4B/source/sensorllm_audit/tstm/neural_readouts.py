"""Neural ablations on frozen Qwen features and physical TSTM channels.

The raw arm consumes 61 derived physical channels, not the original skeleton.
All preprocessing is trained on TRAIN only. TEST inference starts only after
every requested run has saved its validation-selected checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
from .classical_readouts import atomic_json, load_features, sha256
from .data import CLASSES, classification_windows, load_bundle
from .evaluate_classifier import pool_clip_probabilities
from .train import bundle_signature

ARMS=['qwen_only','raw_only','fusion','raw_plus_raw_mlp','raw_plus_stats']


def match_raw_windows(metadata, clips, caches):
    provenance=caches['train']['provenance']
    dataset=caches['train']['windows'][0]['dataset']
    clips=[c for c in clips if c['dataset']==dataset]
    if (bundle_signature(metadata,clips)!=provenance['signature']
            or metadata['channels']!=provenance['channels'] or metadata['classes']!=provenance['classes']
            or metadata['ruleset']!=provenance['ruleset']):
        raise ValueError('raw bundle and frozen feature provenance differ')
    result={}
    keys=('clip_id','label','dataset','subject','split','start','end','channel_indices')
    for split in ('train','val','test'):
        expected=classification_windows([c for c in clips if c['split']==split],
                                         provenance['window_points'],provenance['stride'])
        if len(expected)!=len(caches[split]['windows']):
            raise ValueError('raw/feature window counts differ')
        for raw,cached in zip(expected,caches[split]['windows']):
            if any(raw[k]!=cached[k] for k in keys):
                raise ValueError('raw/feature window order, time, label, or split mismatch')
        result[split]=dict(values=np.stack([r['values'] for r in expected]).astype(np.float32),
                           valid=np.stack([r['valid'] for r in expected]).astype(bool))
    return clips,result


def raw_statistics(clips):
    """Each original training observation contributes once, before window overlap."""
    train=[c for c in clips if c['split']=='train']
    if not train:raise ValueError('empty raw training split')
    x=np.concatenate([np.where(c['valid'],c['values'],np.nan) for c in train]).astype(np.float64)
    count=np.isfinite(x).sum(0)
    mean=np.divide(np.nansum(x,0),count,out=np.zeros(x.shape[1]),where=count>0)
    variance=np.divide(np.nansum((x-mean)**2,0),count,out=np.zeros_like(mean),where=count>0)
    scale=np.sqrt(variance);scale[scale<1e-8]=1
    return mean.astype(np.float32),scale.astype(np.float32)


def normalize_raw(values,valid,mean,scale):
    observed=np.asarray(valid,bool)&np.isfinite(values)
    normalized=np.where(observed,(values-mean)/scale,0).astype(np.float32)
    return normalized,observed.any(axis=2)


def window_statistics(values,valid):
    observed=np.asarray(valid,bool)&np.isfinite(values)
    x=np.asarray(values,np.float64);count=observed.sum(1)
    mean=np.divide(np.where(observed,x,0).sum(1),count,out=np.zeros_like(count,dtype=float),where=count>0)
    variance=np.divide(np.where(observed,x-mean[:,None,:],0).__pow__(2).sum(1),count,
                       out=np.zeros_like(mean),where=count>0)
    return np.concatenate((mean,np.sqrt(variance)),axis=1).astype(np.float32)


def build_model(arm,feature_dim=2560,channels=61,points=32,dropout=.3):
    import torch
    from torch import nn
    if arm not in ARMS:raise ValueError(arm)
    class DenseResidual(nn.Module):
        def __init__(self,a,b):
            super().__init__();self.main=nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.GELU(),nn.Dropout(dropout))
            self.skip=nn.Linear(a,b,bias=False) if a!=b else nn.Identity()
        def forward(self,x):return self.main(x)+self.skip(x)
    def mlp(dim,width=512):
        return nn.Sequential(nn.Linear(dim,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(dropout),
                             DenseResidual(width,256),DenseResidual(256,128))
    class TemporalResidual(nn.Module):
        def __init__(self,a,b):
            super().__init__();self.conv=nn.Conv1d(a,b,5,padding=2);self.norm=nn.LayerNorm(b)
            self.skip=nn.Conv1d(a,b,1,bias=False) if a!=b else nn.Identity();self.drop=nn.Dropout(dropout)
        def forward(self,x,mask):
            y=self.norm(self.conv(x).transpose(1,2)).transpose(1,2)
            return (self.drop(torch.nn.functional.gelu(y))+self.skip(x))*mask[:,None,:]
    class Readout(nn.Module):
        def __init__(self):
            super().__init__();self.arm=arm
            if arm in {'qwen_only','fusion'}:self.qwen=mlp(feature_dim)
            if arm!='qwen_only':
                self.temporal=nn.ModuleList([TemporalResidual(channels,128),TemporalResidual(128,128),TemporalResidual(128,256)])
                self.raw_projection=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(dropout))
            # Match the flattened physical branch's parameter budget to the Qwen
            # branch using input dimensions alone, without consulting outcomes.
            self.raw_flat_width=round(512*(feature_dim+515)/(points*channels+515))
            if arm=='raw_plus_raw_mlp':self.raw_flat=mlp(points*channels,self.raw_flat_width)
            if arm=='raw_plus_stats':self.stats=nn.Sequential(nn.Linear(channels*2,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(dropout),DenseResidual(128,128))
            combined=256 if arm in {'fusion','raw_plus_raw_mlp','raw_plus_stats'} else 128
            self.head=nn.Sequential(nn.Linear(combined,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,7))
        def forward(self,qwen,raw,mask,stats=None):
            branches=[]
            if self.arm in {'qwen_only','fusion'}:branches.append(self.qwen(qwen))
            if self.arm!='qwen_only':
                hidden=raw.transpose(1,2)*mask[:,None,:]
                for layer in self.temporal:hidden=layer(hidden,mask)
                pooled=hidden.sum(2)/mask.sum(1,keepdim=True).clamp_min(1)
                branches.append(self.raw_projection(pooled))
            if self.arm=='raw_plus_raw_mlp':branches.append(self.raw_flat(raw.flatten(1)))
            if self.arm=='raw_plus_stats':branches.append(self.stats(stats))
            return self.head(torch.cat(branches,1) if len(branches)>1 else branches[0])
    return Readout()


def select_arm_validation(runs,arms):
    means={arm:float(np.mean([r['best_validation']['macro_f1'] for r in runs if r['arm']==arm])) for arm in arms}
    return max(arms,key=lambda arm:means[arm]),means


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features',required=True,type=Path);parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--epochs',type=int,default=80);parser.add_argument('--patience',type=int,default=12)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args=parser.parse_args()
    if args.epochs<1 or args.patience<1:raise ValueError('positive epochs/patience required')
    if args.output.exists():raise FileExistsError(args.output)
    import torch
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('requested CUDA unavailable')
    args.output.mkdir(parents=True)
    started=time.perf_counter()
    with threadpool_limits(limits=4):
        caches,feature_manifest=load_features(args.features)
        metadata,clips=load_bundle(args.bundle);clips,raw=match_raw_windows(metadata,clips,caches)
        mean,scale=raw_statistics(clips)
        feature_scaler=StandardScaler().fit(caches['train']['features'])
        stats={split:window_statistics(raw[split]['values'],raw[split]['valid']) for split in ('train','val','test')}
        stats_scaler=StandardScaler().fit(stats['train'])
        scaler_path=args.output/'scalers.npz'
        np.savez(scaler_path,raw_mean=mean,raw_scale=scale,feature_mean=feature_scaler.mean_,feature_scale=feature_scaler.scale_,
                 statistics_mean=stats_scaler.mean_,statistics_scale=stats_scaler.scale_)
        points=raw['train']['values'].shape[1]
        settings=dict(feature_dim=caches['train']['features'].shape[1],channels=61,points=points,dropout=.3)
        report=dict(code_sha256=sha256(__file__),feature_manifest=feature_manifest,source_signature=bundle_signature(metadata,clips),
                    scaler_sha256=sha256(scaler_path),settings=settings,device=args.device,dtype='float32',threads=4,
                    optimizer={'name':'AdamW','lr':3e-4,'weight_decay':1e-3},batch_size=128,max_epochs=args.epochs,
                    patience=args.patience,seeds=args.seeds,arms=args.arms,runs=[],validation_selection_complete=False,
                    seed_std_ddof=1,batch_order='independent CPU Generator seeded seed+epoch; shared across arms',
                    raw_definition='TSTM 61 physical channels; not original skeleton',
                    protocol='Train-only scalers; same optimizer/epoch budget; best VAL clip macro F1 per run. Freeze every run before any TEST prediction.')
        atomic_json(args.output/'results.json',report)
        # CPU tensors; only mini-batches enter GPU, preserving shared GPU headroom.
        tensors={}
        for split in ('train','val','test'):
            z,mask=normalize_raw(raw[split]['values'],raw[split]['valid'],mean,scale)
            tensors[split]=(torch.from_numpy(feature_scaler.transform(caches[split]['features']).astype(np.float32)),
                            torch.from_numpy(z),torch.from_numpy(mask),torch.from_numpy(stats_scaler.transform(stats[split]).astype(np.float32)),
                            torch.from_numpy(caches[split]['labels']))
        del raw,clips
        def evaluate(model,split):
            model.eval();probabilities=[]
            with torch.no_grad():
                for a in range(0,len(tensors[split][0]),128):
                    q,r,m,s,_=tensors[split]
                    logits=model(q[a:a+128].to(args.device),r[a:a+128].to(args.device),m[a:a+128].to(args.device),s[a:a+128].to(args.device))
                    probabilities.extend(logits.softmax(1).cpu().tolist())
            return pool_clip_probabilities(caches[split]['windows'],probabilities)
        for arm in args.arms:
            for seed in args.seeds:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
                model=build_model(arm,**settings).to(args.device,dtype=torch.float32)
                if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats(args.device)
                optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
                run=dict(arm=arm,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                         raw_flat_width=getattr(model,'raw_flat_width',None),curve=[],best_epoch=None,best_validation=None)
                checkpoint=args.output/f'{arm}_seed{seed}.pt';best=-1.;stale=0;run_started=time.perf_counter()
                for epoch in range(1,args.epochs+1):
                    epoch_start=time.perf_counter();model.train();loss_sum=0.;seen=0
                    order=torch.randperm(len(tensors['train'][0]),generator=torch.Generator().manual_seed(seed+epoch))
                    for indices in order.split(128):
                        q,r,m,s,y=(t[indices].to(args.device) for t in tensors['train'])
                        optimizer.zero_grad(set_to_none=True);logits=model(q,r,m,s)
                        loss=torch.nn.functional.cross_entropy(logits,y)
                        if not torch.isfinite(loss):raise FloatingPointError('non-finite neural loss')
                        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                        loss_sum+=loss.item()*len(indices);seen+=len(indices)
                    validation=evaluate(model,'val')
                    entry=dict(epoch=epoch,train_loss=loss_sum/seen,validation={k:v for k,v in validation.items() if k!='predictions'},seconds=time.perf_counter()-epoch_start)
                    run['curve'].append(entry)
                    if validation['macro_f1']>best:
                        best=validation['macro_f1'];stale=0
                        run.update(best_epoch=epoch,best_validation=entry['validation'])
                        temporary=checkpoint.with_suffix('.tmp')
                        torch.save(dict(arm=arm,seed=seed,settings=settings,epoch=epoch,validation=entry['validation'],
                                        model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                                        scaler_sha256=report['scaler_sha256'],source_signature=report['source_signature']),temporary)
                        temporary.replace(checkpoint)
                    else:stale+=1
                    run['elapsed_seconds']=time.perf_counter()-run_started
                    atomic_json(args.output/f'{arm}_seed{seed}.json',run)
                    print(json.dumps({'arm':arm,'seed':seed,**entry,'best_epoch':run['best_epoch']}),flush=True)
                    if stale>=args.patience:break
                run.update(checkpoint=checkpoint.name,checkpoint_sha256=sha256(checkpoint),complete_validation=True)
                if args.device.startswith('cuda'):
                    run.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
                report['runs'].append(run);atomic_json(args.output/'results.json',report)
                del model,optimizer
                if torch.cuda.is_available():torch.cuda.empty_cache()
        report['validation_selection_complete']=True
        report['overall_arm_by_validation'],report['arm_mean_best_validation_macro_f1']=select_arm_validation(report['runs'],args.arms)
        atomic_json(args.output/'results.json',report)
        for run in report['runs']:
            checkpoint=torch.load(args.output/run['checkpoint'],map_location='cpu',weights_only=True)
            model=build_model(run['arm'],**settings).to(args.device,dtype=torch.float32)
            model.load_state_dict(checkpoint['model']);run['test']=evaluate(model,'test')
            atomic_json(args.output/'results.json',report);del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
        report['summary']={arm:{split:{metric:dict(mean=float(np.mean([r[split][metric] for r in report['runs'] if r['arm']==arm])),
                       std=float(np.std([r[split][metric] for r in report['runs'] if r['arm']==arm],ddof=1)) if len(args.seeds)>1 else None)
                 for metric in ('accuracy','macro_f1')} for split in ('best_validation','test')} for arm in args.arms}
        report.update(complete=True,elapsed_seconds=time.perf_counter()-started)
        atomic_json(args.output/'results.json',report)
        print('COMPLETE',report['elapsed_seconds'],flush=True)


if __name__=='__main__':main()
