"""Cache frozen SensorLLM features once, then train only its linear readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from .data import CLASSES,classification_windows,load_bundle
from .evaluate_classifier import pool_clip_probabilities
from .train import batches,bundle_signature,shuffled
from .benchmark import write_report


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(value,path):
    import torch
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary)
    temporary.replace(path)


def classifier_hash(classifier):
    digest=hashlib.sha256()
    for key,value in classifier.state_dict().items():
        digest.update(key.encode())
        # Lists avoid depending on the NumPy bridge of old CPU Torch builds.
        digest.update(np.asarray(value.detach().cpu().float().tolist(),dtype='<f4').tobytes())
    return digest.hexdigest()


def freeze_except_head(model):
    model.requires_grad_(False)
    model.eval()
    model.classifier.requires_grad_(True)
    expected={id(p) for p in model.classifier.parameters()}
    actual={id(p) for p in model.parameters() if p.requires_grad}
    if actual!=expected:
        raise AssertionError('Only classifier parameters may be trainable')


def extract_features(model,records,feature_batch_size,path,provenance,split):
    import torch
    lengths=[model.token_count(r) for r in records]
    if not lengths or max(lengths)>model.max_length:
        raise ValueError(f'{split}: empty split or input exceeds context; refusing truncation')
    model.eval()
    features=[]
    started=time.perf_counter()
    total=math.ceil(len(records)/feature_batch_size)
    with torch.no_grad():
        for index,batch in enumerate(batches(records,feature_batch_size),1):
            hidden=model(batch,return_features=True).detach().float().cpu()
            if hidden.ndim!=2 or len(hidden)!=len(batch) or not torch.isfinite(hidden).all():
                raise ValueError('Invalid frozen readout features')
            features.append(hidden)
            if index==1 or index%25==0 or index==total:
                elapsed=time.perf_counter()-started
                print(json.dumps({'phase':'feature_extraction','split':split,'batch':index,
                    'batches':total,'seconds':elapsed,'eta_seconds':elapsed/index*(total-index)}),flush=True)
    features=torch.cat(features)
    window_metadata=[{k:r[k] for k in ('clip_id','label','dataset','subject','split','start','end','channel_indices')} for r in records]
    payload={'features':features,'labels':torch.tensor([r['label'] for r in records],dtype=torch.long),
        'windows':window_metadata,'valid_sensor_masks':[torch.tensor(np.asarray(r['valid'],bool).tolist(),dtype=torch.bool) for r in records],
        'token_counts':lengths,'provenance':provenance,'split':split,'feature_dtype':'float32',
        'feature_transform':'none; last real hidden state from frozen model',
        'extraction_seconds':time.perf_counter()-started}
    atomic_torch_save(payload,path)
    payload['cache_file_sha256']=file_sha256(path)
    return payload


def head_update(classifier,optimizer,features,labels,index_batches,class_weights,device):
    import torch
    optimizer.zero_grad(set_to_none=True)
    loss_sum=0.
    for indices in index_batches:
        x=features[indices].to(device)
        y=labels[indices].to(device)
        loss=torch.nn.functional.cross_entropy(classifier(x).float(),y,weight=class_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite head loss')
        (loss/len(index_batches)).backward()
        loss_sum+=float(loss.detach())
    norm=torch.nn.utils.clip_grad_norm_(classifier.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return loss_sum/len(index_batches),float(norm)


def score_features(classifier,cache,device,batch_size=256):
    import torch
    classifier.eval()
    probabilities=[]
    with torch.no_grad():
        for features in cache['features'].split(batch_size):
            probabilities.extend(classifier(features.to(device)).float().softmax(-1).cpu().tolist())
    return pool_clip_probabilities(cache['windows'],probabilities)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--dataset',choices=['berd'],default='berd')
    p.add_argument('--alignment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--llm',required=True)
    p.add_argument('--chronos',required=True)
    p.add_argument('--llm-kind',choices=['auto','qwen3_5_text'],default='qwen3_5_text')
    p.add_argument('--feature-batch-size',type=int,default=16)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--grad-accum',type=int,default=4)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--window-points',type=int,default=32)
    p.add_argument('--stride',type=int,default=16)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--attention',default='sdpa')
    p.add_argument('--shuffle-buffer',type=int,default=1024)
    p.add_argument('--max-length',type=int,default=4096)
    return p


def main():
    args=parser().parse_args()
    if any(getattr(args,k)<1 for k in ('feature_batch_size','epochs','batch_size','grad_accum','shuffle_buffer')):
        raise ValueError('Counts must be positive')
    if args.output.exists():
        raise FileExistsError(args.output)
    metadata,all_clips=load_bundle(args.data)
    clips=[c for c in all_clips if c['dataset']==args.dataset]
    signature=bundle_signature(metadata,clips)
    import torch
    from .model import ChronosEncoder,SensorLLM,load_language_model
    aligned=torch.load(args.alignment,map_location='cpu',weights_only=False)
    if aligned.get('stage')!='align' or aligned.get('smoke_only') is not False:
        raise ValueError('Require a formal stage-1 alignment checkpoint')
    expected={'signature':signature,'channels':metadata['channels'],'classes':CLASSES,
        'ruleset':metadata['ruleset'],'llm':args.llm,'chronos':args.chronos,'llm_kind':args.llm_kind}
    for key,value in expected.items():
        saved=aligned['recipe'].get(key)
        if key in ('llm','chronos'):
            saved=str(saved)
        if saved!=value:
            raise ValueError(f'Alignment checkpoint mismatch: {key}')
    if any(c.get('smoke_only') for c in clips):
        raise ValueError('Formal frozen readout refuses smoke-only source clips')
    splits={s:[c for c in clips if c['split']==s] for s in ('train','val','test')}
    if any(not rows for rows in splits.values()):
        raise ValueError('Require nonempty train, val and test splits')
    args.output.mkdir(parents=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    started=time.perf_counter()
    backbone,head,tokenizer=load_language_model(args.llm,args.device,torch.bfloat16,args.llm_kind,args.attention)
    encoder=ChronosEncoder(args.chronos,args.device,torch.bfloat16)
    model=SensorLLM(backbone,head,tokenizer,encoder,metadata['channels'],max_length=args.max_length)
    print('Loaded frozen feature models in seconds:',round(time.perf_counter()-started,2),flush=True)
    initial={k:v.detach().clone() for k,v in model.classifier.state_dict().items()}
    initial_hash=classifier_hash(model.classifier)
    model.load_adapter(aligned['adapter'])
    model.classifier.load_state_dict(initial)
    model.set_stage('classify')
    model.requires_grad_(False)
    model.eval()
    if model.device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(model.device)
    provenance={'signature':signature,'alignment_sha256':file_sha256(args.alignment),
        'alignment_epoch':aligned['epoch'],'channels':metadata['channels'],'classes':CLASSES,
        'ruleset':metadata['ruleset'],'window_points':args.window_points,'stride':args.stride,
        'llm':args.llm,'chronos':args.chronos,'llm_kind':args.llm_kind}
    provenance['extraction_code_sha256']={name:file_sha256(Path(__file__).with_name(name))
        for name in ('model.py','data.py','frozen_readout.py')}
    recipe={**vars(args),'mode':'classify','dtype':'bfloat16','signature':signature,
        'channels':metadata['channels'],'classes':CLASSES,'ruleset':metadata['ruleset'],
        'frozen_readout':True,'projector_lr':0.,'task_only':False,
        'initial_classifier_sha256':initial_hash,'feature_provenance':provenance,
        'shuffle_policy':'same bounded Python shuffle as train.py, seed+epoch',
        'weight_decay':0.,'warmup_ratio':.03,'max_grad_norm':1.}
    write_report(args.output/'recipe.json',recipe)
    def records(split):
        rows=classification_windows(splits[split],args.window_points,args.stride)
        for row in rows:
            row['classes']=CLASSES
        return rows
    caches={}
    for split in ('train','val'):
        caches[split]=extract_features(model,records(split),args.feature_batch_size,
            args.output/f'features_{split}.pt',provenance,split)
    write_report(args.output/'feature_caches.json',{s:{'path':f'features_{s}.pt',
        'sha256':c['cache_file_sha256'],'provenance':provenance} for s,c in caches.items()})
    freeze_except_head(model)
    train=caches['train']
    counts=np.bincount(train['labels'].tolist(),minlength=7)
    inverse=1/np.maximum(counts,1)
    weights=torch.tensor((inverse/inverse.sum()).tolist(),device=model.device,dtype=torch.float32)
    parameters=list(model.classifier.parameters())
    print('Trainable head parameters:',sum(p.numel() for p in parameters),flush=True)
    optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=0.)
    updates=math.ceil(math.ceil(len(train['labels'])/args.batch_size)/args.grad_accum)
    total=updates*args.epochs
    warmup=math.ceil(total*.03)
    def scale(step):
        if step<warmup:
            return step/max(1,warmup)
        return max(0.,.5*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,scale)
    history,best,step=[],None,0
    training_started=time.perf_counter()
    def save(name,epoch):
        atomic_torch_save({'stage':'classify','adapter':model.adapter_state(),'recipe':recipe,
            'epoch':epoch,'optimizer_steps':step,'optimizer':optimizer.state_dict(),
            'scheduler':scheduler.state_dict(),'history':history,'smoke_only':False},args.output/name)
    for epoch in range(1,args.epochs+1):
        model.classifier.train()
        order=shuffled(iter(range(len(train['labels']))),args.seed+epoch,args.shuffle_buffer)
        losses=[]
        for group in batches(batches(order,args.batch_size),args.grad_accum):
            loss,norm=head_update(model.classifier,optimizer,train['features'],train['labels'],group,weights,model.device)
            losses.append(loss)
            scheduler.step()
            step+=1
            if step==1 or step%25==0:
                elapsed=time.perf_counter()-training_started
                print(json.dumps({'phase':'head_training','epoch':epoch,'step':step,'total_steps':total,
                    'loss':loss,'grad_norm':norm,'eta_seconds':elapsed/step*(total-step)}),flush=True)
        validation=score_features(model.classifier,caches['val'],model.device)
        entry={'epoch':epoch,'step':step,'train_loss':float(np.mean(losses)),
            'validation':{k:v for k,v in validation.items() if k!='predictions'}}
        history.append(entry)
        print(json.dumps(entry),flush=True)
        save('last.pt',epoch)
        if best is None or validation['macro_f1']>best:
            best=validation['macro_f1']
            save('adapter.pt',epoch)
    selected=torch.load(args.output/'adapter.pt',map_location='cpu',weights_only=False)
    model.load_adapter(selected['adapter'])
    # The test split is encoded only after validation has selected the head.
    test_cache=extract_features(model,records('test'),args.feature_batch_size,
        args.output/'features_test.pt',provenance,'test')
    test=score_features(model.classifier,test_cache,model.device)
    write_report(args.output/'feature_caches.json',{s:{'path':f'features_{s}.pt',
        'sha256':c['cache_file_sha256'],'provenance':provenance}
        for s,c in {**caches,'test':test_cache}.items()})
    result={'recipe':recipe,'history':history,'selected_epoch':selected['epoch'],
        'selected_validation':selected['history'][-1]['validation'],'smoke_only':False,'test':test,
        'extraction_seconds':{s:c['extraction_seconds'] for s,c in {**caches,'test':test_cache}.items()},
        'token_preflight':{s:{'windows':len(c['labels']),'max_tokens':max(c['token_counts'])}
            for s,c in {**caches,'test':test_cache}.items()},
        'runtime_seconds':time.perf_counter()-started,
        'trainable_parameters':sum(p.numel() for p in parameters)}
    if model.device.type=='cuda':
        result.update(peak_allocated_gib=torch.cuda.max_memory_allocated(model.device)/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved(model.device)/2**30)
    write_report(args.output/'results.json',result)
    print('FROZEN_READOUT_COMPLETE',json.dumps({k:v for k,v in test.items() if k!='predictions'}),flush=True)


if __name__=='__main__':
    main()
