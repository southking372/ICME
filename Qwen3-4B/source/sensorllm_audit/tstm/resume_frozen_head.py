"""Continue a frozen linear readout using verified existing feature caches."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .benchmark import write_report
from .classical_readouts import verified_feature_path
from .data import CLASSES
from .evaluate_classifier import pool_clip_probabilities
from .frozen_readout import atomic_torch_save, file_sha256, head_update
from .train import batches, shuffled


def score(head, cache, device, weights):
    head.eval()
    probabilities=[]
    unweighted=weighted=denominator=0.
    with torch.no_grad():
        for start in range(0,len(cache['labels']),256):
            y=cache['labels'][start:start+256].to(device)
            logits=head(cache['features'][start:start+256].to(device)).float()
            probabilities.extend(logits.softmax(-1).cpu().tolist())
            unweighted+=torch.nn.functional.cross_entropy(logits,y,reduction='sum').item()
            weighted+=torch.nn.functional.cross_entropy(logits,y,weight=weights,reduction='sum').item()
            denominator+=weights[y].sum().item()
    result=pool_clip_probabilities(cache['windows'],probabilities)
    result.update(window_loss=unweighted/len(cache['labels']),weighted_window_loss=weighted/denominator)
    return result


def improves(score_value, best):
    return score_value > best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--lr',type=float,default=.0002)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.patience<1 or args.lr<=0:raise ValueError('positive patience/lr required')
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(4)
    source=torch.load(args.source/'last.pt',map_location='cpu',weights_only=False)
    old_best=torch.load(args.source/'adapter.pt',map_location='cpu',weights_only=False)
    recipe=source['recipe']
    if (source['stage']!='classify' or source['smoke_only'] is not False
            or not recipe.get('frozen_readout') or recipe['classes']!=CLASSES
            or args.max_epochs<=source['epoch']):
        raise ValueError('require formal frozen readout and a larger epoch limit')
    if (old_best.get('stage')!='classify' or old_best.get('smoke_only') is not False
            or old_best['epoch']>source['epoch'] or not old_best['recipe'].get('frozen_readout')
            or any(old_best['recipe'].get(k)!=recipe.get(k) for k in
                   ('signature','classes','channels','feature_provenance','seed','window_points','stride'))):
        raise ValueError('original best and last checkpoints are incompatible')
    manifest=json.loads((args.source/'feature_caches.json').read_text())
    caches={}
    def load(split):
        path=verified_feature_path(args.source,manifest[split])
        c=torch.load(path,map_location='cpu',weights_only=True)
        if (c['split']!=split or c['provenance']!=recipe['feature_provenance']
                or c['provenance']!=manifest[split]['provenance']
                or c['features'].shape!=(len(c['labels']),2560)
                or c['features'].dtype!=torch.float32 or not torch.isfinite(c['features']).all()
                or len(c['windows'])!=len(c['labels'])
                or any(w['split']!=split or w['label']!=int(y) for w,y in zip(c['windows'],c['labels']))):
            raise ValueError('cache does not match the source checkpoint')
        return c
    for split in ('train','val'):caches[split]=load(split)
    subjects={s:{(w['dataset'],w['subject']) for w in c['windows']} for s,c in caches.items()}
    if subjects['train']&subjects['val']:raise ValueError('subjects cross splits')
    head=torch.nn.Linear(2560,7,bias=False).to(args.device)
    head.load_state_dict(source['adapter']['classifier'])
    optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=0.)
    optimizer.load_state_dict(source['optimizer'])
    for group in optimizer.param_groups:
        group['lr']=args.lr;group['initial_lr']=args.lr
    counts=np.bincount(caches['train']['labels'].tolist(),minlength=7)
    inverse=1/np.maximum(counts,1)
    weights=torch.tensor(inverse/inverse.sum(),device=args.device,dtype=torch.float32)
    # Validate the original selected checkpoint before starting continuation.
    head.load_state_dict(old_best['adapter']['classifier'])
    initial_validation=score(head,caches['val'],args.device,weights)
    expected=old_best['history'][-1]['validation']['macro_f1']
    if abs(initial_validation['macro_f1']-expected)>1e-6:
        raise ValueError('original best validation score was not reproduced')
    head.load_state_dict(source['adapter']['classifier'])
    args.output.mkdir(parents=True)
    run_recipe={**recipe,'output':args.output,'resume_source':args.source,
        'source_last_sha256':file_sha256(args.source/'last.pt'),
        'source_best_sha256':file_sha256(args.source/'adapter.pt'),
        'continuation_lr':args.lr,'epochs':args.max_epochs,'patience':args.patience,
        'scheduler':'cosine restart at continuation_lr, zero warmup, across remaining epoch budget',
        'early_stop_metric':'VAL clip macro_f1, strictly greater; five consecutive non-improvements',
        'code_sha256':file_sha256(__file__),'feature_extraction_reused':True}
    write_report(args.output/'recipe.json',run_recipe)
    # Reuse the same immutable bytes without a second extraction or disk copy.
    # Hard links keep the new manifest valid under the contained-path verifier.
    for split in ('train','val','test'):
        cache_source=verified_feature_path(args.source,manifest[split])
        destination=args.output/manifest[split]['path']
        destination.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(cache_source,destination)
        except OSError:shutil.copy2(cache_source,destination)
    write_report(args.output/'feature_caches.json',manifest)
    history=copy.deepcopy(source['history'])
    selected=copy.deepcopy(old_best)
    selected['recipe']=run_recipe
    atomic_torch_save(selected,args.output/'adapter.pt')
    step=source['optimizer_steps'];best=expected;stale=0
    updates=math.ceil(math.ceil(len(caches['train']['labels'])/recipe['batch_size'])/recipe['grad_accum'])
    total=updates*(args.max_epochs-source['epoch']);local_step=0
    started=time.perf_counter()
    stopped=False
    for epoch in range(source['epoch']+1,args.max_epochs+1):
        head.train();losses=[]
        order=shuffled(iter(range(len(caches['train']['labels']))),recipe['seed']+epoch,recipe['shuffle_buffer'])
        for group in batches(batches(order,recipe['batch_size']),recipe['grad_accum']):
            lr=args.lr*.5*(1+math.cos(math.pi*local_step/total))
            for pg in optimizer.param_groups:pg['lr']=lr
            loss,_=head_update(head,optimizer,caches['train']['features'],caches['train']['labels'],group,weights,args.device)
            losses.append(loss);step+=1;local_step+=1
        validation=score(head,caches['val'],args.device,weights)
        entry=dict(epoch=epoch,step=step,train_loss=float(np.mean(losses)),lr=lr,
                   validation={k:v for k,v in validation.items() if k!='predictions'})
        history.append(entry)
        is_best=improves(validation['macro_f1'],best)
        if is_best:best=validation['macro_f1'];stale=0
        else:stale+=1
        # Keep the original frozen projector/boundary tensors for compatibility.
        payload={**source,'adapter':{**source['adapter'],'classifier':{k:v.detach().cpu().clone() for k,v in head.state_dict().items()}},
                 'recipe':run_recipe,'epoch':epoch,'optimizer_steps':step,'optimizer':optimizer.state_dict(),
                 'scheduler':None,'history':copy.deepcopy(history),'early_stop_stale':stale,
                 'continuation_updates':local_step}
        atomic_torch_save(payload,args.output/'last.pt')
        if is_best:
            selected=payload
            atomic_torch_save(payload,args.output/'adapter.pt')
        write_report(args.output/'progress.json',dict(epoch=epoch,best_epoch=selected['epoch'],best_macro_f1=best,
                    stale=stale,patience=args.patience,history=history))
        print(json.dumps({**entry,'stale':stale,'best_epoch':selected['epoch']}),flush=True)
        if stale>=args.patience:stopped=True;break
    # Reload the saved best, never the final epoch, for one TEST evaluation.
    selected=torch.load(args.output/'adapter.pt',map_location='cpu',weights_only=False)
    head.load_state_dict(selected['adapter']['classifier'])
    selected_validation=score(head,caches['val'],args.device,weights)
    caches['test']=load('test')
    test_subjects={(w['dataset'],w['subject']) for w in caches['test']['windows']}
    if test_subjects&(subjects['train']|subjects['val']):raise ValueError('test subjects overlap')
    test=score(head,caches['test'],args.device,weights)
    result=dict(recipe=run_recipe,history=history,selected_epoch=selected['epoch'],
                selected_validation=selected['history'][-1]['validation'],selected_validation_recomputed=selected_validation,
                initial_validation=initial_validation,stopped_epoch=epoch,early_stopped=stopped,
                patience=args.patience,test=test,smoke_only=False,trainable_parameters=17920,
                runtime_seconds=time.perf_counter()-started,feature_extraction_seconds=0.)
    write_report(args.output/'results.json',result)
    print('CACHED_HEAD_COMPLETE',json.dumps({k:v for k,v in result.items() if k in ('selected_epoch','stopped_epoch','early_stopped','runtime_seconds')}),flush=True)


if __name__=='__main__':main()
