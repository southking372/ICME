"""Choose a stage-2 arm using validation only, then test its saved checkpoint.

All alternative arms must finish with their validation-selected checkpoints.
Only the winning arm's model is loaded and evaluated on the test split.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np

from .benchmark import write_report
from .data import CLASSES,classification_windows,load_bundle
from .train import batches,bundle_signature,metrics


def select_validation_winner(paths):
    candidates=[]
    reference=None
    comparable=('dataset','signature','channels','classes','ruleset','window_points','stride','seed')
    for path in paths:
        path=Path(path)
        result=json.loads(path.read_text(encoding='utf8'))
        recipe=result.get('recipe',{})
        validation=result.get('selected_validation',{})
        score=validation.get('macro_f1')
        if (result.get('smoke_only') is not False or recipe.get('mode')!='classify'
                or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1):
            raise ValueError(f'{path}: require a completed non-smoke classifier with validation macro F1')
        if not isinstance(result.get('selected_epoch'),int) or result['selected_epoch']<1:
            raise ValueError(f'{path}: missing selected epoch')
        if reference is None:
            reference=recipe
        elif any(recipe.get(k)!=reference.get(k) for k in comparable):
            raise ValueError(f'{path}: candidate validation protocols or source signatures differ')
        candidates.append({'path':path,'result':result,'macro_f1':float(score)})
    if not candidates:
        raise ValueError('At least one candidate result is required')
    # Python max returns the first item on a tie, preserving the predeclared
    # A/B/C ordering. No test field participates in this comparison.
    return max(candidates,key=lambda row:row['macro_f1']),candidates


def verify_checkpoint(result,checkpoint,metadata,clips):
    recipe=result['recipe']
    saved=checkpoint.get('recipe',{})
    if checkpoint.get('stage')!='classify' or checkpoint.get('smoke_only') is not False:
        raise ValueError('Expected a non-smoke stage-2 classifier checkpoint')
    for key in ('mode','dataset','signature','channels','classes','ruleset','llm','chronos',
                'llm_kind','window_points','stride','seed','task_only','projector_lr'):
        actual=saved.get(key)
        expected=recipe.get(key)
        if key in ('llm','chronos'):
            actual,expected=str(actual),str(expected)
        if actual!=expected:
            raise ValueError(f'Checkpoint/result recipe mismatch: {key}')
    if recipe.get('classes')!=CLASSES or metadata['classes']!=CLASSES:
        raise ValueError('Canonical class order mismatch')
    if recipe.get('channels')!=metadata['channels'] or recipe.get('ruleset')!=metadata['ruleset']:
        raise ValueError('Checkpoint/bundle channel schema or ruleset mismatch')
    if len(metadata['channels'])!=61 or len(set(metadata['channels']))!=61:
        raise ValueError('Expected 61 distinct TSTM channels')
    if any(c['dataset']!=recipe['dataset'] for c in clips):
        raise ValueError('Unfiltered dataset in checkpoint verification')
    if bundle_signature(metadata,clips)!=recipe['signature']:
        raise ValueError('Dataset signature does not match selected checkpoint')
    if checkpoint.get('epoch')!=result['selected_epoch']:
        raise ValueError('Selected epoch differs between result and adapter checkpoint')
    history=checkpoint.get('history',[])
    if not history or history[-1].get('validation')!=result['selected_validation']:
        raise ValueError('Selected validation record differs from saved checkpoint')


def pool_clip_probabilities(records,probabilities):
    if len(records)!=len(probabilities):
        raise ValueError('Window/probability counts differ')
    groups=defaultdict(list)
    for record,probability in zip(records,probabilities):
        vector=np.asarray(probability,dtype=float)
        if (vector.shape!=(7,) or not np.isfinite(vector).all() or np.any(vector<0)
                or not np.isclose(vector.sum(),1.,atol=1e-5)):
            raise ValueError('Invalid seven-class probability vector')
        groups[record['clip_id']].append((record['label'],vector))
    predictions=[]
    for clip_id,rows in sorted(groups.items()):
        if len({row[0] for row in rows})!=1:
            raise ValueError('Conflicting labels within a clip')
        predictions.append({'clip_id':clip_id,'label':rows[0][0],
            'probabilities':np.mean([row[1] for row in rows],axis=0).tolist(),'n_windows':len(rows)})
    if not predictions:
        raise ValueError('Test split has no usable clips')
    result=metrics([r['label'] for r in predictions],[r['probabilities'] for r in predictions])
    result.update(n_clips=len(predictions),n_windows=len(records),predictions=predictions)
    return result


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--device',default='cuda:0')
    return p


def main():
    args=parser().parse_args()
    if args.batch_size<1:
        raise ValueError('batch-size must be positive')
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite evaluation: {args.output}')
    selected,candidates=select_validation_winner(args.results)
    result,recipe=selected['result'],selected['result']['recipe']
    adapter_path=selected['path'].parent/'adapter.pt'
    metadata,all_clips=load_bundle(Path(recipe['data']))
    clips=[c for c in all_clips if c['dataset']==recipe['dataset']]
    # Checkpoint deserialization and schema validation occur before allocating
    # any model on a GPU. All alternative arm selection is already complete.
    import torch
    checkpoint=torch.load(adapter_path,map_location='cpu',weights_only=False)
    verify_checkpoint(result,checkpoint,metadata,clips)
    test_clips=[c for c in clips if c['split']=='test']
    if not test_clips:
        raise ValueError('Selected dataset has no test clips')
    points=recipe['window_points']
    stride=recipe.get('stride') if recipe.get('stride') is not None else points//2
    windows=classification_windows(test_clips,points,stride)
    for row in windows:
        row['classes']=CLASSES
    from .model import ChronosEncoder,SensorLLM,load_language_model
    started=time.perf_counter()
    dtype=getattr(torch,recipe.get('dtype','bfloat16'))
    backbone,head,tokenizer=load_language_model(recipe['llm'],args.device,dtype,
        recipe['llm_kind'],recipe.get('attention','sdpa'))
    encoder=ChronosEncoder(recipe['chronos'],args.device,dtype)
    model=SensorLLM(backbone,head,tokenizer,encoder,metadata['channels'],max_length=recipe.get('max_length',4096))
    model.load_adapter(checkpoint['adapter'])
    model.set_stage('classify')
    model.requires_grad_(False)
    model.eval()
    lengths=[model.token_count(row) for row in windows]
    if max(lengths)>model.max_length:
        raise ValueError(f'Test input {max(lengths)} tokens exceeds context {model.max_length}; refusing truncation')
    if model.device.type=='cuda':
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    probabilities=[]
    with torch.no_grad():
        for batch in batches(windows,args.batch_size):
            probabilities.extend(model(batch).float().softmax(-1).cpu().tolist())
    test=pool_clip_probabilities(windows,probabilities)
    if model.device.type=='cuda':
        torch.cuda.synchronize(model.device)
    output={'selection':'highest selected_validation.macro_f1; ties use input order; no test-based arm selection',
        'chosen_result':str(selected['path']),'chosen_adapter':str(adapter_path),
        'selected_epoch':result['selected_epoch'],'selected_validation':result['selected_validation'],
        'recipe':recipe,'smoke_only':False,'candidates':[
            {'result':str(c['path']),'selected_epoch':c['result']['selected_epoch'],
             'validation_macro_f1':c['macro_f1']} for c in candidates],
        'test':test,'token_preflight':{'windows':len(windows),'max_tokens':max(lengths)},
        'runtime_seconds':time.perf_counter()-started}
    if model.device.type=='cuda':
        output.update(peak_allocated_gib=torch.cuda.max_memory_allocated(model.device)/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved(model.device)/2**30)
    if args.output.exists():
        raise FileExistsError(f'Evaluation output appeared during execution: {args.output}')
    write_report(args.output,output)
    print(json.dumps({'chosen_result':str(selected['path']),'test':{k:v for k,v in test.items() if k!='predictions'}}),flush=True)


if __name__=='__main__':
    main()
