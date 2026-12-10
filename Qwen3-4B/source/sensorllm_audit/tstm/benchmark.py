"""Measure the full frozen-LLM SensorLLM training path; never submits jobs.

Loads the real backbones once. Each candidate restores identical adapters and
uses a new optimizer, the same train-only examples, and effective batch 32.
Data preparation, Chronos, text rendering, full LLM, backward, gradient checks,
clipping and optimizer updates are inside measured updates; model loading and
warmup are outside. This benchmark does not evaluate prediction quality.
"""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from .data import CLASSES, classification_windows, instance_normalize, load_bundle
from .qa import iter_alignment


def reservoir(source, count, rng):
    selected = []
    seen = 0
    for seen, record in enumerate(source, 1):
        if len(selected) < count:
            selected.append(record)
        else:
            index = rng.randrange(seen)
            if index < count:
                selected[index] = record
    rng.shuffle(selected)
    return selected, seen


def representative_records(clips, phase, total, seed=42, window_points=32,
                           min_points=5, max_points=50):
    """Reservoir sampling within each corpus, then balanced corpus interleaving.

    Every source is a training clip. Short source pools may cycle; this is
    explicit in the report and identical across microbatch configurations.
    """
    train = [c for c in clips if c['split'] == 'train']
    corpora = sorted({c['dataset'] for c in train})
    if not corpora or total < 1 or phase not in ('align', 'classify'):
        raise ValueError('Need training clips, positive record count and a valid phase')
    by_id = {c['id']: c for c in train}
    pools, available = {}, {}
    for index, dataset in enumerate(corpora):
        source_clips = [c for c in train if c['dataset'] == dataset]
        source = (iter_alignment(source_clips, seed=seed, min_points=min_points, max_points=max_points)
                  if phase == 'align' else iter(classification_windows(source_clips, window_points, window_points//2)))
        pool, seen = reservoir(source, (total+len(corpora)-1)//len(corpora), random.Random(seed+index))
        if not pool:
            raise ValueError(f'No usable {phase} records for {dataset}')
        for record in pool:
            clip = by_id[record['clip_id']]
            record.update(dataset=dataset, subject=clip['subject'], split='train')
            if phase == 'classify':
                record['classes'] = CLASSES
        pools[dataset], available[dataset] = pool, seen
    selected = []
    for i in range(total):
        dataset = corpora[i % len(corpora)]
        pool = pools[dataset]
        selected.append(pool[(i//len(corpora)) % len(pool)])
    digest = hashlib.sha256()
    for record in selected:
        digest.update(json.dumps({k: record.get(k) for k in
            ('clip_id','dataset','subject','split','start','end','channel_indices','question','answer')},
            sort_keys=True).encode())
        digest.update(np.asarray(record['values'],dtype='<f4').tobytes())
    report = {'record_count': len(selected), 'fingerprint': digest.hexdigest(),
              'dataset_counts': dict(Counter(r['dataset'] for r in selected)),
              'available_records': available, 'source_split': 'train',
              'source_clip_count': len(train),
              'source_clip_lengths': {d: dict(Counter(len(c['values']) for c in train if c['dataset']==d)) for d in corpora},
              'selected_lengths': dict(Counter(len(r['values']) for r in selected)),
              'selected_subjects': {d: sorted({r['subject'] for r in selected if r['dataset']==d}) for d in corpora},
              'cycled_small_pool': {d: available[d] < sum(r['dataset']==d for r in selected) for d in corpora}}
    return selected, report


def update_batches(records, update_index, effective_batch, microbatch):
    if effective_batch < 1 or microbatch < 1 or effective_batch % microbatch:
        raise ValueError('microbatch must divide the positive effective batch')
    start = update_index*effective_batch
    group = records[start:start+effective_batch]
    if len(group) != effective_batch:
        raise ValueError('Not enough records for a complete optimizer update')
    return [group[i:i+microbatch] for i in range(0,effective_batch,microbatch)]


def adapter_snapshot(model):
    state = model.adapter_state()
    return {name: ({k:v.detach().cpu().clone() for k,v in part.items()} if isinstance(part,dict)
                   else part.detach().cpu().clone()) for name,part in state.items()}


def verify_encoder_batching(encoder, windows, atol=.05, rtol=.03):
    """Report actual per-element BF16 differences before benchmarking batching."""
    import torch
    batched = encoder.encode_many(windows)
    separate = [encoder(window) for window in windows]
    rows = []
    for actual,expected in zip(batched,separate):
        output,mask = actual
        baseline,reference_mask = expected
        if output.shape!=baseline.shape or not torch.equal(mask,reference_mask):
            raise AssertionError('Batched Chronos changed real sequence lengths or masks')
        difference = (output.float()-baseline.float()).abs()
        close = torch.isclose(output.float(),baseline.float(),atol=atol,rtol=rtol)
        rows.append({'shape':list(output.shape),'max_abs_diff':float(difference.max()),
            'mean_abs_diff':float(difference.mean()),'fraction_outside_tolerance':float((~close).float().mean()),
            'allclose':bool(close.all()),'masks_equal':True})
    report = {'atol':atol,'rtol':rtol,'windows':rows,'passed':all(r['allclose'] for r in rows)}
    if not report['passed']:
        raise AssertionError('Real Chronos batching equivalence failed: '+json.dumps(report))
    return report


def longest_classification_records(clips, model, count, window_points):
    """Stress long tokenized training inputs, balanced across selected corpora."""
    windows = classification_windows([c for c in clips if c['split']=='train'],window_points,window_points//2)
    corpora = sorted({r['dataset'] for r in windows})
    pools = {}
    for dataset in corpora:
        pool = [r for r in windows if r['dataset']==dataset]
        for row in pool:
            row['classes'] = CLASSES
        pools[dataset] = sorted(pool,key=lambda r:(-model.token_count(r),r['clip_id'],r['start']))
    if not corpora or any(not pool for pool in pools.values()):
        raise ValueError('No classification workload')
    result=[]
    for i in range(count):
        pool=pools[corpora[i%len(corpora)]]
        result.append(pool[(i//len(corpora))%len(pool)])
    return result


def record_fingerprint(records):
    digest=hashlib.sha256()
    for record in records:
        digest.update(json.dumps({k:record.get(k) for k in
            ('clip_id','dataset','subject','split','start','end','channel_indices','question','answer')},sort_keys=True).encode())
        digest.update(np.asarray(record['values'],dtype='<f4').tobytes())
    return digest.hexdigest()


def validate_gradients(model):
    import torch
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad and parameter.grad is not None:
            raise AssertionError(f'Frozen parameter acquired gradient: {name}')
    gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not gradients or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
        raise FloatingPointError('Missing or nonfinite trainable gradients')
    projector = [p.grad for p in model.projector.parameters() if p.grad is not None]
    if not projector or not bool(torch.stack([g.abs().max()>0 for g in projector]).any()):
        raise AssertionError('Projector gradient must be nonzero through frozen LLM')


def optimizer_update(model, optimizer, records, update_index, microbatch, effective_batch, class_weights=None):
    import torch
    group = update_batches(records,update_index,effective_batch,microbatch)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for batch in group:
        if model.stage == 'align':
            loss = model(batch)
        else:
            logits = model(batch)
            labels = torch.tensor([r['label'] for r in batch],device=model.device)
            loss = torch.nn.functional.cross_entropy(logits.float(),labels,weight=class_weights)
        (loss/len(group)).backward()
        losses.append(loss.detach())
    validate_gradients(model)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    optimizer.step()
    return float(torch.stack(losses).mean())


def configure_checkpointing(model, enabled):
    if enabled:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    else:
        model.backbone.gradient_checkpointing_disable()
    # Keep the same dropout-free training behavior in both candidates. eval()
    # would also disable checkpointing in many Transformers implementations.
    model.train()
    for module in model.backbone.modules():
        import torch
        if isinstance(module,torch.nn.Dropout):
            module.p = 0.


def token_statistics(model, records):
    counts = [model.token_count(r,answer=model.stage=='align') for r in records]
    input_counts = [model.token_count(r,answer=False) for r in records]
    answer_counts = [len(model.answer_ids(r)) if model.stage=='align' else 0 for r in records]
    missing = [int((~(np.isfinite(np.asarray(r['values'],float)) &
                      np.asarray(r.get('valid',np.ones_like(r['values'],dtype=bool)),bool))).sum()) for r in records]
    # Each missing sample occupies one masked sensor embedding. Boundary/EOS
    # and text tokens remain valid, and right-padding is excluded entirely.
    return {'lengths':counts,'input_tokens':[n-m for n,m in zip(input_counts,missing)],
            'answer_tokens':answer_counts,'min_length':min(counts),'max_length':max(counts),
            'mean_length':float(np.mean(counts))}


def summarize_candidates(results, memory_limit_gib=70.):
    winners = {}
    for phase in sorted({r['phase'] for r in results}):
        choices = [r for r in results if r['phase']==phase and r['status']=='ok'
                   and r['peak_reserved_gib']<=memory_limit_gib]
        if choices:
            best = max(choices,key=lambda r:r['samples_per_second'])
            winners[phase] = {k:best[k] for k in ('microbatch','grad_accum','checkpointing',
                'samples_per_second','peak_allocated_gib','peak_reserved_gib')}
    return winners


def write_report(path, report):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(report,indent=2,default=str),encoding='utf8')
    temporary.replace(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',choices=['both','berd','kdae'],default='both')
    p.add_argument('--phase',choices=['both','align','classify'],default='both')
    p.add_argument('--microbatches',type=int,nargs='+',default=[4,8,16,32])
    p.add_argument('--checkpointing',choices=['both','on','off'],default='both')
    p.add_argument('--effective-batch',type=int,default=32)
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--window-points',type=int,default=32)
    p.add_argument('--align-min-points',type=int,default=5)
    p.add_argument('--align-max-points',type=int,default=50)
    p.add_argument('--memory-limit-gib',type=float,default=70.)
    p.add_argument('--llm',required=True)
    p.add_argument('--llm-kind',choices=['auto','qwen3_5_text'],default='qwen3_5_text')
    p.add_argument('--chronos',required=True)
    p.add_argument('--alignment',type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--attention',default='sdpa')
    p.add_argument('--max-length',type=int,default=4096)
    p.add_argument('--seed',type=int,default=42)
    return p


def main():
    args = parser().parse_args()
    if args.warmup<1 or args.steps<3:
        raise ValueError('Require >=1 warmup and >=3 timed optimizer updates')
    microbatches = sorted(set(args.microbatches))
    if any(b<1 or args.effective_batch%b for b in microbatches):
        raise ValueError('Every microbatch must divide effective batch')
    import torch
    from .model import ChronosEncoder,SensorLLM,load_language_model
    if not torch.cuda.is_available() or not args.device.startswith('cuda'):
        raise RuntimeError('Real throughput benchmark requires CUDA; unit tests use CPU stand-ins')
    torch.cuda.set_device(torch.device(args.device))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    metadata,clips = load_bundle(args.data)
    clips = [c for c in clips if c['split']=='train' and (args.dataset=='both' or c['dataset']==args.dataset)]
    phases = ['align','classify'] if args.phase=='both' else [args.phase]
    rows,total = {},(args.warmup+args.steps)*args.effective_batch
    sources = {}
    for phase in phases:
        rows[phase],sources[phase] = representative_records(clips,phase,args.effective_batch,args.seed,
            args.window_points,args.align_min_points,args.align_max_points)
    load_start = time.perf_counter()
    backbone,head,tokenizer = load_language_model(args.llm,args.device,torch.bfloat16,args.llm_kind,args.attention)
    encoder = ChronosEncoder(args.chronos,args.device,torch.bfloat16)
    model = SensorLLM(backbone,head,tokenizer,encoder,metadata['channels'],max_length=args.max_length)
    if args.alignment:
        checkpoint = torch.load(args.alignment,map_location='cpu',weights_only=False)
        if checkpoint.get('stage')!='align' or checkpoint['recipe']['channels']!=metadata['channels']:
            raise ValueError('Expected compatible alignment checkpoint')
        model.load_adapter(checkpoint['adapter'])
    initial = adapter_snapshot(model)
    if 'classify' in phases:
        model.set_stage('classify')
        rows['classify'] = longest_classification_records(clips,model,args.effective_batch,args.window_points)
        sources['classify'].update(selection='longest exact-token training windows, balanced per corpus',
            fingerprint=record_fingerprint(rows['classify']),
            dataset_counts=dict(Counter(r['dataset'] for r in rows['classify'])),
            selected_subjects={d:sorted({r['subject'] for r in rows['classify'] if r['dataset']==d})
                for d in sorted({r['dataset'] for r in rows['classify']})},
            selected_lengths=dict(Counter(len(r['values']) for r in rows['classify'])))
    ordered=sorted(clips,key=lambda c:len(c['values']))
    checks=[]
    for clip,points,channels in ((ordered[0],17,2),(ordered[-1],31,3)):
        normalized,_,_=instance_normalize(clip['values'][:points,:channels],clip['valid'][:points,:channels])
        checks.append(normalized)
    equivalence=verify_encoder_batching(encoder,checks)
    for phase in phases:
        sources[phase]['updates_repeat_same_effective_batch'] = True
        sources[phase]['workload_records'] = args.effective_batch
        sources[phase]['timed_optimizer_updates'] = args.steps
        rows[phase] = rows[phase]*(args.warmup+args.steps)
    torch.cuda.synchronize()
    report = {'args':vars(args),'device':torch.cuda.get_device_name(),
              'device_total_gib':torch.cuda.get_device_properties(torch.device(args.device)).total_memory/2**30,
              'torch':torch.__version__,'load_seconds':time.perf_counter()-load_start,
              'sources':sources,'results':[],'winners':{},'quality_evaluation':False,
              'chronos_batch_equivalence':equivalence,
              'timing_includes':'normalization,text,Chronos,projector,full frozen LLM,backward,gradient checks,clip,AdamW',
              'warmup_excluded':True,'effective_batch':args.effective_batch}
    write_report(args.output,report)
    flags = [True,False] if args.checkpointing=='both' else [args.checkpointing=='on']
    for phase in phases:
        model.set_stage(phase)
        stats = token_statistics(model,rows[phase])
        if stats['max_length']>args.max_length:
            raise ValueError(f'{phase} example exceeds max length: {stats["max_length"]}')
        report['sources'][phase]['tokens'] = {k:v for k,v in stats.items() if not isinstance(v,list)}
        class_weights = None
        if phase=='classify':
            all_windows = classification_windows(clips,args.window_points,args.window_points//2)
            counts = np.bincount([r['label'] for r in all_windows],minlength=7)
            inverse = 1/np.maximum(counts,1)
            class_weights = torch.tensor((inverse/inverse.sum()).tolist(),dtype=torch.float32,device=model.device)
            report['sources'][phase]['class_weights'] = class_weights.cpu().tolist()
            report['sources'][phase]['source_window_class_counts'] = counts.tolist()
        for enabled in flags:
            oom_at = None
            for microbatch in microbatches:
                result = {'phase':phase,'checkpointing':enabled,'microbatch':microbatch,
                          'grad_accum':args.effective_batch//microbatch,'effective_batch':args.effective_batch,
                          'record_fingerprint':sources[phase]['fingerprint']}
                if oom_at is not None:
                    result.update(status='skipped_after_oom',oom_microbatch=oom_at)
                    report['results'].append(result)
                    write_report(args.output,report)
                    continue
                optimizer = None
                try:
                    torch.manual_seed(args.seed)
                    torch.cuda.manual_seed_all(args.seed)
                    model.load_adapter(initial)
                    model.zero_grad(set_to_none=True)
                    model.set_stage(phase)
                    configure_checkpointing(model,enabled)
                    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.002,weight_decay=0.)
                    torch.cuda.reset_peak_memory_stats()
                    for update in range(args.warmup):
                        optimizer_update(model,optimizer,rows[phase],update,microbatch,args.effective_batch,class_weights)
                    torch.cuda.synchronize()
                    warmup_allocated = torch.cuda.max_memory_allocated()/2**30
                    warmup_reserved = torch.cuda.max_memory_reserved()/2**30
                    torch.cuda.reset_peak_memory_stats()
                    elapsed,losses = [],[]
                    for update in range(args.warmup,args.warmup+args.steps):
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                        losses.append(optimizer_update(model,optimizer,rows[phase],update,microbatch,args.effective_batch,class_weights))
                        torch.cuda.synchronize()
                        elapsed.append(time.perf_counter()-started)
                    seconds = sum(elapsed)
                    selected = slice(args.warmup*args.effective_batch,total)
                    answer_tokens = sum(stats['answer_tokens'][selected])
                    input_tokens = sum(stats['input_tokens'][selected])
                    result.update(status='ok',update_seconds=elapsed,timed_seconds=seconds,
                        samples=args.steps*args.effective_batch,
                        samples_per_second=args.steps*args.effective_batch/seconds,
                        supervised_answer_tokens=answer_tokens,supervised_answer_tokens_per_second=answer_tokens/seconds,
                        valid_input_tokens=input_tokens,valid_input_tokens_per_second=input_tokens/seconds,
                        peak_allocated_gib=max(warmup_allocated,torch.cuda.max_memory_allocated()/2**30),
                        peak_reserved_gib=max(warmup_reserved,torch.cuda.max_memory_reserved()/2**30),
                        losses=losses,gradient_checks_passed=True)
                except torch.cuda.OutOfMemoryError as error:
                    oom_at = microbatch
                    result.update(status='oom',error=str(error).split('\n')[0])
                except Exception as error:
                    result.update(status='error',error=f'{type(error).__name__}: {error}')
                    report['results'].append(result)
                    write_report(args.output,report)
                    raise
                finally:
                    model.zero_grad(set_to_none=True)
                    del optimizer
                    gc.collect()
                    torch.cuda.empty_cache()
                report['results'].append(result)
                report['winners'] = summarize_candidates(report['results'],args.memory_limit_gib)
                write_report(args.output,report)
                print(json.dumps(result),flush=True)
    report['complete'] = True
    report['winners'] = summarize_candidates(report['results'],args.memory_limit_gib)
    write_report(args.output,report)
    print('WINNERS',json.dumps(report['winners']),flush=True)


if __name__=='__main__':
    main()
