"""Validate throughput candidates on actual longest TRAIN inputs, without jobs.

This is a stress/safety test, not average throughput or classification quality.
The frozen LLM remains in the complete forward/backward path. All candidates
see the same 32 stress examples, repeated for warmup and timed updates.
"""
import argparse
import gc
import json
from pathlib import Path
import random
import time

import numpy as np

from .benchmark import (adapter_snapshot,configure_checkpointing,optimizer_update,
    record_fingerprint,token_statistics,write_report)
from .data import CLASSES


def candidate_plan(benchmark,phase,memory_limit=70.,max_candidates=5):
    eligible=[r for r in benchmark['results'] if r['phase']==phase and r['status']=='ok'
              and r['peak_reserved_gib']<=memory_limit]
    eligible.sort(key=lambda r:r['samples_per_second'],reverse=True)
    if not eligible:
        raise ValueError(f'No measured safe benchmark candidate for {phase}')
    plan=[]
    def add(batch,cp,reason,condition='always'):
        if any(r['microbatch']==batch and r['checkpointing']==cp for r in plan):
            return
        plan.append({'phase':phase,'microbatch':batch,'checkpointing':cp,
                     'reason':reason,'condition':condition,'grad_accum':32//batch})
    primary=eligible[0]
    add(primary['microbatch'],primary['checkpointing'],'benchmark winner')
    if phase=='classify':
        add(2,False,'probe checkpoint-off smaller microbatch')
        add(1,False,'fallback checkpoint-off microbatch one','off2_unsafe')
        close=next((r for r in eligible[1:] if r['checkpointing'] and
                    r['samples_per_second']>=.9*primary['samples_per_second']),None)
        if close:
            add(close['microbatch'],True,'close checkpoint-on runner-up')
    # If the representative winner cannot accommodate the actual longest
    # sequences, try measured candidates with smaller memory footprints.
    for row in sorted(eligible[1:],key=lambda r:r['peak_reserved_gib']):
        add(row['microbatch'],row['checkpointing'],'measured smaller-memory fallback','no_safe_result')
    return plan[:max_candidates]


def normalize_stress(payload,phase,channels,effective_batch=32):
    source=payload.get('records',payload.get('phases',payload))
    records=source.get(phase)
    if isinstance(records,dict):
        records=records.get('records')
    if not isinstance(records,list) or len(records)<effective_batch:
        raise ValueError(f'{phase} stress file needs at least {effective_batch} actual records')
    result=[]
    for original in records[:effective_batch]:
        row=dict(original)
        if row.get('split')!='train':
            raise ValueError('Stress validation may use only explicit TRAIN records')
        raw=np.asarray(row['values'],dtype=np.float32)
        valid=np.asarray(row.get('valid',np.isfinite(raw)),dtype=bool)
        indices=row['channel_indices']
        if (raw.ndim!=2 or valid.shape!=raw.shape or len(indices)!=raw.shape[1]
                or len(raw)<2 or not indices or min(indices)<0 or max(indices)>=len(channels)):
            raise ValueError('Invalid stress sensor shape, mask or channel indices')
        row.update(values=raw,valid=valid & np.isfinite(raw))
        if not row.get('clip_id'):
            raise ValueError('Stress record requires clip provenance')
        if phase=='classify':
            if not 0<=row['label']<len(CLASSES):
                raise ValueError('Stress class outside canonical labels')
            row['classes']=CLASSES
        elif not row.get('question') or not row.get('answer'):
            raise ValueError('Alignment stress requires actual QA text')
        result.append(row)
    return result


def should_run(candidate,results):
    phase_results=[r for r in results if r['phase']==candidate['phase']]
    if candidate['condition']=='no_safe_result':
        return not any(r['status']=='ok' for r in phase_results)
    if candidate['condition']=='off2_unsafe':
        return any(r['microbatch']==2 and not r['checkpointing']
                   and r['status'] in ('oom','over_memory_limit') for r in phase_results)
    return True


def stress_winners(results):
    winners={}
    for phase in sorted({r['phase'] for r in results}):
        safe=[r for r in results if r['phase']==phase and r['status']=='ok']
        if safe:
            stable=[r for r in safe if r['timing_stable']]
            best=max(stable or safe,key=lambda r:r['median_samples_per_second'])
            winners[phase]={k:best[k] for k in ('microbatch','grad_accum','checkpointing',
                'samples_per_second','median_samples_per_second','peak_reserved_gib',
                'peak_allocated_gib','timing_cv','timing_stable')}
    return winners


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--stress',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['both','align','classify'],default='both')
    p.add_argument('--llm')
    p.add_argument('--llm-kind',choices=['auto','qwen3_5_text'])
    p.add_argument('--chronos')
    p.add_argument('--data',type=Path,help='Schema fallback; defaults to benchmark data bundle')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--memory-limit-gib',type=float,default=70.)
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--max-candidates',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    return p


def main():
    args=parser().parse_args()
    if args.warmup<1 or args.steps<3 or not 1<=args.max_candidates<=8:
        raise ValueError('Require warmup>=1, steps>=3 and 1..8 candidates')
    benchmark=json.loads(args.benchmark.read_text(encoding='utf8'))
    payload=json.loads(args.stress.read_text(encoding='utf8'))
    settings=benchmark['args']
    channels=payload.get('channels',payload.get('metadata',{}).get('channels'))
    if channels is None:
        data=args.data or Path(settings['data'])
        channels=json.loads((data/'metadata.json').read_text(encoding='utf8'))['channels']
    if len(channels)!=61 or len(set(channels))!=61:
        raise ValueError('Expected canonical 61 channel stress schema')
    phases=['align','classify'] if args.phase=='both' else [args.phase]
    effective=32
    workloads={p:normalize_stress(payload,p,channels,effective) for p in phases}
    plans={p:candidate_plan(benchmark,p,args.memory_limit_gib,args.max_candidates) for p in phases}
    import torch
    from .model import ChronosEncoder,SensorLLM,load_language_model
    if not torch.cuda.is_available():
        raise RuntimeError('Stress throughput validation requires CUDA')
    torch.cuda.set_device(torch.device(args.device))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    load_started=time.perf_counter()
    backbone,head,tokenizer=load_language_model(args.llm or settings['llm'],args.device,
        torch.bfloat16,args.llm_kind or settings['llm_kind'],settings.get('attention','sdpa'))
    encoder=ChronosEncoder(args.chronos or settings['chronos'],args.device,torch.bfloat16)
    model=SensorLLM(backbone,head,tokenizer,encoder,channels,max_length=settings.get('max_length',4096))
    initial=adapter_snapshot(model)
    torch.cuda.synchronize()
    report={'args':vars(args),'benchmark_source':str(args.benchmark),'stress_source':str(args.stress),
        'stress_metadata':payload.get('metadata',{}),'plans':plans,'results':[],'winners':{},
        'quality_evaluation':False,'throughput_scope':'actual longest TRAIN stress inputs; not average workload rate',
        'device':torch.cuda.get_device_name(),'load_seconds':time.perf_counter()-load_started,
        'warmup_excluded':True,'effective_batch':effective,'sources':{}}
    write_report(args.output,report)
    for phase in phases:
        records=workloads[phase]
        model.set_stage(phase)
        stats=token_statistics(model,records)
        if stats['max_length']>model.max_length:
            raise ValueError(f'Actual {phase} TRAIN input exceeds context: {stats["max_length"]}')
        for row,count in zip(records,stats['lengths']):
            if row.get('token_count') is not None and row['token_count']!=count:
                raise ValueError(f'{phase}: census and actual tokenizer token counts disagree')
        report['sources'][phase]={'record_count':len(records),'fingerprint':record_fingerprint(records),
            'token_min':stats['min_length'],'token_max':stats['max_length'],'token_mean':stats['mean_length'],
            'datasets':sorted({r.get('dataset','unknown') for r in records}),'split':'train'}
        repeated=records*(args.warmup+max(args.steps,5))
        class_weights=None
        if phase=='classify':
            weights=payload.get('metadata',{}).get('class_weights')
            if weights is None:
                weights=benchmark['sources']['classify'].get('class_weights')
            if weights is not None:
                class_weights=torch.tensor(weights,dtype=torch.float32,device=model.device)
        for candidate in plans[phase]:
            if not should_run(candidate,report['results']):
                continue
            result=dict(candidate)
            result.update(effective_batch=effective,record_fingerprint=report['sources'][phase]['fingerprint'])
            optimizer=None
            try:
                torch.manual_seed(args.seed)
                torch.cuda.manual_seed_all(args.seed)
                model.load_adapter(initial)
                model.zero_grad(set_to_none=True)
                model.set_stage(phase)
                configure_checkpointing(model,candidate['checkpointing'])
                optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.002,weight_decay=0.)
                torch.cuda.reset_peak_memory_stats()
                for index in range(args.warmup):
                    optimizer_update(model,optimizer,repeated,index,candidate['microbatch'],effective,class_weights)
                torch.cuda.synchronize()
                warmup_allocated=torch.cuda.max_memory_allocated()/2**30
                warmup_reserved=torch.cuda.max_memory_reserved()/2**30
                torch.cuda.reset_peak_memory_stats()
                times,losses=[],[]
                for index in range(args.warmup,args.warmup+max(args.steps,5)):
                    # Three steady updates are sufficient if stable. Add at
                    # most two extra updates when noise or a late kernel compile
                    # makes the initial timings vary substantially.
                    if len(times)>=args.steps and (len(times)>=5 or np.std(times)/np.mean(times)<=.25):
                        break
                    torch.cuda.synchronize()
                    started=time.perf_counter()
                    losses.append(optimizer_update(model,optimizer,repeated,index,candidate['microbatch'],effective,class_weights))
                    torch.cuda.synchronize()
                    times.append(time.perf_counter()-started)
                allocated=max(warmup_allocated,torch.cuda.max_memory_allocated()/2**30)
                reserved=max(warmup_reserved,torch.cuda.max_memory_reserved()/2**30)
                elapsed=sum(times)
                cv=float(np.std(times)/np.mean(times))
                result.update(status='ok' if reserved<=args.memory_limit_gib else 'over_memory_limit',
                    update_seconds=times,timing_cv=cv,timing_stable=cv<=.25,
                    median_samples_per_second=effective/float(np.median(times)),
                    timed_updates=len(times),samples_per_second=effective*len(times)/elapsed,
                    supervised_answer_tokens_per_second=sum(stats['answer_tokens'])*len(times)/elapsed,
                    valid_input_tokens_per_second=sum(stats['input_tokens'])*len(times)/elapsed,
                    peak_allocated_gib=allocated,peak_reserved_gib=reserved,
                    gradient_checks_passed=True,losses=losses)
            except torch.cuda.OutOfMemoryError as error:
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
            report['winners']=stress_winners(report['results'])
            write_report(args.output,report)
            print(json.dumps(result),flush=True)
    report['complete']=True
    report['all_phases_have_safe_candidate']=all(p in report['winners'] for p in phases)
    report['all_phases_timing_stable']=all(report['winners'].get(p,{}).get('timing_stable',False) for p in phases)
    write_report(args.output,report)
    print('STRESS_WINNERS',json.dumps(report['winners']),flush=True)
    if not report['all_phases_have_safe_candidate']:
        raise RuntimeError('No stress-safe configuration for at least one phase')


if __name__=='__main__':
    main()
