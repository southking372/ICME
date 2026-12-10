"""Local/manual entry point only. This program never contacts a scheduler.

Use --mode inspect before loading any model. align and classify are separate
invocations, with a new model/optimizer for each corpus and trial.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from .data import CLASSES, classification_windows, load_bundle
from .qa import iter_alignment


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['inspect', 'align', 'classify'], required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--dataset', choices=['berd', 'kdae'], required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--alignment', type=Path)
    p.add_argument('--task-only', action='store_true',
                   help='Explicit stage-2 control: learn projector, new boundaries and head without alignment')
    p.add_argument('--projector-lr', type=float,
                   help='Stage-2 sensor-adapter learning rate; defaults to --lr (head rate)')
    p.add_argument('--defer-test', action='store_true',
                   help='Select checkpoints using validation only; evaluate the chosen experiment separately')
    p.add_argument('--run-label', default='')
    p.add_argument('--llm', default='/data/user/hfan870/icme27_llm/models/Qwen3.5-4B',
                   help='Local Qwen checkpoint; defaults to the verified HPC model')
    p.add_argument('--llm-kind', choices=['auto', 'qwen3_5_text'], default='qwen3_5_text',
                   help='Use auto for a complete plain Qwen3 checkpoint')
    p.add_argument('--chronos', default='amazon/chronos-t5-large')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    p.add_argument('--attention', default='sdpa')
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--resume-align', type=Path, help='Formal alignment checkpoint; epochs counts additional epochs')
    p.add_argument('--early-stop-patience', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--max-length', type=int, default=4096)
    p.add_argument('--align-min-points', type=int, default=5)
    p.add_argument('--align-max-points', type=int, default=50)
    p.add_argument('--qa-types', choices=['summary', 'both'], default='summary',
                   help='Alignment supervision; summary matches the upstream reader default')
    p.add_argument('--alignment-qa-cache', type=Path,
                   help='Fixed, uniformly sampled QA cache prepared before allocating a GPU')
    p.add_argument('--align-val-metric', choices=['token_loss', 'task_macro_loss'], default='token_loss',
                   help='Select best alignment by pooled answer-token CE or equal-weight task CE')
    p.add_argument('--align-sensor-check', type=int, default=0,
                   help='Per-task validation QA count for clean versus sensor-masked CE diagnostics')
    p.add_argument('--window-points', type=int, default=32,
                   help='TSTM adaptation: 3.2 seconds at 10 Hz, half-overlap by default')
    p.add_argument('--stride', type=int, default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--max-steps', type=int, default=0, help='Optimizer steps, for an explicitly invoked smoke run')
    p.add_argument('--limit-clips', type=int, default=0, help='Per split; smoke checks only')
    p.add_argument('--shuffle-buffer', type=int, default=1024)
    p.add_argument('--overwrite', action='store_true')
    return p


def batches(source, size):
    source = iter(source)
    while batch := list(itertools.islice(source, size)):
        yield batch


def shuffled(source, seed, buffer_size):
    rng = random.Random(seed)
    buffer = []
    for record in source:
        if len(buffer) < buffer_size:
            buffer.append(record)
        else:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = record
    rng.shuffle(buffer)
    yield from buffer


def metrics(labels, probabilities):
    labels = np.asarray(labels)
    predicted = np.asarray(probabilities).argmax(1)
    confusion = np.zeros((7, 7), dtype=int)
    np.add.at(confusion, (labels, predicted), 1)
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2 * confusion.diagonal(), denom, out=np.zeros(7), where=denom > 0)
    return {'accuracy': float(np.mean(labels == predicted)), 'macro_f1': float(f1.mean()),
            'per_class_f1': dict(zip(CLASSES, f1.tolist())), 'confusion': confusion.tolist()}


def bundle_signature(metadata, clips):
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for clip in sorted(clips, key=lambda r: r['id']):
        digest.update(json.dumps({k: clip[k] for k in ('id','subject','split','label')}, sort_keys=True).encode())
        digest.update(np.asarray(clip['values'], dtype='<f4').tobytes())
        digest.update(np.asarray(clip['valid'], dtype=bool).tobytes())
    return digest.hexdigest()


def optimizer_groups(model, mode, lr, projector_lr=None):
    """Keep head and adapter rates explicit, exhaustive, and free of duplicates."""
    if mode == 'align':
        groups = [{'name':'alignment', 'params':[p for p in model.parameters() if p.requires_grad], 'lr':lr}]
    else:
        sensor = [p for p in model.projector.parameters() if p.requires_grad]
        if model.boundaries.requires_grad:
            sensor.append(model.boundaries)
        groups = [{'name':'sensor_adapter','params':sensor,'lr':lr if projector_lr is None else projector_lr},
                  {'name':'classifier','params':[p for p in model.classifier.parameters() if p.requires_grad], 'lr':lr}]
    ids = [id(p) for group in groups for p in group['params']]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError('Optimizer groups must cover each trainable parameter exactly once')
    return groups


def main():
    args = parser().parse_args()
    if args.early_stop_patience < 0 or (args.resume_align and (args.mode != 'align' or args.alignment or args.max_steps or args.limit_clips)):
        raise ValueError('Resume is formal alignment only; patience must be nonnegative')
    if args.task_only and (args.mode != 'classify' or args.alignment is not None):
        raise ValueError('--task-only is stage-2 only and cannot be combined with --alignment')
    if args.lr <= 0 or (args.projector_lr is not None and args.projector_lr <= 0):
        raise ValueError('Learning rates must be positive')
    for name in ('epochs', 'batch_size', 'grad_accum', 'shuffle_buffer'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if args.max_steps < 0 or args.align_sensor_check < 0 or not 0 <= args.warmup_ratio < 1:
        raise ValueError('invalid step limit or warmup ratio')
    metadata, clips = load_bundle(args.data)
    clips = [c for c in clips if c['dataset'] == args.dataset]
    if not clips:
        raise ValueError('No clips for requested dataset')
    signature = bundle_signature(metadata, clips)
    qa_cache_manifest, cached_qa = None, None
    if args.alignment_qa_cache:
        if args.mode == 'classify' or args.limit_clips:
            raise ValueError('QA cache is for alignment/inspect and cannot be combined with limit-clips')
        from .qa_sampling import load_qa_cache
        qa_cache_manifest, cached_qa = load_qa_cache(args.alignment_qa_cache, metadata, clips)
        expected_tasks = ['summary'] if args.qa_types == 'summary' else ['analysis','summary']
        if sorted(qa_cache_manifest['qa_types']) != sorted(expected_tasks):
            raise ValueError('Prepared cache tasks do not match --qa-types')
    if args.limit_clips:
        clips = [r for split in ('train', 'val', 'test')
                 for r in [c for c in clips if c['split'] == split][:args.limit_clips]]
    splits = {s: [c for c in clips if c['split'] == s] for s in ('train', 'val', 'test')}
    if not splits['train']:
        raise ValueError('Training split is empty')
    stride = args.stride if args.stride is not None else args.window_points // 2
    def alignment(split):
        if cached_qa is not None:
            return iter(cached_qa.get(split, []))
        source = iter_alignment(splits[split], seed=args.seed, min_points=args.align_min_points,
                                max_points=args.align_max_points)
        return (r for r in source if args.qa_types == 'both' or r['task'] == 'summary')
    def windows(split):
        rows = classification_windows(splits[split], args.window_points, stride)
        for r in rows:
            r['classes'] = CLASSES
        return rows
    counts = {s: len(splits[s]) for s in splits}
    report = {'dataset': args.dataset, 'channels': len(metadata['channels']), 'clips': counts,
              'signature': signature, 'sample_rate': metadata['sample_rate'],
              'classification_windows': {s: len(windows(s)) for s in splits},
              'sensor_tokens_per_full_window': len(metadata['channels']) * (args.window_points + 3),
              'selection': 'best validation loss/macro F1 if supplied; otherwise fixed final epoch',
              'qa_templates': str(Path(__file__).with_name('templates.json'))}
    if qa_cache_manifest is not None:
        report['fixed_qa_cache'] = qa_cache_manifest
    print(json.dumps(report, indent=2), flush=True)
    if args.mode == 'inspect':
        sample = next(alignment('train'), None)
        if sample:
            print(json.dumps({k: sample[k] for k in ('clip_id', 'question','answer')}, ensure_ascii=False), flush=True)
        return
    if args.output is None:
        raise ValueError('--output is required for training')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.overwrite:
        raise FileExistsError('Output directory not empty; choose a new output or explicitly --overwrite')
    if args.mode == 'classify' and args.alignment is None and not args.task_only:
        raise ValueError('--alignment is required; random task-only mode is not implicit')
    import torch
    from .model import ChronosEncoder, SensorLLM, load_language_model
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dtype = getattr(torch, args.dtype)
    started = time.perf_counter()
    print('Loading language model:', args.llm, args.llm_kind, flush=True)
    backbone, head, tokenizer = load_language_model(args.llm, args.device, dtype, args.llm_kind, args.attention)
    for module in backbone.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    if args.checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    print('Loading frozen Chronos:', args.chronos, flush=True)
    encoder = ChronosEncoder(args.chronos, args.device, dtype)
    model = SensorLLM(backbone, head, tokenizer, encoder, metadata['channels'], max_length=args.max_length)
    initial_classifier_sha = hashlib.sha256(json.dumps(model.classifier.weight.detach().cpu().tolist(),
                                                        separators=(',',':')).encode()).hexdigest()
    print('Loaded models in seconds:', round(time.perf_counter()-started,2), flush=True)
    if model.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(model.device)
    recipe = {**vars(args), 'channels': metadata['channels'], 'classes': CLASSES,
              'ruleset': metadata['ruleset'], 'signature': signature,
              'initial_classifier_sha256':initial_classifier_sha,
              'initialization':'task_only' if args.task_only else ('aligned' if args.alignment else 'alignment_stage'),
              'boundary_policy':'trainable_task_only' if args.task_only else 'stage_default',
              'template_sha256': hashlib.sha256(Path(__file__).with_name('templates.json').read_bytes()).hexdigest()}
    if qa_cache_manifest is not None:
        recipe['fixed_qa_cache'] = qa_cache_manifest
    smoke_run = bool(args.max_steps or args.limit_clips or any(c.get('smoke_only') for c in clips))
    if args.alignment:
        saved = torch.load(args.alignment, map_location='cpu', weights_only=False)
        for key in ('channels', 'classes', 'ruleset', 'signature', 'llm', 'chronos', 'llm_kind'):
            if saved['recipe'][key] != recipe[key]:
                raise ValueError(f'Alignment checkpoint mismatch: {key}')
        if saved['stage'] != 'align':
            raise ValueError('Expected a stage-1 alignment checkpoint')
        smoke_run = smoke_run or saved.get('smoke_only', False)
        # Alignment does not train the classifier. Initialize each stage-2
        # trial's classifier from its own seed, not the alignment trial's seed.
        classifier_initial = {k:v.detach().clone() for k,v in model.classifier.state_dict().items()}
        model.load_adapter(saved['adapter'])
        model.classifier.load_state_dict(classifier_initial)
    resumed = None
    if args.resume_align:
        resumed = torch.load(args.resume_align,map_location='cpu',weights_only=False)
        if resumed.get('stage')!='align' or resumed.get('smoke_only') is not False:
            raise ValueError('Require formal alignment checkpoint')
        for key in ('channels','classes','ruleset','signature','llm','chronos','llm_kind',
                    'template_sha256','fixed_qa_cache','qa_types','batch_size','grad_accum','seed','align_val_metric'):
            if resumed['recipe'].get(key)!=recipe.get(key):
                raise ValueError(f'Resume checkpoint mismatch: {key}')
        model.load_adapter(resumed['adapter'])
        recipe['resume_epoch']=resumed['epoch']
        recipe['resume_policy']='Restore adapter and Adam; restart cosine schedule at requested lr over additional epochs'
    model.set_stage(args.mode)
    if args.task_only:
        # The released only-stage2 recipe learns the newly introduced channel
        # rows as well; aligned stage2 retains its learned, frozen boundary bank.
        model.boundaries.requires_grad_(True)
    is_align = args.mode == 'align'
    train_windows = [] if is_align else windows('train')
    # Count the exact tokenized prompt (including all channel statistics) before
    # the first update; no sequence is truncated to make an experiment fit.
    token_report = {}
    train_n = 0
    for split in ('train', 'val'):
        count, longest = 0, 0
        source = alignment(split) if is_align else (train_windows if split == 'train' else windows(split))
        for record in source:
            length = model.token_count(record, answer=is_align)
            if length > args.max_length:
                raise ValueError(f"{record['clip_id']}: {length} tokens > {args.max_length}; reduce window length explicitly")
            count += 1
            longest = max(longest, length)
        token_report[split] = {'examples':count, 'max_tokens':longest}
        if split == 'train':
            train_n = count
    print('Token preflight:', json.dumps(token_report), flush=True)
    recipe['token_preflight'] = token_report
    if not train_n:
        raise ValueError('No usable training examples')
    groups = optimizer_groups(model,args.mode,args.lr,args.projector_lr)
    parameters = [p for group in groups for p in group['params']]
    print('Trainable parameters:', sum(p.numel() for p in parameters), flush=True)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    if resumed:
        opt.load_state_dict(resumed['optimizer'])
        for group in opt.param_groups:
            group['lr']=args.lr;group['initial_lr']=args.lr
            group.setdefault('name','alignment')
    micro_batches = math.ceil(train_n / args.batch_size)
    steps_per_epoch = math.ceil(micro_batches / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    schedule_steps = total_steps
    warmup = math.ceil(total_steps * args.warmup_ratio)
    def lr_scale(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, schedule_steps-warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    class_weights = None
    if not is_align:
        counts_y = np.bincount([r['label'] for r in train_windows], minlength=7)
        inverse = 1 / np.maximum(counts_y, 1)
        class_weights = torch.tensor((inverse/inverse.sum()).tolist(), dtype=torch.float32, device=model.device)
    (args.output / 'recipe.json').write_text(json.dumps(recipe, default=str, indent=2), encoding='utf8')
    history, best, step = [], None, 0
    start_epoch=0
    if resumed:
        start_epoch=resumed['epoch'];step=resumed['optimizer_steps']
        history=list(resumed['history'])
        align_metric='loss' if args.align_val_metric=='token_loss' else 'task_macro_loss'
        best=-history[-1]['validation'][align_metric]
        total_steps+=step
    training_seconds = 0.0
    progress_step, progress_training_seconds = 0, 0.0
    progress_step=step
    checkpoint_path = args.output / 'adapter.pt'
    def save(epoch, filename='adapter.pt'):
        state = {'stage': args.mode, 'adapter': model.adapter_state(), 'recipe': recipe,
                 'epoch': epoch, 'optimizer_steps': step, 'optimizer': opt.state_dict(),
                 'scheduler': scheduler.state_dict(), 'history': history, 'smoke_only':smoke_run}
        destination = args.output / filename
        temp = destination.with_suffix('.tmp')
        torch.save(state, temp)
        temp.replace(destination)
    def evaluate(split):
        model.eval()
        if is_align:
            by_task = defaultdict(list)
            for record in alignment(split):
                by_task[record['task']].append(record)
            task_metrics, sensor_check, weighted, n = {}, {}, 0.0, 0
            def answer_loss(records):
                total, tokens_total = 0.0, 0
                for batch in batches(records, args.batch_size):
                    tokens = sum(len(model.answer_ids(r)) for r in batch)
                    total += model(batch).item() * tokens
                    tokens_total += tokens
                return total, tokens_total
            with torch.no_grad():
                for task, records in sorted(by_task.items()):
                    task_sum, task_tokens = answer_loss(records)
                    if task_tokens:
                        task_metrics[task] = {'loss':task_sum/task_tokens,
                                              'examples':len(records), 'answer_tokens':task_tokens}
                        weighted += task_sum
                        n += task_tokens
                    if args.align_sensor_check and split == 'val':
                        # Recreate the same fixed subset every epoch. The mask
                        # is a new array; cached training/validation rows stay intact.
                        chosen = random.Random(args.seed).sample(records,min(args.align_sensor_check,len(records)))
                        clean_sum, diagnostic_tokens = answer_loss(chosen)
                        masked = [{**r,'valid':np.zeros_like(r['valid'],dtype=bool)} for r in chosen]
                        masked_sum, masked_tokens = answer_loss(masked)
                        if diagnostic_tokens != masked_tokens:
                            raise AssertionError('Sensor masking changed answer supervision')
                        sensor_check[task] = {'examples':len(chosen),
                            'clean_loss':clean_sum/diagnostic_tokens,
                            'masked_loss':masked_sum/diagnostic_tokens,
                            'masked_minus_clean':(masked_sum-clean_sum)/diagnostic_tokens}
            return {'loss':weighted/n,
                    'task_macro_loss':float(np.mean([r['loss'] for r in task_metrics.values()])),
                    'by_task':task_metrics, 'sensor_check':sensor_check} if n else None
        groups = defaultdict(list)
        with torch.no_grad():
            for batch in batches(windows(split), args.batch_size):
                probabilities = model(batch).float().softmax(-1).cpu().tolist()
                for record, probability in zip(batch, probabilities):
                    groups[record['clip_id']].append((record['label'], probability))
        if not groups:
            return None
        predictions = [{'clip_id': key, 'label': rows[0][0],
                        'probabilities': np.mean([r[1] for r in rows], axis=0).tolist(),
                        'n_windows': len(rows)} for key, rows in sorted(groups.items())]
        result = metrics([r['label'] for r in predictions], [r['probabilities'] for r in predictions])
        result['predictions'] = predictions
        return result
    stopped = False
    stale=0;early_stopped=False
    if resumed:
        save(start_epoch)
    for epoch in range(start_epoch+1, start_epoch+args.epochs+1):
        source = alignment('train') if is_align else iter(train_windows)
        source = shuffled(source, args.seed+epoch, args.shuffle_buffer)
        model.train()
        summed, n_batches = 0.0, 0
        epoch_training_started = time.perf_counter()
        for group in batches(batches(source, args.batch_size), args.grad_accum):
            opt.zero_grad(set_to_none=True)
            for batch in group:
                if is_align:
                    loss = model(batch)
                else:
                    logits = model(batch)
                    labels = torch.tensor([r['label'] for r in batch], device=model.device)
                    loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=class_weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                (loss / len(group)).backward()
                summed += loss.item()
                n_batches += 1
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError('Nonfinite gradient norm')
            opt.step()
            scheduler.step()
            step += 1
            if step == 1 or step % 25 == 0:
                if model.device.type == 'cuda':
                    torch.cuda.synchronize(model.device)
                elapsed_training = training_seconds + time.perf_counter()-epoch_training_started
                seconds_per_step = (elapsed_training-progress_training_seconds)/max(1,step-progress_step)
                progress_step, progress_training_seconds = step, elapsed_training
                print(json.dumps({'epoch':epoch, 'step':step, 'loss': summed/n_batches,
                                  'grad_norm':float(grad_norm), 'lr':scheduler.get_last_lr()[0],
                                  'learning_rates':{g['name']:g['lr'] for g in opt.param_groups},
                                  'total_optimizer_steps':total_steps,
                                  'seconds_per_optimizer_step':seconds_per_step,
                                  'remaining_training_eta_seconds':seconds_per_step*(total_steps-step),
                                  'eta_excludes_validation_and_saving':True}), flush=True)
            if args.max_steps and step >= args.max_steps:
                stopped = True
                break
        training_seconds += time.perf_counter()-epoch_training_started
        # A capped smoke run never reports test results as a formal experiment.
        validation = None if stopped else evaluate('val')
        entry = {'epoch': epoch, 'step': step, 'train_loss': summed/max(1,n_batches),
                 'validation': {k:v for k,v in (validation or {}).items() if k != 'predictions'}}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        align_metric = 'loss' if args.align_val_metric == 'token_loss' else 'task_macro_loss'
        criterion = (-validation[align_metric] if is_align else validation['macro_f1']) if validation else None
        if stopped or criterion is None or best is None or criterion > best:
            save(epoch)
            stale=0
            if criterion is not None:
                best = criterion
        else:
            stale+=1
        save(epoch, 'last.pt')
        print(json.dumps({'epoch':epoch,'early_stop_stale':stale,'patience':args.early_stop_patience}),flush=True)
        if args.early_stop_patience and stale>=args.early_stop_patience:
            early_stopped=True
            break
        if stopped:
            break
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_adapter(saved['adapter'])
    result = {'recipe': recipe, 'history': history, 'selected_epoch':saved['epoch'],
              'stopped_epoch':epoch,'early_stopped':early_stopped,
              'smoke_only': smoke_run,
              'selected_validation':saved['history'][-1]['validation'],
              'test_deferred':args.defer_test,
              'test': None if smoke_run or is_align or args.defer_test else evaluate('test')}
    result['runtime_seconds'] = time.perf_counter()-started
    if model.device.type == 'cuda':
        result['peak_allocated_gib'] = torch.cuda.max_memory_allocated(model.device)/2**30
        result['peak_reserved_gib'] = torch.cuda.max_memory_reserved(model.device)/2**30
    (args.output / 'results.json').write_text(json.dumps(result, default=str, indent=2), encoding='utf8')
    print('Saved', checkpoint_path, flush=True)


if __name__ == '__main__':
    main()
