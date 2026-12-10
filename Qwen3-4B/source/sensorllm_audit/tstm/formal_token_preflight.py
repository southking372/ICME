"""CPU-only exact tokenizer preflight, using actual model text methods via AST.

Never loads a model or imports Torch. Only formal train/validation records are
tokenized. Longest training QA descriptors permit deterministic memory stress.
"""
import argparse
import ast
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
import time
from types import MethodType, SimpleNamespace
import numpy as np
from .data import CLASSES, classification_windows, instance_normalize, load_bundle
from .qa import iter_alignment


def pure_methods(model_path, tokenizer, channels):
    tree = ast.parse(model_path.read_text(encoding='utf8'))
    wanted = {'text_parts', 'answer_ids', 'row_length'}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'text_ids']
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SensorLLM')
    functions += [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    namespace = {'np': np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(model_path), 'exec'), namespace)
    vocab = tokenizer.get_vocab()
    kind = 'llama3' if '<|start_header_id|>' in vocab else 'native' if tokenizer.chat_template else 'plain'
    proxy = SimpleNamespace(tokenizer=tokenizer, channels=channels, chat_kind=kind,
                            answer_end_id=vocab['<|eot_id|>'] if kind == 'llama3' else tokenizer.eos_token_id)
    for name in wanted:
        setattr(proxy, name, MethodType(namespace[name], proxy))
    return proxy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--counts-only', action='store_true')
    args = parser.parse_args()
    metadata, all_clips = load_bundle(args.data)
    clips = [c for c in all_clips if c['split'] in {'train', 'val'}]
    del all_clips
    if args.counts_only:
        counts = {}
        for dataset in ('berd', 'kdae'):
            for split in ('train', 'val'):
                selected = [c for c in clips if c['dataset'] == dataset and c['split'] == split]
                count = sum(1 for _ in iter_alignment(selected, seed=42, min_points=5, max_points=50))
                counts[f'{dataset}/{split}'] = count
                args.out.write_text(json.dumps(counts, indent=2), encoding='utf8')
                print(dataset, split, count, flush=True)
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model_path = Path(__file__).with_name('model.py')
    proxy = pure_methods(model_path, tokenizer, metadata['channels'])
    result = dict(tokenizer=args.tokenizer, chat_kind=proxy.chat_kind, window_points=32, stride=16,
                  alignment_min_points=5, alignment_max_points=50, alignment_seed=42,
                  test_tokenized=False, source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [model_path, Path(__file__).with_name('qa.py'), Path(__file__).with_name('templates.json')]},
                  classification={}, alignment={}, longest_train_qa={}, longest_train_classification={})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temporary = args.out.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2), encoding='utf8')
        temporary.replace(args.out)
    started = time.monotonic()
    def measure(records, stage, key):
        proxy.stage = stage
        histogram, top, total, pending = Counter(), [], 0, []
        def flush():
            nonlocal total
            if not pending:
                return
            # Tokenize complete actual instruction/question/answer strings independently,
            # matching text_ids(add_special_tokens=False). EOS is appended exactly once.
            texts = [text for _, parts in pending for text in parts]
            ids = tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)['input_ids']
            for index, (record, parts) in enumerate(pending):
                tokenized = ids[index * len(parts):(index + 1) * len(parts)]
                if stage == 'align':
                    tokenized[2] = tokenized[2] + [proxy.answer_end_id]
                length = proxy.row_length(record, tokenized)
                histogram[length] += 1
                total += 1
                if key.endswith('/train'):
                    fields = ['clip_id','channel_indices','start','end','task','question','answer'] if stage == 'align' else ['clip_id','channel_indices','start','end','label','classes','subject','dataset','split']
                    descriptor = {k:record[k] for k in fields}
                    descriptor.update(tokens=length, n_points=len(record['values']), generation_index=total-1)
                    item = (length, total, descriptor)
                    if len(top) < 32:
                        heapq.heappush(top, item)
                    elif item[:2] > top[0][:2]:
                        heapq.heapreplace(top, item)
            pending.clear()
            if total and total % 10240 == 0:
                print(f'{stage} {key}: {total} records, elapsed {time.monotonic()-started:.1f}s', flush=True)
        for record in records:
            record['classes'] = CLASSES
            raw = np.asarray(record['values'], dtype=np.float32)
            _, means, stds = instance_normalize(raw, record.get('valid'))
            instruction, question = proxy.text_parts(record, raw, means, stds)
            parts = [instruction, question]
            if stage == 'align':
                parts.append(record['answer'].strip() if proxy.chat_kind != 'plain' else ' ' + record['answer'])
            pending.append((record, parts))
            if len(pending) >= args.batch_size:
                flush()
        flush()
        count = sum(histogram.values())
        target, cumulative, p99 = int(np.ceil(count * .99)), 0, None
        for length in sorted(histogram):
            cumulative += histogram[length]
            if cumulative >= target:
                p99 = length
                break
        summary = dict(records=count, max=max(histogram, default=None), p99=p99,
                       over_4096=sum(n for length,n in histogram.items() if length > 4096),
                       elapsed_seconds=round(time.monotonic()-started, 1))
        result['classification' if stage == 'classify' else 'alignment'][key] = summary
        if top:
            result['longest_train_qa' if stage == 'align' else 'longest_train_classification'][key] = [item[2] for item in sorted(top, reverse=True)]
        save()
        print(stage, key, json.dumps(summary), flush=True)
    # Complete critical multi-channel classification census before alignment.
    for dataset in ('berd', 'kdae'):
        for split in ('train', 'val'):
            selected = [c for c in clips if c['dataset'] == dataset and c['split'] == split]
            measure(classification_windows(selected, 32, 16), 'classify', f'{dataset}/{split}')
    for dataset in ('berd', 'kdae'):
        for split in ('train', 'val'):
            selected = [c for c in clips if c['dataset'] == dataset and c['split'] == split]
            measure(iter_alignment(selected, seed=42, min_points=5, max_points=50), 'align', f'{dataset}/{split}')
    result['complete'] = True
    result['elapsed_seconds'] = round(time.monotonic()-started, 1)
    save()


if __name__ == '__main__':
    main()
