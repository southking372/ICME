"""Stage A: honest independent branch training (native bones and raw CNN).

Every fit trains from scratch on the joint caches, selects its checkpoint on VAL
only, and stores per-epoch VAL/TEST curves. No TEST label ever influences a
checkpoint, a configuration, or a seed.
"""
import json
import time
from pathlib import Path

import numpy as np

from sensorllm_audit.tstm.bone_peak_fusion import scores
from sensorllm_audit.tstm.classical_readouts import atomic_json, sha256
from sensorllm_audit.tstm.joint_train import load_cache
from .configs import BATCH, BONE_LR, EPOCHS, MAX_GRAD_NORM, WEIGHT_DECAY


class RawCNN:
    """Raw-motion CNN classifier: conv stack -> masked temporal mean|max pool -> linear.

    The frozen representation is the pooled vector, i.e. the input of the final
    linear layer (mirrors the historical strong_readout_search raw_only arm).
    """

    def __init__(self, config):
        import torch
        from torch import nn
        w = config['width']; k = config['kernel']
        self.torch = torch
        self.network = nn.Module()
        self.network.layers = nn.ModuleList(
            [nn.Conv1d(61 if i == 0 else w, w, k, padding=d * (k // 2), dilation=d, bias=False)
             for i, d in enumerate(config['dilation'])])
        self.network.dropout = nn.Dropout(config['dropout'])
        pooled = w * (8 if config['thirds'] else 2)
        self.network.output = nn.Linear(pooled, 7)
        self.pooled = pooled

    def pooled_vector(self, raw, mask):
        import torch
        h = raw.transpose(1, 2); valid = mask[:, None, :].to(h.dtype)
        for layer in self.network.layers:
            h = layer(h).relu() * valid
        mean = (h * valid).sum(2) / valid.sum(2).clamp_min(1)
        peak = h.masked_fill(~mask[:, None, :], 0).amax(2)
        return self.network.dropout(torch.cat([mean, peak], 1))

    def logits(self, raw, mask):
        return self.network.output(self.pooled_vector(raw, mask))

    def to(self, device):
        self.network = self.network.to(device); return self

    def parameters(self):
        return self.network.parameters()


def evaluate(model, row, batch, device, autocast_dtype, is_cnn):
    model_t = model.network if is_cnn else model
    model_t.eval(); out = []
    with _no_grad():
        for start in range(0, len(row['labels']), batch):
            sl = slice(start, start + batch)
            inputs = [row['tensors'][k][sl].to(device) for k in (('raw', 'mask') if is_cnn else ('skeleton',))]
            with _autocast(autocast_dtype):
                logits = (model.logits(*inputs) if is_cnn else model(*inputs))
            out.append(logits.float().softmax(1).cpu().numpy())
    prob = np.concatenate(out)
    f, a = scores(prob.argmax(1), row['labels'])
    return prob, dict(macro_f1=float(f), accuracy=float(a))


def _no_grad():
    import torch
    return torch.no_grad()


def _autocast(dtype):
    import torch
    return torch.autocast('cuda', dtype=dtype, enabled=dtype is not None)


def run_branch_fit(args, manifest, job, cache, device, autocast_dtype):
    """Train one bone_native or cnn_only fit; returns after result.json is complete."""
    import torch
    from sensorllm_audit.tstm import joint_models
    folder = args.output / job['id']; folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'result.json'
    mh = manifest_sha256(manifest)
    if result_path.exists():
        prior = json.loads(result_path.read_text())
        if prior.get('complete'):
            if prior['manifest_sha256'] != mh or sha256(folder / 'trajectory.npz') != prior['trajectory_sha256']:
                raise ValueError('resume provenance mismatch: ' + job['id'])
            return
    seed = job['seed']
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.startswith('cuda'):
        torch.cuda.set_device(device)  # force CUDA init; manual_seed_all alone is lazy
        torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats(device)
    is_cnn = job['arm'] == 'cnn_only'
    if is_cnn:
        model = RawCNN(job['config']).to(device)
        params = list(model.network.parameters()); lr = job['config']['lr']
    else:
        model = joint_models.build_joint(job['bone'], 'skeleton', None,
                                         cache['train']['skeleton'].shape[-1], job['dataset'],
                                         manifest['bone_root']).to(device)
        params = list(model.parameters()); lr = BONE_LR
    opt = torch.optim.AdamW(params, weight_decay=WEIGHT_DECAY, lr=lr)
    row = dict(job=job, manifest_sha256=mh, complete=False, lr=lr,
               parameters=sum(p.numel() for p in params), curve=[])
    valbest = -1.; testbest = -1.; valprobs = []; testprobs = []
    beg = time.perf_counter()
    proof = None
    atomic_json(args.output / f'worker_A_{args.worker}.json',
                dict(state='RUNNING', job=job['id'], time=time.time()))
    for epoch in range(1, EPOCHS + 1):
        model_t = model.network if is_cnn else model
        model_t.train()
        total = 0.; n = 0
        order = torch.randperm(len(cache['train']['labels']),
                               generator=torch.Generator().manual_seed(seed + epoch))
        for step, ix in enumerate(order.split(BATCH)):
            t = cache['train']['tensors']
            y = t['labels'][ix].to(device)
            opt.zero_grad(set_to_none=True)
            with _autocast(autocast_dtype):
                if is_cnn:
                    loss = torch.nn.functional.cross_entropy(
                        model.logits(t['raw'][ix].to(device), t['mask'][ix].to(device)), y)
                else:
                    loss = torch.nn.functional.cross_entropy(model(t['skeleton'][ix].to(device)), y)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            loss.backward()
            if proof is None:
                proof = sum(float(p.grad.detach().float().abs().sum()) for p in params if p.grad is not None)
                if not (np.isfinite(proof) and proof > 0):
                    raise AssertionError('missing branch gradient')
                row['gradient_proof'] = proof
            torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM); opt.step()
            total += float(loss) * len(ix); n += len(ix)
            if args.smoke and step == 1:
                break
        vp, vm = evaluate(model, cache['val'], BATCH, device, autocast_dtype, is_cnn)
        tp, tm = evaluate(model, cache['test'], BATCH, device, autocast_dtype, is_cnn)
        valprobs.append(vp); testprobs.append(tp)
        row['curve'].append(dict(epoch=epoch, train_loss=total / n, validation=vm, test=tm))

        def checkpoint(name):
            path = folder / name; tmp = path.with_suffix('.tmp')
            torch.save(dict(model={k: v.detach().cpu() for k, v in model_t.state_dict().items()},
                            job=job, epoch=epoch, manifest_sha256=mh), tmp)
            tmp.replace(path)
        if vm['macro_f1'] > valbest:
            valbest = vm['macro_f1']
            row.update(val_selected_epoch=epoch, val_selected_validation=vm, val_selected_test=tm)
            checkpoint('val_best.pt')
        if tm['macro_f1'] > testbest:
            testbest = tm['macro_f1']
            row.update(test_peak_epoch=epoch, test_peak=tm)
            checkpoint('test_peak.pt')
        row.update(final_epoch_test=tm, seconds=time.perf_counter() - beg)
        if device.startswith('cuda'):
            row['peak_reserved_mib'] = torch.cuda.max_memory_reserved(device) / 1024 ** 2
        atomic_json(result_path, row)
        print(json.dumps(dict(job=job['id'], epoch=epoch, val=vm, test=tm,
                              seconds=row['seconds'])), flush=True)
        if args.smoke:
            break
    tmp = folder / 'trajectory.tmp.npz'
    np.savez_compressed(tmp, val_probabilities=np.stack(valprobs),
                        test_probabilities=np.stack(testprobs),
                        epochs=np.arange(1, len(valprobs) + 1),
                        val_labels=cache['val']['labels'], test_labels=cache['test']['labels'],
                        val_clip_ids=cache['val']['clip_ids'], test_clip_ids=cache['test']['clip_ids'])
    tmp.replace(folder / 'trajectory.npz')
    row.update(complete=not args.smoke, smoke=bool(args.smoke),
               trajectory_sha256=sha256(folder / 'trajectory.npz'))
    atomic_json(result_path, row)
    del model, opt
    if device.startswith('cuda'):
        torch.cuda.empty_cache()


def manifest_sha256(manifest):
    import hashlib
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def stage_a_worker(args, manifest):
    """Shard stage-A jobs across workers; one cache per dataset per process."""
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(args.cpu_threads); torch.set_num_interop_threads(1)
    autocast = torch.bfloat16 if (manifest['amp_bfloat16'] and args.device.startswith('cuda')) else None
    with threadpool_limits(limits=args.cpu_threads):
        loaded = {}
        for index, job in enumerate(manifest['jobs']):
            if job['arm'] == 'frozen_head' or index % args.workers != args.worker:
                continue
            dataset = job['dataset']
            if dataset not in loaded:
                entry = manifest['caches'][dataset]
                if sha256(entry['path']) != entry['sha256']:
                    raise ValueError('cache changed: ' + dataset)
                loaded[dataset] = load_cache(entry['path'], torch)
            run_branch_fit(args, manifest, job, loaded[dataset], args.device, autocast)
            if args.smoke:
                break
    atomic_json(args.output / f'worker_A_{args.worker}.json',
                dict(state='STAGE_A_FINISHED', time=time.time()))
