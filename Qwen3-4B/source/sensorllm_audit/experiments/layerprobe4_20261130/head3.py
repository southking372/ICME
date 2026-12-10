"""Three-branch frozen head over bone/CNN/layer-Qwen features (frozen10 protocol)."""
import json
import time
from pathlib import Path

import numpy as np

from sensorllm_audit.tstm.bone_peak_fusion import scores
from sensorllm_audit.tstm.classical_readouts import atomic_json, sha256
from .configs import BATCH, EPOCHS, HEAD, MAX_GRAD_NORM, WEIGHT_DECAY


class Head3:
    """Same structure as the frozen10 head: per-branch 128 projection -> concat -> MLP."""

    def __init__(self, dims, cfg):
        import torch
        from torch import nn
        d = cfg['projection_dim']; drop = cfg['dropout']
        norm = (lambda w: nn.LayerNorm(w)) if cfg['layer_norm'] else (lambda w: nn.Identity())

        def projection(dim):
            return nn.Sequential(nn.Linear(dim, d), norm(d), nn.GELU(), nn.Dropout(drop))
        self.network = nn.Module()
        self.network.bone_projection = projection(dims[0])
        self.network.cnn_projection = projection(dims[1])
        self.network.qwen_projection = projection(dims[2])
        hidden = []
        width = 3 * d
        for h in cfg['hidden_dims']:
            hidden.extend((nn.Linear(width, h), norm(h), nn.GELU(), nn.Dropout(drop)))
            width = h
        self.network.fusion = nn.Sequential(*hidden, nn.Linear(width, 7))

    def forward(self, bone, cnn, qwen):
        import torch
        x = torch.cat([self.network.bone_projection(bone), self.network.cnn_projection(cnn),
                       self.network.qwen_projection(qwen)], 1)
        return self.network.fusion(x)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def to(self, device):
        self.network = self.network.to(device); return self

    def parameters(self):
        return self.network.parameters()


def head_splits(manifest, dataset, bone, layer, seed):
    """Load frozen bone/CNN features and the layer qwen means; every source pinned."""
    def pinned(entry):
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('frozen input changed: ' + entry['path'])
        return np.load(entry['path'])

    bone_npz = pinned(manifest['features'][f'{dataset}_native_bone_{bone}_s{seed}.npz'])
    cnn_npz = pinned(manifest['features'][f'{dataset}_cnn_{manifest["cnn_config"]}_s{seed}.npz'])
    qwen_npz = pinned(manifest['layer_features'][f'{dataset}_qwen_{layer}.npz'])
    cache = np.load(manifest['caches'][dataset]['path'], allow_pickle=False)
    if sha256(manifest['caches'][dataset]['path']) != manifest['caches'][dataset]['sha256']:
        raise ValueError('cache changed: ' + dataset)
    splits = {}
    for split in ('train', 'val', 'test'):
        splits[split] = dict(bone=bone_npz[split], cnn=cnn_npz[split],
                             qwen=qwen_npz[f'{split}_qwen_mean'],
                             labels=np.asarray(cache[f'{split}_labels'], dtype=np.int64))
        n = len(splits[split]['labels'])
        if any(len(splits[split][k]) != n for k in ('bone', 'cnn', 'qwen')):
            raise ValueError('frozen feature row mismatch')
    return splits


def run_head_fit(args, manifest, job, device):
    import torch
    folder = args.output / job['id']; folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'result.json'
    mh = manifest['manifest_sha256']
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
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)
    splits = head_splits(manifest, job['dataset'], job['bone'], job['layer'], seed)
    tensors = {s: {k: torch.from_numpy(v) for k, v in d.items()} for s, d in splits.items()}
    dims = [splits['train'][k].shape[1] for k in ('bone', 'cnn', 'qwen')]
    model = Head3(dims, HEAD).to(device)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=WEIGHT_DECAY, lr=.001)
    row = dict(job=job, manifest_sha256=mh, complete=False, layer=job['layer'],
               cnn_config=manifest['cnn_config'], branch_dims=dims,
               parameters=sum(p.numel() for p in model.parameters()), curve=[])
    autocast_dtype = torch.bfloat16 if device.startswith('cuda') else None
    valbest = -1.; testbest = -1.; valprobs = []; testprobs = []
    beg = time.perf_counter(); proof = None

    def evaluate(split):
        model.network.eval(); out = []
        with torch.no_grad():
            t = tensors[split]
            for start in range(0, len(t['labels']), BATCH):
                sl = slice(start, start + BATCH)
                with torch.autocast('cuda', dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    logits = model(t['bone'][sl].to(device), t['cnn'][sl].to(device), t['qwen'][sl].to(device))
                out.append(logits.float().softmax(1).cpu().numpy())
        prob = np.concatenate(out)
        f, a = scores(prob.argmax(1), splits[split]['labels'])
        return prob, dict(macro_f1=float(f), accuracy=float(a))

    atomic_json(args.output / f'worker_{args.worker}.json',
                dict(state='RUNNING', job=job['id'], time=time.time()))
    for epoch in range(1, EPOCHS + 1):
        model.network.train()
        total = 0.; n = 0
        order = torch.randperm(len(tensors['train']['labels']),
                               generator=torch.Generator().manual_seed(seed + epoch))
        for step, ix in enumerate(order.split(BATCH)):
            t = tensors['train']; y = t['labels'][ix].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=autocast_dtype, enabled=autocast_dtype is not None):
                loss = torch.nn.functional.cross_entropy(
                    model(t['bone'][ix].to(device), t['cnn'][ix].to(device), t['qwen'][ix].to(device)), y)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            loss.backward()
            if proof is None:
                proof = {name: sum(float(p.grad.detach().float().abs().sum()) for p in ps if p.grad is not None)
                         for name, ps in (('bone_projection', model.network.bone_projection.parameters()),
                                          ('cnn_projection', model.network.cnn_projection.parameters()),
                                          ('qwen_projection', model.network.qwen_projection.parameters()),
                                          ('fusion', model.network.fusion.parameters()))}
                if not all(np.isfinite(v) and v > 0 for v in proof.values()):
                    raise AssertionError('missing head gradient %r' % proof)
                row['gradient_proof'] = proof
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM); opt.step()
            total += float(loss) * len(ix); n += len(ix)
            if args.smoke and step == 1:
                break
        vp, vm = evaluate('val'); tp, tm = evaluate('test')
        valprobs.append(vp); testprobs.append(tp)
        row['curve'].append(dict(epoch=epoch, train_loss=total / n, validation=vm, test=tm))

        def checkpoint(name):
            path = folder / name; tmp = path.with_suffix('.tmp')
            torch.save(dict(model={k: v.detach().cpu() for k, v in model.network.state_dict().items()},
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
        atomic_json(result_path, row)
        print(json.dumps(dict(job=job['id'], epoch=epoch, val=vm, test=tm, seconds=row['seconds'])), flush=True)
        if args.smoke:
            break
    tmp = folder / 'trajectory.tmp.npz'
    np.savez_compressed(tmp, val_probabilities=np.stack(valprobs), test_probabilities=np.stack(testprobs),
                        epochs=np.arange(1, len(valprobs) + 1),
                        val_labels=splits['val']['labels'], test_labels=splits['test']['labels'])
    tmp.replace(folder / 'trajectory.npz')
    row.update(complete=not args.smoke, smoke=bool(args.smoke),
               trajectory_sha256=sha256(folder / 'trajectory.npz'))
    atomic_json(result_path, row)
    del model, opt


def worker(args, manifest):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(args.cpu_threads); torch.set_num_interop_threads(1)
    with threadpool_limits(limits=args.cpu_threads):
        for index, job in enumerate(manifest['jobs']):
            if index % args.workers != args.worker:
                continue
            run_head_fit(args, manifest, job, args.device)
            if args.smoke:
                break
    atomic_json(args.output / f'worker_{args.worker}.json',
                dict(state='WORKER_FINISHED', time=time.time()))
