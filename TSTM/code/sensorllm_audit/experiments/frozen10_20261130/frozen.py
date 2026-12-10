"""Stage B: freeze branches at their penultimate representations and train the head.

Extraction loads each fit's VAL-selected checkpoint, strips exactly the native
classification head (verified by explicit key assertions; no silent drops), and
stores TRAIN-standardized features. The head concatenates bone/CNN/Qwen
features, is selected on VAL, and evaluates TEST once per the predeclared rule.
"""
import json
import time
from pathlib import Path

import numpy as np

from sensorllm_audit.tstm.classical_readouts import atomic_json, sha256
from sensorllm_audit.tstm.bone_peak_fusion import scores
from .branches import manifest_sha256
from .configs import BATCH, EPOCHS, HEAD, MAX_GRAD_NORM, WEIGHT_DECAY

# Native classification-head parameters dropped when switching a bone from
# logits mode to penultimate-feature mode. Any other missing key is fatal.
EXPECTED_HEAD_KEYS = {
    'region-aware': {'network.fc.weight', 'network.fc.bias'},
    'stgcn-official': {'network.network.fcn.weight', 'network.network.fcn.bias'},
    'sstgcn-2s': {'network.joint_stream.fcn.weight', 'network.joint_stream.fcn.bias',
                  'network.bone_stream.fcn.weight', 'network.bone_stream.fcn.bias'},
}
CNN_HEAD_KEYS = {'output.weight', 'output.bias'}
ENCODER_PREFIX = 'skeleton_encoder.'


def load_bone_encoder(bone, num_nodes, dataset, bone_root, checkpoint_path):
    """Build the features-only bone encoder; load native weights strictly."""
    import torch
    from sensorllm_audit.tstm import joint_models
    encoder = joint_models.SkeletonFeatures(bone, num_nodes, dataset, bone_root, features_only=True)
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    raw = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    stripped = {}
    for key, value in raw.items():
        if not key.startswith(ENCODER_PREFIX):
            raise ValueError('unexpected non-encoder key in bone checkpoint: %s' % key)
        stripped[key[len(ENCODER_PREFIX):]] = value
    model_keys = set(encoder.state_dict())
    dropped = set(stripped) - model_keys
    if dropped != EXPECTED_HEAD_KEYS[bone]:
        raise ValueError('head-key mismatch for %s: dropped %r' % (bone, sorted(dropped)))
    encoder.load_state_dict({k: v for k, v in stripped.items() if k in model_keys}, strict=True)
    return encoder, ckpt.get('epoch')


def load_cnn_encoder(config, checkpoint_path):
    """Build the raw CNN; load the checkpoint, dropping exactly its output head."""
    from .branches import RawCNN
    import torch
    from torch import nn
    model = RawCNN(config)
    model.network.output = nn.Identity()  # encoder view: the head is stripped first
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    raw = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model_keys = set(model.network.state_dict())
    dropped = set(raw) - model_keys
    if dropped != CNN_HEAD_KEYS:
        raise ValueError('CNN head-key mismatch: dropped %r' % sorted(dropped))
    model.network.load_state_dict({k: v for k, v in raw.items() if k in model_keys}, strict=True)
    return model, ckpt.get('epoch')


def _forward_batches(module, forward_one, tensors_list, batch, device):
    import torch
    out = []
    with torch.no_grad():
        for start in range(0, len(tensors_list[0]), batch):
            chunks = [t[start:start + batch].to(device) for t in tensors_list]
            out.append(forward_one(*chunks).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def extract_bone(encoder, cache, device, batch=BATCH):
    encoder = encoder.to(device); encoder.eval()
    return {s: _forward_batches(encoder, encoder, [cache[s]['tensors']['skeleton']], batch, device)
            for s in ('train', 'val', 'test')}


def extract_cnn(model, cache, device, batch=BATCH):
    model.network = model.network.to(device); model.network.eval()
    return {s: _forward_batches(model.network, model.pooled_vector,
                                [cache[s]['tensors']['raw'], cache[s]['tensors']['mask']],
                                batch, device)
            for s in ('train', 'val', 'test')}


def standardize(feats):
    """TRAIN-fitted per-branch scaling; val/test are only transformed."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(feats['train'])
    return {s: scaler.transform(feats[s]).astype(np.float32) for s in feats}


class HeadModel:
    """Small MLP over projected frozen features (F08-mirroring structure)."""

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


def head_splits(manifest, features_dir, dataset, bone, cnn_config, seed):
    """Load frozen features + cached Qwen means + labels for one head fit."""
    cache = np.load(manifest['caches'][dataset]['path'], allow_pickle=False)
    bone_npz = np.load(Path(features_dir) / f'{dataset}_native_bone_{bone}_s{seed}.npz')
    cnn_npz = np.load(Path(features_dir) / f'{dataset}_cnn_{cnn_config}_s{seed}.npz')
    splits = {}
    for split in ('train', 'val', 'test'):
        splits[split] = dict(
            bone=bone_npz[split], cnn=cnn_npz[split],
            qwen=np.asarray(cache[f'{split}_qwen_mean'], dtype=np.float32),
            labels=np.asarray(cache[f'{split}_labels'], dtype=np.int64))
    for split in splits.values():
        n = len(split['labels'])
        if any(len(split[k]) != n for k in ('bone', 'cnn', 'qwen')):
            raise ValueError('frozen feature row mismatch')
    return splits


def run_head_fit(args, manifest, job, selection, device):
    """Train one frozen_head fit on the predeclared head architecture."""
    import torch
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
        torch.cuda.manual_seed_all(seed)
    splits = head_splits(manifest, args.output / 'features', job['dataset'],
                         job['bone'], selection['cnn_config'], seed)
    tensors = {s: {k: torch.from_numpy(v) for k, v in d.items()} for s, d in splits.items()}
    dims = [splits['train']['bone'].shape[1], splits['train']['cnn'].shape[1], splits['train']['qwen'].shape[1]]
    model = HeadModel(dims, HEAD).to(device)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=WEIGHT_DECAY, lr=.001)
    row = dict(job=job, manifest_sha256=mh, complete=False, cnn_config=selection['cnn_config'],
               branch_dims=dims, parameters=sum(p.numel() for p in model.parameters()), curve=[])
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

    atomic_json(args.output / f'worker_B_{args.worker}.json',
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


def extract_all(args, manifest):
    """Barrier step: verify stage A, apply the selection rule, extract features.

    Smoke mode relaxes completeness and extracts whatever fits exist, using the
    first declared CNN candidate as fallback. It exists only to exercise the
    checkpoint-stripping/standardization/serialization chain end to end.
    """
    import torch
    from .configs import SEEDS_FUSION, select_cnn_config, cnn_configs, BONES, DATASETS
    rows = []
    for path in sorted(args.output.glob('*/result.json')):
        r = json.loads(path.read_text())
        if r.get('complete') and r['job']['arm'] in ('bone_native', 'cnn_only'):
            if r['manifest_sha256'] != manifest_sha256(manifest):
                raise ValueError('stage A provenance mismatch: ' + str(path))
            rows.append(r)
    if args.smoke:
        winner = select_cnn_config(rows) or 'w48do'
        plan_bones = [(ds, bone, seed) for ds in DATASETS for bone in BONES for seed in SEEDS_FUSION
                      if (args.output / f'{ds}_{bone}_native_s{seed}' / 'val_best.pt').exists()]
        plan_cnn = [(ds, seed) for ds in DATASETS for seed in SEEDS_FUSION
                    if (args.output / f'{ds}_cnn_{winner}_s{seed}' / 'val_best.pt').exists()]
        selection = dict(cnn_config=winner, smoke=True,
                         note='smoke chain validation only; selection and features are incomplete')
    else:
        need_bones = len(DATASETS) * len(BONES) * len(SEEDS_FUSION)
        need_cnn = len(DATASETS) * 4 * len(SEEDS_FUSION)
        have_bones = sum(1 for r in rows if r['job']['arm'] == 'bone_native')
        have_cnn = sum(1 for r in rows if r['job']['arm'] == 'cnn_only')
        if (have_bones, have_cnn) != (need_bones, need_cnn):
            raise ValueError('stage A incomplete: bones %d/%d cnn %d/%d'
                             % (have_bones, need_bones, have_cnn, need_cnn))
        winner = select_cnn_config(rows)
        if winner is None:
            raise ValueError('selection rule produced no CNN winner')
        plan_bones = [(ds, bone, seed) for ds in DATASETS for bone in BONES for seed in SEEDS_FUSION]
        plan_cnn = [(ds, seed) for ds in DATASETS for seed in SEEDS_FUSION]
        selection = dict(cnn_config=winner,
                         selected_on='equal-weight mean VAL macro F1, seeds 42-44, both datasets',
                         bone_primary_rule='per-dataset argmax of 10-seed mean VAL macro F1')
    cnn_by_name = {c['name']: c for c in cnn_configs()}
    if winner not in cnn_by_name:
        raise ValueError('unknown cnn config: ' + str(winner))
    atomic_json(args.output / 'selection.json', selection)
    features_dir = args.output / 'features'; features_dir.mkdir(exist_ok=True)
    for dataset in DATASETS:
        entry = manifest['caches'][dataset]
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('cache changed: ' + dataset)
        cache = load_cache(entry['path'], torch)
        num_nodes = cache['train']['skeleton'].shape[-1]
        for ds, bone, seed in [t for t in plan_bones if t[0] == dataset]:
            ckpt = args.output / f'{ds}_{bone}_native_s{seed}' / 'val_best.pt'
            encoder, epoch = load_bone_encoder(bone, num_nodes, ds, manifest['bone_root'], ckpt)
            feats = standardize(extract_bone(encoder, cache, args.device))
            np.savez_compressed(features_dir / f'{ds}_native_bone_{bone}_s{seed}.npz',
                                **feats, checkpoint_epoch=epoch, checkpoint_sha256=sha256(ckpt))
        for ds, seed in [t for t in plan_cnn if t[0] == dataset]:
            ckpt = args.output / f'{ds}_cnn_{winner}_s{seed}' / 'val_best.pt'
            model, epoch = load_cnn_encoder(cnn_by_name[winner], ckpt)
            feats = standardize(extract_cnn(model, cache, args.device))
            np.savez_compressed(features_dir / f'{ds}_cnn_{winner}_s{seed}.npz',
                                **feats, checkpoint_epoch=epoch, checkpoint_sha256=sha256(ckpt))
    print(json.dumps(dict(state='EXTRACTION_DONE', cnn_config=winner,
                          bones=len(plan_bones), cnn=len(plan_cnn), smoke=bool(args.smoke))), flush=True)
    return selection


def load_cache(path, torch):
    from sensorllm_audit.tstm.joint_train import load_cache as _load
    return _load(path, torch)


def stage_b_worker(args, manifest):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(args.cpu_threads); torch.set_num_interop_threads(1)
    selection = json.loads((args.output / 'selection.json').read_text())
    with threadpool_limits(limits=args.cpu_threads):
        for index, job in enumerate(manifest['jobs']):
            if job['arm'] != 'frozen_head' or index % args.workers != args.worker:
                continue
            if args.smoke and job['seed'] != 42:
                # Smoke pairing requires a same-seed CNN feature file, which
                # only seed 42 produces in the smoke chain.
                continue
            run_head_fit(args, manifest, job, selection, args.device)
            if args.smoke:
                break
    atomic_json(args.output / f'worker_B_{args.worker}.json',
                dict(state='STAGE_B_FINISHED', time=time.time()))
