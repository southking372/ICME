# Portable reproduction / Qwen3-4B only

This directory contains `reproduce.py`, a portable orchestration layer. It never processes raw data or writes into the shared package. The dual5090 server is only the shared artifact repository. Train on your own Linux GPU node, not on this repository server. All prepared inputs come from `/data0/haoxiang/icme`; all newly generated checkpoints/features/results go into your own `--workdir` outside that shared root.

## Before running

1. Create/activate a Python3.12 environment using the package's actual verified requirements lock; do not blindly use the broad historical requirements.txt. Original full training used H100 80GB. Choose a PyTorch/CUDA build for your actual training GPU; RTX5090 requires sm_120 support.
2. Use `environment/` for historical HPC versions and the repository environment reference, not a newly GPU-validated environment. Dependencies include torch, numpy, transformers, chronos-forecasting, accelerate, safetensors, scikit-learn, scipy, threadpoolctl, sentencepiece and transitive tokenizer dependencies. The repository server uses Python3.13; its venv is not portable to a training node or Python3.12. Create an independent Python3.12 environment from the historical lock.
3. Read the package access audit. Inputs are read-only to other users; your work directory must be writable by you.
4. Set the launcher path below to the installed shared copy. `source/qwen4b_extract.py` is the parameterized, audited four-layer extractor. The archive route uses original checkpoints converted only in their recipe path fields; tensor hashes before/after conversion must match.

```bash
BASE=/data0/haoxiang/icme
RUN=$HOME/qwen3_4b_reproduction
REPRO=$BASE/reproduction/reproduce.py
python "$REPRO" verify --root "$BASE" --workdir "$RUN"
```

`verify` hashes every file listed by package_manifest.json. It checks integrity, not model accuracy. Existing output directories are deliberately not automatically overwritten. Use a fresh workdir for independent runs.

## Route A: fast replay from archived Qwen features

This reproduces 120 fusion-head fits, without rerunning language alignment or classification. Frozen branch sources, CNN=w48do, four new Qwen3-4B layers and seed matching are unchanged.

```bash
python "$REPRO" prepare-heads --root "$BASE" --workdir "$RUN" --route archive
python "$REPRO" smoke-heads --root "$BASE" --workdir "$RUN" --device cuda:0
python "$REPRO" heads --root "$BASE" --workdir "$RUN" --devices 0,1 --workers 12
python "$REPRO" report --root "$BASE" --workdir "$RUN"
```

The default `--devices 0` uses a single GPU; `0,1` alternates workers across two visible GPUs on the training node. Per-fit batch32, optimizer, precision and epochs stay fixed. Start with fewer workers if validating a new hardware environment; worker count changes concurrency only. The script does not automatically lower batch size. Check every worker's log and `head_exit_codes.json`; `summary.json` requires exactly120 distinct completed jobs. With one GPU,12 workers reproduce historical concurrency; other hardware/concurrency timing is a separate measurement, not performed in this deliverable.

The source archive route first standardizes each layer with TRAIN only, following the historical two-StandardScaler recipe (one window equals one clip). It checks clip IDs/labels against shared `inputs/berd_joint.npz`. It reuses40 pinned BERD frozen feature files:30 skeleton and10 CNN. No skeleton/CNN training occurs. The only learned networks are branch projection layers and fusion head.

## Route B: replay feature extraction from archived stage2

```bash
python "$REPRO" relocate-checkpoints --root "$BASE" --workdir "$RUN"
python "$REPRO" extract --root "$BASE" --workdir "$RUN" --route archive --smoke
python "$REPRO" extract --root "$BASE" --workdir "$RUN" --route archive
python "$REPRO" prepare-heads --root "$BASE" --workdir "$RUN" --route retrain
python "$REPRO" smoke-heads --root "$BASE" --workdir "$RUN"
python "$REPRO" heads --root "$BASE" --workdir "$RUN" --devices 0,1 --workers 12
```

The `prepare-heads --route retrain` here means use the newly generated `$RUN/extracted/layers.npz`, not that the model was retrained. `relocated/relocation_manifest.json` records original and relocated checkpoint hashes, path mapping and per-tensor hashes. Only checkpoint recipe data/llm/chronos/output/alignment/cache path fields are changed; no tensor is changed. The original archive remains untouched. Extraction of archive stage2 must reproduce the archived validation F1/accuracy (0.45193750859866716 /0.45714285714285713), and each full clip must remain one input. TEST features are extracted but TEST does not select layers.

## Route C: retrain stage1 and stage2, then repeat the heads

```bash
# Smoke results have a smoke flag and are never used as a formal checkpoint.
CUDA_VISIBLE_DEVICES=0 python "$REPRO" stage1 --root "$BASE" --workdir "$RUN" --smoke
CUDA_VISIBLE_DEVICES=0 python "$REPRO" stage1 --root "$BASE" --workdir "$RUN"
CUDA_VISIBLE_DEVICES=0 python "$REPRO" stage2 --root "$BASE" --workdir "$RUN" --route retrain --smoke
CUDA_VISIBLE_DEVICES=0 python "$REPRO" stage2 --root "$BASE" --workdir "$RUN" --route retrain
CUDA_VISIBLE_DEVICES=0 python "$REPRO" extract --root "$BASE" --workdir "$RUN" --route retrain --smoke
CUDA_VISIBLE_DEVICES=0 python "$REPRO" extract --root "$BASE" --workdir "$RUN" --route retrain
python "$REPRO" prepare-heads --root "$BASE" --workdir "$RUN" --route retrain
python "$REPRO" smoke-heads --root "$BASE" --workdir "$RUN"
python "$REPRO" heads --root "$BASE" --workdir "$RUN" --devices 0,1 --workers 12
```

Stage1: fixed200k train QA (100k analysis+100k summary),6000 VAL;8 epochs max,patience3,batch8×accum4,no checkpointing,max4096,AdamW lr.002/wd0,warmup.03,cosine,clip1,seed42,VAL task-macro token CE. Stage2:10 epochs max,patience3,batch8×accum4,checkpointing,max8192,window50/stride50,otherwise same optimizer;VAL clip macro-F1. Both use bf16/SDPA and freeze Chronos/Qwen. Stage1 learns projector+boundaries;stage2 learns projector+classifier with frozen aligned boundaries. Stage2 defers test evaluation. Freshly trained results need not choose epochs8/9 or match original floating-point values exactly. Layer extraction must reproduce that run's own VAL scores.

The archived-checkpoint path can also run stage2 alone with `--route archive` after `stage2 --smoke`, useful for auditing stage2 independently. Do not compare such a run to fresh stage1 while hiding which initialization route was used.

## Outputs and interpretation

- `command_stage*.json`: literal trainer arguments.
- `head_manifest.json`: content-pinned frozen inputs, train-only layer caches,120 job declarations, source hashes and manifest hash.
- `heads_smoke_pass.json`: nonzero gradients in all projection/fusion groups for the four smoke heads.
- `heads/*/{result.json,val_best.pt,test_peak.pt,trajectory.npz}`: per-fit audit data.
- `summary.json`: layer selection from VAL seed42–44 averaged across3 bones; each bone/layer10-seed VAL-selected TEST mean, sample std and seed-best. `test_peak.pt` is diagnostic only.

This script is syntax-checked locally. Evidence covers historical H100 runs, static checks and file/path migration integrity. Per user instruction, no new GPU validation is performed on the repository server. Future reproduction commands are not claims of a completed new training run.

## Confirmed historical runtime and replication limits

The main agent has now checked HPC: Python3.12,torch2.9.1/CUDA12.8,transformers5.14.0,chronos-forecasting2.3.2 (vendor),numpy2.5.5,scipy1.18.1,scikit-learn1.9.1,accelerate1.16.0,safetensors0.8.0,threadpoolctl3.8.0. The pre-existing5090 environment differs in numpy/scipy/scikit-learn/accelerate/threadpoolctl; use the package runtime lock rather than assuming equivalence. The shared runtime is a repository-local reference only. Training users must create their own Python3.12 environment; the repository uses Python3.13 and binary wheels/venvs must not be copied across those minor versions. CPU/GPU kernel and dtype differences may prevent bit-identical fresh training even with the same seed. Archived output/hash replay is exact file integrity; re-extracting reference checkpoints is numerical validation; retraining is statistical reproduction. Report which level was actually checked.


## Separate training node: read-only mount

The5090 server only stores the shared package. Run all future GPU commands on your own training node. Ask the administrator to create an empty mount point at exactly `/data0/haoxiang/icme`; do not mount over existing unrelated files. Use your own authorized account/host. The package contains no password, SSH private key or automatic login credential.

```bash
# Administrator, only where these directories/mount point are not already provisioned:
sudo mkdir -p /data0/haoxiang/icme
sudo chown "$USER":"$(id -gn)" /data0/haoxiang/icme
# User on the training node; replace account/host with your authorized values:
export REPO_USER=YOUR_AUTHORIZED_ACCOUNT
export REPO_HOST=YOUR_REPOSITORY_HOST
sshfs "$REPO_USER@$REPO_HOST:/data0/haoxiang/icme" /data0/haoxiang/icme -o ro,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3
findmnt /data0/haoxiang/icme
export BASE=/data0/haoxiang/icme
export RUN=$HOME/qwen3_4b_reproduction
export REPRO=$BASE/reproduction/reproduce.py
python "$REPRO" verify --root "$BASE" --workdir "$RUN"
```

Administrators may instead provide NFS, mounted read-only at the same absolute path; export details are site-specific. An integrity-verified local copy mounted at the same path is another option. SSHFS metadata/throughput can affect runtime. Outputs remain in your own writable `$RUN`, outside the shared root. After all jobs exit, unmount with `fusermount3 -u /data0/haoxiang/icme` or the site-equivalent command. Mount/permission commands above are instructions, not actions performed by the runner.

## Hardware limits and optional stage1 memory adaptation

Archived stage1 peak allocated was about38.19GiB and peak reserved78.4GiB on H100 80GB. The exact original stage1 recipe must not be advertised as fitting one32GB5090. Stage2 peak allocated was25.23GiB, which alone does not prove compatibility with another GPU. Replaying archived features/heads is a different workload from full retraining.

Default `stage1` preserves original no-checkpointing, batch8 and accumulation4, intended for suitable H100-class memory. Optional unvalidated adaptation:

```bash
CUDA_VISIBLE_DEVICES=0 python "$REPRO" stage1 --root "$BASE" --workdir "$RUN" --memory-safe --smoke
CUDA_VISIBLE_DEVICES=0 python "$REPRO" stage1 --root "$BASE" --workdir "$RUN" --memory-safe
```

`--memory-safe` changes **only stage1** to nonreentrant gradient checkpointing. Batch8 and accumulation4 remain unchanged. It is an optional memory adaptation, not a new formal result or a guarantee it fits32GB. Recomputed activations/kernel choices can cause numerical differences; the literal command JSON records the flag. Stage2 already enables checkpointing and is unaffected. If memory is insufficient, stop and report the limit; do not silently lower batch size. Use separate workdirs for original/adapted recipes. No further GPU validation is performed after the user's stop instruction. A brief four-head smoke during assembly is not full training or extraction validation; see environment/validation.json for the exact recorded scope.
