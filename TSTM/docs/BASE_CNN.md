# Formal Base+CNN versus historical fusion

The formal two-branch head is implemented in `code/sensorllm_audit/experiments/frozen10_noqwen_20261130/`, specifically `noqwen.py`, `configs.py`, and `run.py`. Its shared branch training and feature extraction implementation is under `frozen10_20261130/`. Supporting imports are included under `code/sensorllm_audit/tstm/`.

This is distinct from `code/port/peak_fusion_search.py`, which trains CNNs and evaluates probability/logit fusion including test-oracle diagnostics. Running peak search does **not** reproduce the staged-frozen head.

## Reproduction input contract

The formal head requires frozen bone/CNN feature NPZs, dataset caches, and the validation-selection JSON. The manifest pins these inputs with SHA256. The previous archive's `data/base` probability caches are not substitutes for frozen penultimate features. The existence of the formal frozen-feature inputs in the server archive has **not** been verified in this Git preparation; obtain or regenerate them with the included shared experiment implementation before running the commands below.

All paths must stay inside `/data0/haoxiang/icme/TSTM`. For example, after populating `data/formal/features`, `data/formal/berd.npz`, `data/formal/kdae.npz`, and `data/formal/selection.json`:

```bash
export TSTM_ROOT=/data0/haoxiang/icme/TSTM
cd "$TSTM_ROOT/code"
python -m sensorllm_audit.experiments.frozen10_noqwen_20261130.run \
  --make-manifest --manifest "$TSTM_ROOT/generated/experiment_noqwen.json" \
  --output "$TSTM_ROOT/generated/runs_noqwen" \
  --features-root "$TSTM_ROOT/data/formal/features" \
  --berd-cache "$TSTM_ROOT/data/formal/berd.npz" \
  --kdae-cache "$TSTM_ROOT/data/formal/kdae.npz" \
  --selection-file "$TSTM_ROOT/data/formal/selection.json"

python -m sensorllm_audit.experiments.frozen10_noqwen_20261130.run \
  --manifest "$TSTM_ROOT/generated/experiment_noqwen.json" \
  --output "$TSTM_ROOT/generated/runs_noqwen" --stage A --workers 1 --worker 0 --device cuda:0

python -m sensorllm_audit.experiments.frozen10_noqwen_20261130.run \
  --manifest "$TSTM_ROOT/generated/experiment_noqwen.json" \
  --output "$TSTM_ROOT/generated/runs_noqwen" --stage report
```

Commands are provided for later reproduction, not executed during this preparation. Preserve paired seeds, validation-selected checkpoints, and subject isolation. See the included experiment README and technical report for the ten-seed protocol.
