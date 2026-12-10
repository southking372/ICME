# Shared experiment artifacts

Repository server: `10.4.124.110` (authorized account required). Root: `/data0/haoxiang/icme`.

|Location below root|Contents|
|---|---|
|inputs/bundle|Prepared BERD inputs; select dataset berd|
|inputs/qa_cache_200k|100k analysis + 100k summary TRAIN QA; 6000 VAL QA|
|inputs/frozen_features|30 skeleton + 10 CNN feature files, seeds42–51|
|inputs/berd_joint.npz|Clip identity/label reference|
|models/Qwen3-4B|Official weights, revision1cfa9a7208912126459214e8b04321603b3df60c|
|models/chronos-t5-large-tstm|Frozen temporal encoder|
|archive/stage1 and archive/stage2|Original best/last checkpoints and histories|
|archive/layers.npz|Four-layer features|
|archive/layerprobe|120 complete fusion fits and trajectories|
|source, vendor, external_bones|Pinned execution source, Chronos dependency and backbone definitions|
|package_manifest.json|Full file sizes and SHA256 inventory|

Large arrays, datasets, weights, checkpoint binaries and transport archives are intentionally excluded from Git. Mount this directory read-only at the same path on your own training node. All outputs go outside the shared root. See reproduction/README.md and report chapter8. Folder modes permit other users to read/traverse; cross-account login was not tested. No credentials are supplied. The optional repository-server runtime/venv is machine-specific and must not be moved to another node.
