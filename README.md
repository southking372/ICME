# SLiM for skeletal emotion recognition

This experiment transfers the NTU-60 XSub SLiM encoder to seven-class bodily emotion recognition on KDAE.

Research notes on direct motion-language representations for emotion recognition are collected in [docs/research](docs/research/README.md). These notes describe a proposed research direction; the runnable baseline below remains the SLiM transfer experiment.

Install the dependencies and check out the [official SLiM encoder](https://github.com/KAIST-VICLab/SLiM) at the version used in the experiment.

```sh
python -m pip install -r requirements.txt
git clone https://github.com/KAIST-VICLab/SLiM.git external/SLiM
git -C external/SLiM checkout 3aaab213883a1e8b06d08fcfa854da50f23889c4
```

Obtain [KDAE v2.1.0](https://physionet.org/content/kinematic-actors-emotions/2.1.0/) from PhysioNet. Pass the directory that contains `BVH/` and `file-info.csv`. Preprocessing produces 64 frames with 19 joints and uses a fixed actor split for every training seed. The original experiment used a local 18-actor BVH subset and produced 655 training, 179 validation, and 290 test clips. The actor and clip counts depend on the available BVH files.

```sh
python preprocess.py /path/to/kinematic-actors-emotions/2.1.0
python train.py --slim external/SLiM --output runs/smoke --smoke
python train.py --slim external/SLiM --mode progressive --seed 42 --output runs/progressive-42
```

Use seeds 42, 43, and 44 and a separate output directory for each run. The available modes are `scratch`, `probe`, `full`, `partial`, and `progressive`. The default run uses progressive unfreezing and the [NTU-60 XSub checkpoint](https://huggingface.co/JeonghyeokDo/SLiM/tree/6b3e488/ntu60_xsub). Use `--weights` to load a local copy. The run saves the best validation checkpoint and evaluates the held-out actors once.

## TSTM archive

The [TSTM code and documentation](TSTM/README.md) cover deterministic skeleton-to-language conversion, aligned numerical motion series, dataset adapters, Base+CNN protocols, and publication figures. [Reproduction instructions](TSTM/REPRODUCE.md) use the archived server data root `/data0/haoxiang/icme/TSTM`. Datasets, caches and weights are not included in Git.

## Qwen3-4B BERD archive

[Code, technical report and reproduction guide](Qwen3-4B/README.md) cover alignment, full-clip task adaptation and120 frozen fusion experiments. Large experimental inputs remain in the shared server directory; see [artifact locations](Qwen3-4B/SERVER_DATA.md).
