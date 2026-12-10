"""Predeclared no-Qwen ablation arm over the frozen10 branch features.

Consumes frozen10's VAL-selected frozen branch features (bone + winning CNN,
hash-pinned per file) and trains the same F08-mirroring small MLP head WITHOUT
the Qwen branch. Completes the honest staged-frozen ablation:
native bone / +CNN (this package) / +CNN+Qwen (frozen10).
"""
from copy import deepcopy

SEEDS = tuple(range(42, 52))
DATASETS = ('berd', 'kdae')
BONES = ('region-aware', 'stgcn-official', 'sstgcn-2s')
EPOCHS = 60
BATCH = 32
WEIGHT_DECAY = .01
MAX_GRAD_NORM = 1.
# Identical to the frozen10 head, minus the qwen projection branch.
HEAD = dict(projection_dim=128, hidden_dims=[256], dropout=.5, layer_norm=True)


def make_jobs():
    """60 predeclared two-branch frozen head fits."""
    jobs = []
    for dataset in DATASETS:
        for bone in BONES:
            for seed in SEEDS:
                jobs.append(dict(id=f'{dataset}_{bone}_frozen2_s{seed}', arm='frozen2',
                                 dataset=dataset, bone=bone, seed=seed, config=None))
    return jobs
