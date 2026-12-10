"""KDAE full variable-length CNN peak search using the original twelve CNNs.

Only raw CNNs are trained here. Test labels select exploratory peaks, exactly
as in strong_peak_search. Real timesteps retain their position; right padding
is masked, and missing channel values use TRAIN channel mean imputation.
"""
from pathlib import Path
import numpy as np
from .classical_readouts import load_features, sha256
from .data import load_bundle, classification_windows
from .neural_readouts import raw_statistics
from .train import bundle_signature


def verify_windows(metadata, clips, caches):
    clips=[c for c in clips if c['dataset']=='kdae']
    provenance=caches['train']['provenance']
    if (bundle_signature(metadata,clips)!=provenance['signature']
            or metadata['channels']!=provenance['channels']
            or metadata['classes']!=provenance['classes']
            or metadata['ruleset']!=provenance['ruleset']):
        raise ValueError('KDAE bundle/feature provenance differs')
    keys=('clip_id','label','dataset','subject','split','start','end','channel_indices')
    for split in ('train','val','test'):
        expected=classification_windows([c for c in clips if c['split']==split],
                                       provenance['window_points'],provenance['stride'])
        cached=caches[split]['windows']
        if len(expected)!=len(cached) or any(any(a[k]!=b[k] for k in keys) for a,b in zip(expected,cached)):
            raise ValueError('KDAE window identity, ordering or labels differ')
    return clips


def padded_raw(clips, mean, scale, longest):
    if not clips or longest<max(len(c['values']) for c in clips):
        raise ValueError('empty split or insufficient padded length')
    channels=len(mean)
    values=np.zeros((len(clips),longest,channels),np.float32)
    mask=np.zeros((len(clips),longest),bool)
    for i,c in enumerate(clips):
        n=len(c['values']);observed=c['valid']&np.isfinite(c['values'])
        values[i,:n]=np.where(observed,(c['values']-mean)/scale,0)
        # Every original timestep counts, including mean-imputed missing frames.
        # This matches the historical full-sequence CNN and thirds definition.
        mask[i,:n]=True
    return values,mask


def prepare(features,bundle):
    import torch
    caches,manifest=load_features(features)
    metadata,clips=load_bundle(bundle)
    clips=verify_windows(metadata,clips,caches)
    mean,scale=raw_statistics(clips)
    longest=max(len(c['values']) for c in clips)
    tensors={};records={}
    for split in ('train','val','test'):
        cs=[c for c in clips if c['split']==split]
        x,mask=padded_raw(cs,mean,scale,longest)
        tensors[split]=[torch.from_numpy(x),torch.from_numpy(mask),
                       torch.zeros((len(cs),1)),torch.tensor([c['label'] for c in cs])]
        records[split]=[dict(clip_id=c['id'],label=c['label'],subject=c['subject'],
                             path=c['path']) for c in cs]
    manifest={**manifest,'_kdae_prepare_code_sha256':sha256(Path(__file__))}
    return tensors,records,manifest,dict(raw_mean=mean,raw_scale=scale,padded_points=np.array(longest))


def main():
    # Reuse the tested training, resume and atomic trajectory implementation.
    from . import strong_peak_search as runner
    runner.prepare=prepare
    runner.ARMS=['raw_only']
    runner.PROTOCOL='TEST-PEAK / ORACLE KDAE: full variable-length 61-channel TSTM clips, TRAIN-only channel scaling; real-timestep mask and mean-imputed missing channels; original12CNN configurations, TEST selects epoch/checkpoint and downstream fusion. No Qwen training in CNN search.'
    runner.main()


if __name__=='__main__':main()
