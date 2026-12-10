"""Frozen-baseline semantic additions; exploratory TEST-PEAK parameter selection.

Every search contains alpha=0, preserving the exact existing baseline. No
classifier parameters are fitted here; labels select oracle fusion settings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .classical_readouts import atomic_json, sha256
from .bone_peak_fusion import scores, softmax

WEIGHTS=np.linspace(0,1,21,dtype=np.float32)
TEMPS=(.5,1.,2.)

def align_probabilities(probabilities,ids,labels,reference_ids,reference_labels):
    ids=np.asarray(ids).astype(str);reference_ids=np.asarray(reference_ids).astype(str)
    if len(set(ids))!=len(ids) or set(ids)!=set(reference_ids):
        raise ValueError('trajectory clip IDs differ from frozen baseline')
    lookup={s:i for i,s in enumerate(ids)};order=[lookup[s] for s in reference_ids]
    if not np.array_equal(np.asarray(labels)[order],reference_labels):
        raise ValueError('trajectory labels disagree with frozen baseline')
    p=np.asarray(probabilities,dtype=np.float32)[:,order,:]
    if p.ndim!=3 or p.shape[1:]!=(len(reference_labels),7) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(-1),1,atol=1e-4):
        raise ValueError('invalid trajectory probabilities')
    return p

def gates(base,branch):
    entropy=np.clip(-(base*np.log(base.clip(1e-30))).sum(-1)/np.log(7),0,1)
    sortedp=np.sort(base,axis=-1);margin=sortedp[:,-1]-sortedp[:,-2]
    yield 'uniform',np.ones(len(base),dtype=np.float32)
    yield 'entropy_soft',entropy
    yield 'margin_soft',1-margin
    for t in (.4,.6,.8):yield f'entropy_above_{t}',(entropy>=t).astype(np.float32)
    for t in (.1,.3):yield f'margin_below_{t}',(margin<=t).astype(np.float32)
    yield 'branch_confidence_advantage',np.clip((branch.max(-1)-base.max(-1))/(1-base.max(-1)).clip(1e-6),0,1)

def baseline_arrays(cache):
    ids=cache['test_clip_ids'].astype(str);y=cache['test_labels']
    bases={'cnn':softmax(cache['test_cnn_logits'])}
    for b in ('region-aware','stgcn-official','sstgcn-2s'):
        bases[b]=cache[f'bone_{b}_probabilities'].astype(np.float32)
    for name,b in bases.items():
        if b.shape!=(len(y),7) or not np.isfinite(b).all() or np.any(b<0) or not np.allclose(b.sum(-1),1,atol=1e-4):
            raise ValueError('invalid baseline '+name)
    return ids,y,bases

def evaluate(probabilities,epochs,bases,y):
    results={}
    logq=np.log(probabilities.clip(1e-30))
    for name,base in bases.items():
        bf,ba=scores(base.argmax(-1),y)
        baseline=dict(macro_f1=float(bf),accuracy=float(ba))
        # Initialize with exactly the frozen baseline, including tie preference.
        best=dict(**baseline,alpha=0.,epoch=None,method='baseline',gate='none',temperature=1.)
        logbase=np.log(base.clip(1e-30))
        for temperature in TEMPS:
            q=softmax(logq/temperature)
            for e,branch in enumerate(q):
                for gate_name,gate in gates(base,branch):
                    w=WEIGHTS[:,None,None]*gate[None,:,None]
                    for method,b,qb in (('probability',base,branch),('log_probability',logbase,logq[e]/temperature)):
                        mixed=(1-w)*b[None,:,:]+w*qb[None,:,:]
                        f,a=scores(mixed.argmax(-1),y);i=int(f.argmax())
                        if f[i]>best['macro_f1']+1e-12:
                            best=dict(macro_f1=float(f[i]),accuracy=float(a[i]),alpha=float(WEIGHTS[i]),epoch=int(epochs[e]),method=method,gate=gate_name,temperature=temperature)
        best['gain_percentage_points']=100*(best['macro_f1']-baseline['macro_f1'])
        best['baseline']=baseline
        results[name]=best
    return results

def complete_files(root):
    for path in sorted(Path(root).rglob('*.npz')):
        if '.tmp.' in path.name:continue
        sidecar=path.with_suffix('.json')
        if not sidecar.exists():continue
        row=json.loads(sidecar.read_text())
        if not row.get('complete') or row.get('trajectory')!=path.name:continue
        if sha256(path)!=row['trajectory_sha256']:raise ValueError('trajectory SHA256 mismatch')
        yield path,row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--trajectories',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--watch',action='store_true')
    p.add_argument('--expected',type=int,default=144);p.add_argument('--poll',type=float,default=30)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.cache,allow_pickle=False) as cache:ids,y,bases=baseline_arrays(cache)
    recipe=dict(cache_sha256=sha256(args.cache),code_sha256=sha256(__file__),expected=args.expected,temperatures=TEMPS,weights=WEIGHTS.tolist(),
                protocol='TEST-PEAK / ORACLE: TEST selects run/epoch/method/temperature/alpha/gate. Baselines remain frozen, alpha0 is exact fallback. raw_stats is a numeric control, not semantic text.')
    recipe=json.loads(json.dumps(recipe));rp=args.output/'results.json'
    report=json.loads(rp.read_text()) if rp.exists() else dict(recipe=recipe,runs={},peaks={},complete=False)
    if report['recipe']!=recipe:raise ValueError('resume recipe differs')
    while True:
        for path,row in complete_files(args.trajectories):
            key=str(path.relative_to(args.trajectories))
            if key in report['runs']:continue
            with np.load(path,allow_pickle=False) as a:
                probs=align_probabilities(a['probabilities'],a['clip_ids'],a['labels'],ids,y);epochs=a['epochs']
            if len(epochs)!=len(probs):raise ValueError('epoch/trajectory mismatch')
            started=time.perf_counter();result=evaluate(probs,epochs,bases,y)
            feature=row.get('feature',row.get('source',row.get('feature_source')))
            mode=row.get('mode')
            if feature is None or mode is None:raise ValueError('trajectory metadata needs feature and mode')
            report['runs'][key]=dict(feature=feature,mode=mode,seed=row.get('seed'),results=result,seconds=time.perf_counter()-started)
            for base,best in result.items():
                group=f'{feature}/{mode}/{base}'
                if group not in report['peaks'] or best['macro_f1']>report['peaks'][group]['macro_f1']:
                    report['peaks'][group]={**best,'source':key}
            report.update(processed=len(report['runs']),complete=len(report['runs'])>=args.expected)
            atomic_json(rp,report);print(json.dumps(dict(processed=report['processed'],source=key,seconds=report['runs'][key]['seconds'])),flush=True)
        if not args.watch or len(report['runs'])>=args.expected:break
        time.sleep(min(60,args.poll))

if __name__=='__main__':main()
