"""Exploratory TEST-PEAK/ORACLE search. Never interpret as held-out selection.

Writes chronological TEST probability trajectories for downstream skeleton
fusion. Completed runs resume; interrupted runs restart deterministically.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .strong_readout_search import prepare,build_model,ARMS,CONFIGS
from .classical_readouts import atomic_json,sha256
from .evaluate_classifier import pool_clip_probabilities

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','bundle','output'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--seeds',type=int,nargs='+',default=list(range(42,47)))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args=p.parse_args()
    if not 0<=args.shard<args.shards or args.epochs<1:raise ValueError('invalid shard/epochs')
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    folder=args.output/f'peak_{args.shard}';folder.mkdir(parents=True,exist_ok=True)
    tensors,records,manifest,scalers=prepare(args.features,args.bundle)
    np.savez(folder/'scalers.npz',**scalers)
    protocol=globals().get('PROTOCOL','TEST-PEAK / ORACLE: TEST evaluated every epoch; TEST selects checkpoint and downstream fusion. Not held-out generalization. Full50point TSTM clips, Qwen three chronologically concatenated2560D windows.')
    recipe=dict(protocol=protocol,feature_manifest=manifest,code_sha256=sha256(__file__),model_code_sha256=sha256(Path(__file__).with_name('strong_readout_search.py')),epochs=args.epochs,seeds=args.seeds,shard=args.shard,shards=args.shards,configs=CONFIGS,arms=ARMS,batch_size=64,weight_decay=.01)
    recipe['arms']=args.arms
    recipe=json.loads(json.dumps(recipe)) # canonicalize tuple dilations for resume equality
    recipe_path=folder/'recipe.json'
    if recipe_path.exists() and json.loads(recipe_path.read_text())!=recipe:raise ValueError('resume recipe differs')
    atomic_json(recipe_path,recipe)
    jobs=[(arm,c,seed) for i,(c,seed) in enumerate((c,s) for c in CONFIGS for s in args.seeds) if i%args.shards==args.shard for arm in args.arms]
    def evaluate(model,split):
        model.eval();probs=[]
        with torch.no_grad():
            for start in range(0,len(tensors[split][0]),128):
                x,m,q,y=[t[start:start+128].to(args.device) for t in tensors[split]]
                probs.extend(model(x,m,q).softmax(1).cpu().tolist())
        return pool_clip_probabilities(records[split],probs)
    subject_lookup={r['clip_id']:r['subject'] for r in records['test']}
    completed=[]
    with threadpool_limits(limits=2):
        for arm,config,seed in jobs:
            name=f'{arm}_{config["name"]}_{seed}';result_path=folder/(name+'.json');trajectory=folder/(name+'.npz')
            if result_path.exists():
                previous=json.loads(result_path.read_text())
                if previous.get('complete'):
                    if not trajectory.exists() or sha256(trajectory)!=previous['trajectory_sha256']:raise ValueError('completed trajectory corrupt')
                    completed.append(previous);continue
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=build_model(arm,config).to(args.device)
            opt=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.01)
            row=dict(protocol=protocol,arm=arm,config=config,seed=seed,parameters=sum(p.numel() for p in model.parameters()),curve=[],complete=False)
            best=-1.;started=time.perf_counter();allprobs=[];test_ids=None;labels=None;subjects=None
            for epoch in range(1,args.epochs+1):
                epstarted=time.perf_counter();model.train();loss_sum=0;n=0
                order=torch.randperm(len(tensors['train'][0]),generator=torch.Generator().manual_seed(seed+epoch))
                for ix in order.split(64):
                    x,m,q,y=[t[ix].to(args.device) for t in tensors['train']]
                    opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model(x,m,q),y)
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                    loss.backward();opt.step();loss_sum+=loss.item()*len(ix);n+=len(ix)
                val=evaluate(model,'val');test=evaluate(model,'test')
                pred=test.pop('predictions');val.pop('predictions')
                ids=[r['clip_id'] for r in pred]
                if test_ids is None:
                    test_ids=ids;labels=np.array([r['label'] for r in pred],dtype=np.int64);subjects=np.array([subject_lookup[i] for i in ids])
                elif ids!=test_ids:raise ValueError('TEST order changed')
                allprobs.append(np.asarray([r['probabilities'] for r in pred],np.float32))
                row['curve'].append(dict(epoch=epoch,train_loss=loss_sum/n,validation=val,test=test,seconds=time.perf_counter()-epstarted))
                if test['macro_f1']>best:
                    best=test['macro_f1'];row.update(best_test_epoch=epoch,best_test=test,validation_at_best_test=val)
                    cp=folder/(name+'.pt');tmp=cp.with_suffix('.tmp')
                    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=epoch,config=config,arm=arm,seed=seed,test=test,protocol=protocol),tmp);tmp.replace(cp)
                row['elapsed_seconds']=time.perf_counter()-started
                atomic_json(result_path,row)
                print(json.dumps(dict(arm=arm,config=config['name'],seed=seed,epoch=epoch,test_f1=test['macro_f1'],best_test_f1=best,seconds=row['elapsed_seconds'])),flush=True)
            tmp=trajectory.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,probabilities=np.stack(allprobs),epochs=np.arange(1,args.epochs+1),clip_ids=np.asarray(test_ids),labels=labels,subjects=subjects)
            tmp.replace(trajectory)
            row.update(complete=True,trajectory=trajectory.name,trajectory_sha256=sha256(trajectory))
            atomic_json(result_path,row);completed.append(row)
            atomic_json(folder/'results.json',dict(recipe=recipe,runs=completed,complete=False))
            del model,opt;torch.cuda.empty_cache()
    atomic_json(folder/'results.json',dict(recipe=recipe,runs=completed,complete=True))

if __name__=='__main__':main()
