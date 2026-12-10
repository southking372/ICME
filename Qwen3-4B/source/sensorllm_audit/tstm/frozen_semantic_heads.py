"""Frozen-CNN semantic heads, explicitly exploratory TEST-PEAK search."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from .classical_readouts import atomic_json,sha256
from .bone_peak_fusion import scores
MODES=('independent','residual','gated','feature_fusion')
DEFAULT_FEATURES=('qwen1','qwen2','raw_stats')
FEATURES=(*DEFAULT_FEATURES,'qwen_mean','qwen_temporal')

def blend(cnn_logits,head_logits,alpha):
    return cnn_logits+alpha*(head_logits-cnn_logits)

def build_head(mode,semantic_dim,cnn_dim,dropout):
    import torch
    from torch import nn
    if mode not in MODES:raise ValueError(mode)
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=nn.Sequential(nn.Linear(semantic_dim,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(dropout))
            self.output=nn.Linear(128+cnn_dim if mode=='feature_fusion' else 128,7)
            if mode in ('residual','gated'):
                nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
            if mode=='gated':self.gate=nn.Sequential(nn.Linear(cnn_dim+128,64),nn.GELU(),nn.Linear(64,1),nn.Sigmoid())
        def forward(self,semantic,cnn_features,cnn_logits):
            h=self.encoder(semantic)
            if mode=='feature_fusion':return self.output(torch.cat((cnn_features,h),1))
            logits=self.output(h)
            if mode=='residual':return cnn_logits+logits
            if mode=='gated':return cnn_logits+self.gate(torch.cat((cnn_features,h),1))*logits
            return logits
    return Head()

def load_cache(path,features=DEFAULT_FEATURES):
    result={}
    with np.load(path,allow_pickle=False) as a:
        for split in ('train','val','test'):
            result[split]={k:np.array(a[f'{split}_{k}']) for k in ('cnn_features','cnn_logits',*features,'labels','clip_ids')}
            n=len(result[split]['labels'])
            for k,v in result[split].items():
                if len(v)!=n:raise ValueError('inconsistent cache length')
                if k not in ('labels','clip_ids') and (v.ndim!=2 or not np.isfinite(v).all()):raise ValueError('invalid feature matrix')
            if result[split]['cnn_logits'].shape!=(n,7):raise ValueError('CNN logits shape')
            result[split]['subjects']=np.array(a[f'{split}_subjects']) if f'{split}_subjects' in a else np.full(n,'unavailable')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--device',default='cuda:0')
    p.add_argument('--features',nargs='+',choices=FEATURES,default=list(DEFAULT_FEATURES))
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    args=p.parse_args()
    if not 0<=args.shard<args.shards or args.epochs<1:raise ValueError('invalid shard or epoch')
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cache=load_cache(args.cache,args.features)
    folder=args.output/f'peak_{args.shard}';folder.mkdir(parents=True,exist_ok=True)
    recipe=dict(protocol='TEST-PEAK ORACLE; fixed cached CNN logits/features, no CNN/Qwen weights trained; new heads only; cache preprocessing fitted on TRAIN; TEST selects epoch and downstream fusion.',cache_sha256=sha256(args.cache),code_sha256=sha256(__file__),epochs=args.epochs,features=args.features,seeds=args.seeds,modes=list(MODES),lrs=[1e-4,3e-4],dropouts=[.3,.5],batch_size=128,weight_decay=.01,shard=args.shard,shards=args.shards)
    rp=folder/'recipe.json'
    if rp.exists() and json.loads(rp.read_text())!=recipe:raise ValueError('resume recipe changed')
    atomic_json(rp,recipe)
    # CPU cache prevents consuming shared GPU memory for inactive sources.
    tensors={s:{k:torch.from_numpy(v.astype(np.int64 if k=='labels' else np.float32)) for k,v in r.items() if k not in ('clip_ids','subjects')} for s,r in cache.items()}
    def evaluate(model,split,feature):
        model.eval();probs=[]
        with torch.no_grad():
            for start in range(0,len(cache[split]['labels']),256):
                r=tensors[split];q,c,l=[r[k][start:start+256].to(args.device) for k in (feature,'cnn_features','cnn_logits')]
                probs.append(model(q,c,l).softmax(1).cpu().numpy())
        prob=np.concatenate(probs);f,a=scores(prob.argmax(1),cache[split]['labels'])
        return prob,dict(macro_f1=float(f),accuracy=float(a))
    jobs=list(itertools.product(args.features,MODES,(1e-4,3e-4),(.3,.5),args.seeds))
    completed=[]
    with threadpool_limits(limits=2):
        for index,(feature,mode,lr,drop,seed) in enumerate(jobs):
            if index%args.shards!=args.shard:continue
            name=f'{feature}_{mode}_lr{lr}_drop{drop}_seed{seed}';jp=folder/(name+'.json');npz=folder/(name+'.npz')
            if jp.exists():
                prior=json.loads(jp.read_text())
                if prior.get('complete'):
                    if not npz.exists() or sha256(npz)!=prior['trajectory_sha256']:raise ValueError('trajectory changed')
                    completed.append(prior);continue
            torch.manual_seed(seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
            model=build_head(mode,tensors['train'][feature].shape[1],tensors['train']['cnn_features'].shape[1],drop).to(args.device)
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
            row=dict(feature=feature,mode=mode,lr=lr,dropout=drop,seed=seed,parameters=sum(p.numel() for p in model.parameters()),curve=[],complete=False)
            allprobs=[];best=-1.;beg=time.perf_counter()
            for epoch in range(1,args.epochs+1):
                model.train();loss_sum=0.;n=0
                order=torch.randperm(len(cache['train']['labels']),generator=torch.Generator().manual_seed(seed+epoch))
                for ix in order.split(128):
                    r=tensors['train'];q,c,l,y=[r[k][ix].to(args.device) for k in (feature,'cnn_features','cnn_logits','labels')]
                    opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model(q,c,l),y)
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                    loss_sum+=loss.item()*len(ix);n+=len(ix)
                _,val=evaluate(model,'val',feature);prob,test=evaluate(model,'test',feature);allprobs.append(prob)
                row['curve'].append(dict(epoch=epoch,train_loss=loss_sum/n,validation=val,test=test))
                if test['macro_f1']>best:
                    best=test['macro_f1'];row.update(best_test=test,best_test_epoch=epoch)
                    cp=folder/(name+'.pt');tmp=cp.with_suffix('.tmp')
                    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},feature=feature,mode=mode,lr=lr,dropout=drop,seed=seed,epoch=epoch,cache_sha256=recipe['cache_sha256'],protocol=recipe['protocol']),tmp);tmp.replace(cp)
                row['elapsed_seconds']=time.perf_counter()-beg;atomic_json(jp,row)
                print(json.dumps(dict(feature=feature,mode=mode,seed=seed,lr=lr,dropout=drop,epoch=epoch,best_test_f1=best,seconds=row['elapsed_seconds'])),flush=True)
            tmp=npz.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,probabilities=np.stack(allprobs),epochs=np.arange(1,args.epochs+1),clip_ids=cache['test']['clip_ids'],labels=cache['test']['labels'],subjects=cache['test']['subjects'])
            tmp.replace(npz);row.update(complete=True,trajectory=npz.name,trajectory_sha256=sha256(npz));atomic_json(jp,row)
            completed.append(row);atomic_json(folder/'results.json',dict(recipe=recipe,runs=completed,complete=False))
            del model,opt
            if torch.cuda.is_available():torch.cuda.empty_cache()
    atomic_json(folder/'results.json',dict(recipe=recipe,runs=completed,complete=True))
if __name__=='__main__':main()
