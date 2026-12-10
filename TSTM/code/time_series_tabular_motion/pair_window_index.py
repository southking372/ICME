"""Bounded-memory exhaustive window retrieval and matching support calibration."""
from collections import OrderedDict
import hashlib,json,os
from pathlib import Path
import numpy as np


def squared_distances(matrix,queries):
    matrix=np.asarray(matrix,float);queries=np.asarray(queries,float)
    return np.maximum(0,(np.einsum('ij,ij->i',matrix,matrix)[:,None]
        +np.einsum('ij,ij->i',queries,queries)[None,:]-2*matrix@queries.T)/matrix.shape[1])


class PairWindowIndex:
    def __init__(self,raw,train,subjects,columns,mean,scale,top_k=16,anchors=64,chunk_size=8192,query_cache_size=512,calibration_cache_dir=None):
        self.raw=raw;self.train=np.asarray(train);self.subjects=subjects;self.columns=columns
        self.mean=mean;self.scale=scale;self.top_k=top_k;self.anchors=anchors;self.chunk_size=chunk_size
        valid=np.isfinite(raw[self.train]).all(axis=2)
        self.bad=np.c_[np.zeros(len(valid),int),np.cumsum(~valid,axis=1)]
        self.calibration={};self.cache=OrderedDict();self.query_cache_size=query_cache_size
        self.calibration_cache_dir=Path(calibration_cache_dir) if calibration_cache_dir is not None else None
        if self.calibration_cache_dir is not None:
            self.calibration_cache_dir.mkdir(exist_ok=True,parents=True)
            fingerprint=hashlib.sha256()
            for array in (raw[self.train],self.train,mean,scale):fingerprint.update(np.ascontiguousarray(array).tobytes())
            fingerprint.update(json.dumps(dict(subjects=subjects[self.train].tolist(),columns=columns,anchors=anchors,seed=573,rule='full_window_search_v2')).encode())
            self.fingerprint=fingerprint.hexdigest()

    def plans(self,length):
        result=[]
        for d in range(max(1,int(np.ceil(length*.7))),min(self.raw.shape[1]-1,int(np.ceil(length*1.4)))+1):
            clips,starts=np.nonzero(self.bad[:,d+1:]-self.bad[:,:-d-1]==0)
            if len(clips):result.append((d,self.train[clips],starts))
        if not result:raise ValueError('No valid fitting windows for requested duration')
        return result

    def features(self,group,clips,starts,duration):
        cols=self.columns[group];phase=np.linspace(0,duration,5)
        low=np.floor(phase).astype(int);high=np.ceil(phase).astype(int);fraction=phase-low
        a=self.raw[clips[:,None],starts[:,None]+low[None,:]][:,:,cols]
        b=self.raw[clips[:,None],starts[:,None]+high[None,:]][:,:,cols]
        return ((a+(b-a)*fraction[None,:,None]-self.mean[cols])/self.scale[cols]).reshape(len(clips),-1)

    def search(self,group,length,queries):
        queries=np.asarray(queries,float)
        if queries.ndim!=2 or not np.isfinite(queries).all():raise ValueError('Expected finite query matrix')
        key=(group,length);keys=[(group,length,q.tobytes()) for q in queries]
        cache_path=None
        if self.calibration_cache_dir is not None:
            cache_path=self.calibration_cache_dir/f'{self.fingerprint}_{group}_{length}.json'
            if key not in self.calibration and cache_path.exists():
                saved=json.loads(cache_path.read_text(encoding='utf8'))
                if saved.get('fingerprint')==self.fingerprint:self.calibration[key]=saved['calibration']
        missing={}
        for i,k in enumerate(keys):
            if k not in self.cache:missing.setdefault(k,queries[i])
        if missing:
            plans=self.plans(length);count=sum(len(clips) for _,clips,_ in plans)
            pending=list(missing);query=np.stack(list(missing.values()));n=len(query)
            real=[];real_subjects=[]
            if key not in self.calibration:
                picks=np.sort(np.random.default_rng(573).choice(count,min(self.anchors,count),replace=False));offset=0
                for d,clips,starts in plans:
                    take=picks[(picks>=offset)&(picks<offset+len(clips))]-offset;offset+=len(clips)
                    if len(take):
                        real.append(self.features(group,clips[take],starts[take],d))
                        real_subjects.extend(self.subjects[clips[take]].tolist())
                query=np.vstack((query,np.concatenate(real)))
            best=np.full((len(query),self.top_k),np.inf)
            sources=np.full((len(query),self.top_k,3),-1,int)
            for d,clips,starts in plans:
                for first in range(0,len(clips),self.chunk_size):
                    c=clips[first:first+self.chunk_size];s=starts[first:first+self.chunk_size]
                    matrix=self.features(group,c,s,d);distance=squared_distances(matrix,query)
                    for j,subject in enumerate(real_subjects):distance[self.subjects[c]==subject,n+j]=np.inf
                    k=min(self.top_k,len(c));nearest=np.argpartition(distance,k-1,axis=0)[:k].T
                    values=np.take_along_axis(distance.T,nearest,axis=1)
                    paths=np.stack((c[nearest],s[nearest],s[nearest]+d),axis=-1)
                    combined=np.concatenate((best,values),axis=1);paths=np.concatenate((sources,paths),axis=1)
                    # Stable source ordering makes equal-distance matches reproducible.
                    order=np.lexsort((paths[:,:,2],paths[:,:,1],paths[:,:,0],combined),axis=1)[:,:self.top_k]
                    best=np.take_along_axis(combined,order,axis=1)
                    sources=np.take_along_axis(paths,order[:,:,None],axis=1)
            if real_subjects:
                reference=best[n:,0]
                if not np.isfinite(reference).all():raise ValueError('Support calibration requires windows from multiple fitting subjects')
                self.calibration[key]=dict(limit=max(float(np.quantile(reference,.95)),1e-5),reference_count=len(reference),reference_distances=reference.tolist(),reference_quantiles=dict(zip(('p50','p90','p95','p99'),np.quantile(reference,[.5,.9,.95,.99]).tolist())),candidate_count=count)
                if cache_path is not None:
                    temporary=cache_path.with_suffix(f'.{os.getpid()}.tmp')
                    temporary.write_text(json.dumps(dict(fingerprint=self.fingerprint,calibration=self.calibration[key])),encoding='utf8');temporary.replace(cache_path)
            for j,k in enumerate(pending):
                finite=np.isfinite(best[j]);self.cache[k]=(best[j,finite].copy(),sources[j,finite].copy())
            # Return values before applying the bound, even if one batch is larger.
            result=[self.cache[k] for k in keys]
            for k in keys:self.cache.move_to_end(k)
            while len(self.cache)>self.query_cache_size:self.cache.popitem(last=False)
        else:
            result=[self.cache[k] for k in keys]
            for k in keys:self.cache.move_to_end(k)
        return result,self.calibration[key]
