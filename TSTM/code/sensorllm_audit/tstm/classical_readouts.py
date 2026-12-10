"""CPU classifier comparison on frozen features; select on validation before test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import warnings
import numpy as np
from .data import CLASSES
from .evaluate_classifier import pool_clip_probabilities

FAMILIES=['ridge','logistic','linear_svc','rbf_svc','knn','random_forest','extra_trees','hist_gb','mlp']


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def atomic_json(path,value):
    # Unique temporary name per invocation: concurrent writers targeting the
    # same path (multi-worker summaries on shared scratch) must never share a
    # temporary file, or one writer's replace deletes another's source.
    path=Path(path);temporary=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temporary.replace(path)


def verified_feature_path(directory,entry):
    directory=Path(directory)
    path=(directory/entry['path']).resolve()
    if not path.is_relative_to(directory.resolve()) or sha256(path)!=entry['sha256']:
        raise ValueError('feature file path/hash mismatch')
    return path


def validate_caches(caches,expected_dim=2560):
    provenance=None; subjects={};clips={};dimension=None
    for split in ('train','val','test'):
        cache=caches[split];x=np.asarray(cache['features']);y=np.asarray(cache['labels'])
        windows=cache['windows']
        if (x.dtype!=np.float32 or x.ndim!=2 or not len(x) or not np.isfinite(x).all()
                or y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer)
                or np.any((y<0)|(y>=7)) or len(windows)!=len(x) or cache['split']!=split
                or (expected_dim is not None and x.shape[1]!=expected_dim)):
            raise ValueError(f'invalid {split} feature shape, dtype, labels or split')
        if dimension is None:dimension=x.shape[1]
        elif x.shape[1]!=dimension:raise ValueError('feature dimensions differ')
        if provenance is None:provenance=cache['provenance']
        elif cache['provenance']!=provenance:raise ValueError('feature provenance mismatch')
        if provenance.get('classes')!=CLASSES:raise ValueError('class order mismatch')
        seen=set();subjects[split]=set();clips[split]=set();clip_labels={}
        for row,label in zip(windows,y):
            if row['split']!=split or row['label']!=int(label):raise ValueError('window label/split mismatch')
            key=(row['clip_id'],row['start'],row['end'])
            if key in seen:raise ValueError('duplicate feature window')
            seen.add(key);subjects[split].add((row['dataset'],row['subject']));clips[split].add(row['clip_id'])
            if clip_labels.setdefault(row['clip_id'],label)!=label:raise ValueError('conflicting clip labels')
    for a,b in (('train','val'),('train','test'),('val','test')):
        if subjects[a]&subjects[b] or clips[a]&clips[b]:raise ValueError('subject or clip crosses splits')
    if set(np.asarray(caches['train']['labels']).tolist())!=set(range(7)):
        raise ValueError('training features must contain all seven classes')
    return provenance


def load_features(directory,expected_dim=2560):
    import torch
    directory=Path(directory)
    manifest=json.loads((directory/'feature_caches.json').read_text(encoding='utf8'))
    caches={}
    for split in ('train','val','test'):
        entry=manifest[split];path=verified_feature_path(directory,entry)
        cache=torch.load(path,map_location='cpu',weights_only=True)
        if cache['provenance']!=entry['provenance']:raise ValueError('manifest provenance mismatch')
        for key in ('features','labels'):
            cache[key]=cache[key].detach().cpu().numpy()
        caches[split]=cache
    validate_caches(caches,expected_dim)
    return caches,manifest


def canonical_probabilities(estimator,features):
    if hasattr(estimator,'predict_proba'):
        raw=np.asarray(estimator.predict_proba(features),dtype=float)
        pooling='predict_proba; window probabilities averaged equally by clip'
    else:
        scores=np.asarray(estimator.decision_function(features),dtype=float)
        if scores.ndim==1:scores=np.column_stack((-scores,scores))
        scores-=scores.max(axis=1,keepdims=True)
        raw=np.exp(scores);raw/=raw.sum(axis=1,keepdims=True)
        pooling='UNCALIBRATED decision_function softmax; window pseudo-probabilities averaged equally by clip'
    classes=np.asarray(estimator.classes_)
    if (classes.ndim!=1 or len(set(classes.tolist()))!=len(classes)
            or not np.issubdtype(classes.dtype,np.integer) or np.any((classes<0)|(classes>=7))
            or raw.shape!=(len(features),len(classes)) or not np.isfinite(raw).all()):
        raise ValueError('invalid estimator class mapping or probabilities')
    canonical=np.zeros((len(features),7));canonical[:,classes]=raw
    if np.any(canonical<0) or not np.allclose(canonical.sum(1),1,atol=1e-5):
        raise ValueError('estimator probabilities are not normalized')
    return canonical,pooling


def candidates(families,threads=4,seed=42):
    from sklearn.linear_model import RidgeClassifier,LogisticRegression
    from sklearn.svm import LinearSVC,SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    output=[]
    def add(family,params,model,view='full'):
        if family in families:output.append(dict(family=family,params=params,model=model,view=view))
    for alpha in (1.,10.,100.):add('ridge',{'alpha':alpha,'solver':'lsqr'},RidgeClassifier(alpha=alpha,solver='lsqr',tol=.001))
    for c in (.1,1.,10.):
        add('logistic',{'C':c},LogisticRegression(C=c,solver='lbfgs',tol=.001,max_iter=300,random_state=seed))
    for c in (.01,.1,1.):add('linear_svc',{'C':c,'dual':False},LinearSVC(C=c,dual=False,tol=.001,max_iter=3000,random_state=seed))
    for c in (1.,10.):add('rbf_svc',{'C':c,'gamma':'scale','max_iter':3000},SVC(C=c,gamma='scale',cache_size=512,max_iter=3000,tol=.001,probability=False,decision_function_shape='ovr'), 'pca')
    for k in (5,15):add('knn',{'n_neighbors':k,'weights':'distance'},KNeighborsClassifier(n_neighbors=k,weights='distance',algorithm='brute',n_jobs=threads),'pca')
    for family,model in [('random_forest',RandomForestClassifier),('extra_trees',ExtraTreesClassifier)]:
        for leaf in (1,4):add(family,{'n_estimators':200,'min_samples_leaf':leaf,'max_depth':16,'max_features':'sqrt'},model(n_estimators=200,min_samples_leaf=leaf,max_depth=16,max_features='sqrt',n_jobs=threads,random_state=seed))
    for iterations in (100,200):add('hist_gb',{'learning_rate':.1,'max_iter':iterations,'max_leaf_nodes':15,'max_bins':63,'early_stopping':False},HistGradientBoostingClassifier(learning_rate=.1,max_iter=iterations,max_leaf_nodes=15,max_bins=63,early_stopping=False,random_state=seed),'pca')
    for hidden in (64,128):add('mlp',{'hidden_layer_sizes':[hidden],'alpha':.001,'batch_size':256,'max_iter':100,'early_stopping':False},MLPClassifier(hidden_layer_sizes=(hidden,),alpha=.001,batch_size=256,max_iter=100,early_stopping=False,random_state=seed),'pca')
    return output


def select_by_validation(rows):
    selected={}
    for row in rows:
        if row.get('status')!='ok':continue
        family=row['family']
        if family not in selected or row['validation']['macro_f1']>selected[family]['validation']['macro_f1']:
            selected[family]=row
    if not selected:raise ValueError('no successful validation candidate')
    winner=max(selected.values(),key=lambda row:row['validation']['macro_f1'])
    return selected,winner


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--threads',type=int,default=4);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--families',nargs='+',choices=FAMILIES,default=FAMILIES)
    args=parser.parse_args()
    if args.threads<1 or args.threads>4:raise ValueError('threads must be 1..4 on shared CPU')
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    from threadpoolctl import threadpool_limits
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    import sklearn,joblib
    with threadpool_limits(limits=args.threads):
        started=time.perf_counter();caches,manifest=load_features(args.features)
        baseline_path=args.features/'results.json'
        baseline=json.loads(baseline_path.read_text(encoding='utf8')) if baseline_path.exists() else None
        report=dict(seed=args.seed,threads=args.threads,sklearn_version=sklearn.__version__,families=args.families,
                    code_sha256=sha256(Path(__file__)),
                    feature_manifest=manifest,baseline_reference=baseline,candidates=[],selection_complete=False,
                    protocol='Fit preprocessing on TRAIN only; choose each family and overall winner by VAL clip macro F1. Evaluate TEST once per selected family after all validation fits. Fixed declaration order breaks ties.')
        atomic_json(args.output/'results.json',report)
        scaler=StandardScaler();x=scaler.fit_transform(caches['train']['features']);v=scaler.transform(caches['val']['features'])
        components=min(128,x.shape[0]-1,x.shape[1])
        pca=PCA(n_components=components,svd_solver='randomized',iterated_power=3,random_state=args.seed)
        xp=pca.fit_transform(x);vp=pca.transform(v)
        views={'full':(x,v),'pca':(xp,vp)}
        report['preprocessing']=dict(scaler_fit_split='train',pca_fit_split='train',pca_components=components,
              pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()),seconds=time.perf_counter()-started)
        joblib.dump({'scaler':scaler,'pca':pca},args.output/'preprocessors.joblib')
        retained={}
        for index,candidate in enumerate(candidates(args.families,args.threads,args.seed)):
            fit_start=time.perf_counter();row={k:candidate[k] for k in ('family','params','view')};row['id']=index
            row['estimator_parameters']=candidate['model'].get_params(deep=False)
            try:
                train_x,val_x=views[candidate['view']]
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always');candidate['model'].fit(train_x,caches['train']['labels'])
                row['fit_seconds']=time.perf_counter()-fit_start
                row['warnings']=[f'{w.category.__name__}: {w.message}' for w in captured]
                probabilities,pooling=canonical_probabilities(candidate['model'],val_x)
                score=pool_clip_probabilities(caches['val']['windows'],probabilities)
                row.update(status='ok',pooling=pooling,validation={k:v for k,v in score.items() if k!='predictions'},
                           total_seconds=time.perf_counter()-fit_start)
                previous=retained.get(row['family'])
                if previous is None or score['macro_f1']>previous[0]['validation']['macro_f1']:
                    retained[row['family']]=(row,candidate['model'])
            except Exception as exc:
                row.update(status='error',error=f'{type(exc).__name__}: {exc}',total_seconds=time.perf_counter()-fit_start)
            report['candidates'].append(row);atomic_json(args.output/'results.json',report)
            print(json.dumps(row),flush=True)
        selected,winner=select_by_validation(report['candidates'])
        report.update(selection_complete=True,selected_candidate_ids={k:v['id'] for k,v in selected.items()},
                      overall_winner_by_validation=winner['id'])
        atomic_json(args.output/'results.json',report) # Freeze selection before any TEST predictions.
        test_full=scaler.transform(caches['test']['features']);test_pca=pca.transform(test_full)
        report['selected_families']={}
        for family,row in selected.items():
            model=retained[family][1];test_x=test_full if row['view']=='full' else test_pca
            probabilities,pooling=canonical_probabilities(model,test_x)
            score=pool_clip_probabilities(caches['test']['windows'],probabilities)
            report['selected_families'][family]=dict(candidate_id=row['id'],params=row['params'],estimator_parameters=row['estimator_parameters'],validation=row['validation'],test=score,pooling=pooling)
            joblib.dump(model,args.output/f'{family}.joblib');atomic_json(args.output/'results.json',report)
        report.update(complete=True,elapsed_seconds=time.perf_counter()-started)
        atomic_json(args.output/'results.json',report)
        print('COMPLETE',report['elapsed_seconds'],flush=True)


if __name__=='__main__':main()
