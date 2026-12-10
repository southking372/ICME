"""Cache the final hidden states of a validation-selected stage-2 checkpoint."""
import argparse
from pathlib import Path
import json
import time
import torch
from .data import load_bundle, classification_windows, CLASSES
from .train import bundle_signature
from .model import ChronosEncoder, SensorLLM, load_language_model
from .frozen_readout import extract_features, score_features, file_sha256
from .benchmark import write_report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=16)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    r=saved['recipe']
    if saved['stage']!='classify' or saved.get('smoke_only') is not False:raise ValueError('Require formal stage2 checkpoint')
    metadata,clips=load_bundle(r['data']);clips=[c for c in clips if c['dataset']==r['dataset']]
    if bundle_signature(metadata,clips)!=r['signature']:raise ValueError('Source data mismatch')
    for k in ('channels','classes','ruleset'):
        if metadata[k]!=r[k]:raise ValueError('Source schema mismatch')
    started=time.perf_counter()
    torch.manual_seed(r['seed'])
    backbone,head,tokenizer=load_language_model(r['llm'],'cuda:0',torch.bfloat16,r['llm_kind'],r['attention'])
    encoder=ChronosEncoder(r['chronos'],'cuda:0',torch.bfloat16)
    model=SensorLLM(backbone,head,tokenizer,encoder,metadata['channels'],max_length=r['max_length'])
    model.load_adapter(saved['adapter']);model.set_stage('classify');model.requires_grad_(False);model.eval()
    args.output.mkdir(parents=True)
    provenance={k:r[k] for k in ('signature','channels','classes','ruleset','llm','chronos','llm_kind','window_points')}
    provenance.update(stride=r.get('stride') or r['window_points']//2,
        alignment_sha256=file_sha256(r['alignment']),
        alignment_epoch=torch.load(r['alignment'],map_location='cpu',weights_only=False)['epoch'],
        stage2_checkpoint_sha256=file_sha256(args.checkpoint),stage2_epoch=saved['epoch'],
        feature_stage='after supervised stage2 projector training',
        extraction_code_sha256={n:file_sha256(Path(__file__).with_name(n)) for n in ('model.py','data.py','extract_stage2_features.py','frozen_readout.py')})
    write_report(args.output/'recipe.json',{**r,'feature_provenance':provenance,'source_checkpoint':args.checkpoint,'feature_batch_size':args.batch_size})
    caches={};scores={}
    for split in ('train','val','test'):
        rows=classification_windows([c for c in clips if c['split']==split],r['window_points'],provenance['stride'])
        for row in rows:row['classes']=CLASSES
        caches[split]=extract_features(model,rows,args.batch_size,args.output/f'features_{split}.pt',provenance,split)
        scores[split]=score_features(model.classifier,caches[split],model.device)
        print('EXTRACTED',split,{k:v for k,v in scores[split].items() if k not in ('predictions','confusion','per_class_f1')},flush=True)
        write_report(args.output/'feature_caches.json',{s:dict(path=f'features_{s}.pt',sha256=c['cache_file_sha256'],provenance=provenance) for s,c in caches.items()})
    expected=json.loads(args.checkpoint.with_name('results.json').read_text())
    for split,key in (('val','selected_validation'),('test','test')):
        for metric in ('accuracy','macro_f1'):
            if abs(scores[split][metric]-expected[key][metric])>1e-6:raise ValueError(f'Cached head {split} {metric} does not reproduce original stage2 result')
    write_report(args.output/'results.json',dict(selected_epoch=saved['epoch'],selected_validation=scores['val'],test=scores['test'],
        source_checkpoint=str(args.checkpoint),provenance=provenance,original_head_reproduced=True,runtime_seconds=time.perf_counter()-started))
    print('STAGE2_EXTRACTION_COMPLETE',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()
