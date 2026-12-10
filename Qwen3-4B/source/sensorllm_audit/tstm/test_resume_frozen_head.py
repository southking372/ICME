"""A tiny cached run verifies continuation, patience and best rollback."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from .data import CLASSES
from .frozen_readout import file_sha256
from .resume_frozen_head import main, score


class ResumeHeadTests(unittest.TestCase):
    def test_five_non_improvements_preserve_previous_best(self):
        with TemporaryDirectory() as temporary:
            source=Path(temporary)/'source';source.mkdir()
            output=Path(temporary)/'output'
            provenance={'signature':'synthetic','classes':CLASSES}
            manifest={};caches={}
            for split in ('train','val','test'):
                rows=[dict(clip_id=f'{split}{i}',dataset='berd',subject=split,label=i,split=split,start=0.,end=3.1) for i in range(7)]
                c=dict(features=torch.zeros(7,2560),labels=torch.arange(7),windows=rows,split=split,provenance=provenance)
                torch.save(c,source/f'features_{split}.pt');caches[split]=c
                manifest[split]=dict(path=f'features_{split}.pt',sha256=file_sha256(source/f'features_{split}.pt'),provenance=provenance)
            (source/'feature_caches.json').write_text(json.dumps(manifest))
            head=torch.nn.Linear(2560,7,bias=False)
            optimizer=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=0)
            validation=score(head,caches['val'],'cpu',torch.ones(7)/7)
            recipe=dict(frozen_readout=True,classes=CLASSES,feature_provenance=provenance,batch_size=7,grad_accum=1,seed=42,shuffle_buffer=7)
            saved=dict(stage='classify',smoke_only=False,recipe=recipe,epoch=8,optimizer_steps=8,
                       optimizer=optimizer.state_dict(),adapter={'classifier':head.state_dict(),'projector':{}},
                       history=[dict(epoch=8,validation=validation)])
            for filename in ('last.pt','adapter.pt'):torch.save(saved,source/filename)
            with patch.object(sys,'argv',['resume','--source',str(source),'--output',str(output),'--device','cpu','--lr','0.0002']):main()
            result=json.loads((output/'results.json').read_text())
            self.assertTrue(result['early_stopped'])
            self.assertEqual(result['stopped_epoch'],13)
            self.assertEqual(result['selected_epoch'],8)
            self.assertEqual(len(result['history']),6)
            self.assertAlmostEqual(result['selected_validation']['window_loss'],torch.log(torch.tensor(7.)).item(),places=6)
            best=torch.load(output/'adapter.pt',map_location='cpu',weights_only=False)
            self.assertTrue(torch.equal(best['adapter']['classifier']['weight'],saved['adapter']['classifier']['weight']))
            self.assertEqual(result['feature_extraction_seconds'],0)


if __name__=='__main__':unittest.main()
