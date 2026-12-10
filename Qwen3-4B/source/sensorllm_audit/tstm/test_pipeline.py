"""Exercise both actual training entry points with tiny CPU stand-ins."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from .data import CLASSES
from .model import SensorLLM
from .test_model import Backbone, Encoder, Tokenizer
from .train import main


class PipelineTests(unittest.TestCase):
    def test_alignment_then_classification_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'data'
            data.mkdir()
            channels = [f'channel_{i}' for i in range(61)]
            (data/'metadata.json').write_text(json.dumps({'channels':channels, 'classes':CLASSES,
                'ruleset':'test', 'sample_rate':10., 'format':1, 'grid_step_s':.1}), encoding='utf8')
            clips = []
            for split in ('train', 'val', 'test'):
                values = np.arange(5*61, dtype=np.float32).reshape(5,61)
                np.savez(data/f'{split}.npz', values=values, valid=np.ones_like(values, dtype=bool), edges=np.arange(6)/10)
                clips.append({'id':split, 'dataset':'berd', 'subject':split, 'split':split,
                              'label':0, 'path':f'{split}.csv', 'file':f'{split}.npz','n_points':5})
            (data/'clips.json').write_text(json.dumps(clips), encoding='utf8')
            def fake_language(*args):
                return Backbone(), nn.Linear(4,16,bias=False), Tokenizer()
            def small_model(*args, **kwargs):
                kwargs.update(projector_hidden=6, projector_hidden2=8)
                return SensorLLM(*args, **kwargs)
            common = ['--data',str(data),'--dataset','berd','--llm','fake','--chronos','fake',
                      '--device','cpu','--dtype','float32','--no-checkpointing',
                      '--epochs','1','--batch-size','1','--grad-accum','1',
                      '--max-steps','1','--max-length','30000',
                      '--qa-types','both','--align-val-metric','task_macro_loss','--align-sensor-check','2']
            with patch('sensorllm_audit.tstm.model.load_language_model', fake_language), \
                 patch('sensorllm_audit.tstm.model.ChronosEncoder', lambda *args: Encoder()), \
                 patch('sensorllm_audit.tstm.model.SensorLLM', small_model), \
                 contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv', ['train','--mode','align','--output',str(root/'align'),*common]):
                    main()
                checkpoint = root/'align'/'adapter.pt'
                self.assertTrue(checkpoint.exists())
                state = torch.load(checkpoint, weights_only=False)
                self.assertEqual(state['optimizer_steps'],1)
                with patch('sys.argv', ['train','--mode','classify','--output',str(root/'classify'),
                                       '--alignment',str(checkpoint),*common]):
                    main()
                with patch('sys.argv', ['train','--mode','align','--output',str(root/'align_full'),
                                       *common,'--max-steps','0','--batch-size','64']):
                    main()
                with patch('sys.argv', ['train','--mode','classify','--output',str(root/'full'),
                                       '--alignment',str(root/'align_full'/'adapter.pt'),*common,'--max-steps','0']):
                    main()
            result = json.loads((root/'classify'/'results.json').read_text())
            self.assertTrue(result['smoke_only'])
            self.assertIsNone(result['test'])
            self.assertEqual(result['selected_epoch'],1)
            full = json.loads((root/'full'/'results.json').read_text())
            self.assertFalse(full['smoke_only'])
            self.assertEqual(len(full['test']['predictions']),1)
            self.assertEqual(full['test']['predictions'][0]['clip_id'],'test')
            aligned = json.loads((root/'align_full'/'results.json').read_text())
            self.assertFalse(aligned['smoke_only'])
            self.assertIsNone(aligned['test'])
            self.assertTrue(np.isfinite(aligned['selected_validation']['loss']))
            val = aligned['selected_validation']
            self.assertEqual(set(val['by_task']), {'analysis','summary'})
            self.assertAlmostEqual(val['task_macro_loss'],np.mean([r['loss'] for r in val['by_task'].values()]))
            self.assertEqual(set(val['sensor_check']), {'analysis','summary'})
            self.assertTrue((root/'align_full'/'last.pt').exists())


if __name__ == '__main__':
    unittest.main()
