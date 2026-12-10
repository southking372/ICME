"""CPU contract tests with tiny stand-ins; no model downloads or HPC access."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import ChronosEncoder, SensorLLM


class Tokenizer:
    eos_token_id = 1

    def __init__(self):
        self.special = {}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + ord(c) % 14 for c in text]}

    def add_special_tokens(self, data):
        self.special = {s: 16+i for i, s in enumerate(data['additional_special_tokens'])}

    def convert_tokens_to_ids(self, token):
        return self.special[token]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Embedding(16, 4)

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, inputs_embeds, attention_mask, **kwargs):
        self.last_mask = attention_mask.detach().clone()
        # A causal computation whose state depends on every visible input.
        hidden = (inputs_embeds * attention_mask[..., None]).cumsum(1)
        return SimpleNamespace(last_hidden_state=hidden)


class Encoder(nn.Module):
    hidden_size = 3

    def forward(self, normalized):
        x = torch.tensor(np.nan_to_num(normalized).T.tolist(), dtype=torch.float32)
        x = torch.cat((x, x.new_ones((len(x), 1))), dim=1)
        mask = torch.tensor(np.isfinite(normalized).T.tolist(), dtype=torch.bool)
        mask = torch.cat((mask, mask.new_ones((len(mask), 1))), dim=1)
        return torch.stack((x, x*x, torch.ones_like(x)), dim=-1), mask


def make_model():
    torch.manual_seed(7)
    return SensorLLM(Backbone(), nn.Linear(4, 16, bias=False), Tokenizer(),
                     Encoder(), ['elbow', 'distance'], projector_hidden=6,
                     projector_hidden2=8, max_length=2048)


def record(short=False):
    return {'values': [[0., 2.], [1., None], [3., 4.]],
            'channel_indices': [0, 1], 'clip_id': 'clip',
            'question': 'Trend?' if short else 'Describe changes in this window?',
            'answer': 'Increasing.', 'classes': ['happy', 'sad']}


class ModelTests(unittest.TestCase):
    def test_architecture_and_special_ids(self):
        m = make_model()
        self.assertEqual([p.out_features for p in m.projector if isinstance(p, nn.Linear)], [6, 8, 4])
        self.assertIsNone(m.classifier.bias)
        actual = m.embed_text([2, 16, 19])
        self.assertTrue(torch.equal(actual[1], m.boundaries[0, 0]))
        self.assertTrue(torch.equal(actual[2], m.boundaries[1, 1]))
        with self.assertRaises(ValueError):
            m.embed_text([1000])

    def test_answer_shift_full_vocab_and_gradients(self):
        m = make_model()
        r = record()
        x, mask, labels = m.row(r, answer=True)
        self.assertEqual(m.token_count(r, answer=True), len(x))
        h = m.backbone(inputs_embeds=x[None], attention_mask=mask[None]).last_hidden_state[0]
        selected = labels[1:] != -100
        logits = m.lm_head(h[:-1][selected])
        self.assertEqual(logits.shape[-1], 20)
        # New frozen output rows have the original head's mean weight.
        expected = F.linear(h[:-1][selected], m.lm_head.mean_row[None])
        self.assertTrue(torch.allclose(logits[:, 16:], expected.expand(-1, 4)))
        expected_loss = F.cross_entropy(logits, labels[1:][selected])
        actual_loss = m([r], answer_chunk=3)
        self.assertTrue(torch.allclose(actual_loss, expected_loss, atol=1e-5))
        actual_loss.backward()
        self.assertIsNotNone(m.boundaries.grad)
        self.assertGreater(float(m.boundaries.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is not None for p in m.projector.parameters()))
        self.assertTrue(all(p.grad is None for p in m.backbone.parameters()))
        self.assertTrue(all(p.grad is None for p in m.lm_head.parameters()))
        self.assertTrue(all(p.grad is None for p in m.classifier.parameters()))

    def test_stage2_last_real_padding_and_freezing(self):
        m = make_model()
        m.set_stage('classify')
        first = record()
        second = record(True)
        second['values'] = second['values'][:2]
        # Different lengths exercise gathering the last real row, not padding.
        single = torch.cat((m([first]), m([second])))
        batched = m([first, second])
        self.assertTrue(torch.allclose(single, batched, atol=1e-5))
        F.cross_entropy(batched, torch.tensor([0, 1])).backward()
        self.assertIsNone(m.boundaries.grad)
        self.assertTrue(all(p.grad is not None for p in m.projector.parameters()))
        self.assertIsNotNone(m.classifier.weight.grad)
        self.assertTrue(all(p.grad is None for p in m.backbone.parameters()))
        self.assertTrue(bool((m.backbone.last_mask == 0).any()))

    def test_mask_and_context_overflow(self):
        m = make_model()
        _, mask, _ = m.row(record(), answer=True)
        self.assertEqual(int((mask == 0).sum()), 1)
        m.max_length = 5
        with self.assertRaisesRegex(ValueError, 'max_length'):
            m.row(record(), answer=True)

    def test_missing_stats_and_token_count(self):
        m = make_model()
        m.set_stage('classify')
        r = record()
        r['values'] = [[0., None], [1., None]]
        x, _, _ = m.row(r)
        self.assertEqual(m.token_count(r), len(x))
        raw = np.array(r['values'], dtype=float)
        _, question = m.text_parts(r, raw, np.array([.5, 0.]), np.array([.5, 0.]))
        self.assertIn('distance: mean=unavailable, std=unavailable', question)

    def test_cached_readout_features_match_original_logits(self):
        m = make_model()
        with self.assertRaisesRegex(ValueError, 'classification mode'):
            m([record()], return_features=True)
        m.set_stage('classify')
        m.requires_grad_(False).eval()
        with torch.no_grad():
            features = m([record(), record(short=True)], return_features=True)
            logits = m([record(), record(short=True)])
        self.assertEqual(features.dtype, torch.float32)
        self.assertFalse(features.requires_grad)
        self.assertTrue(torch.allclose(m.classifier(features), logits))

    def test_llama_chat_roles_and_answer_termination(self):
        class LlamaTokenizer(Tokenizer):
            bos_token = '<|begin_of_text|>'

            def get_vocab(self):
                return {'<|start_header_id|>': 4, '<|eot_id|>': 1}

        m = SensorLLM(Backbone(), nn.Linear(4, 16, bias=False), LlamaTokenizer(),
                     Encoder(), ['elbow', 'distance'], projector_hidden=6,
                     projector_hidden2=8, max_length=2048)
        r = record()
        raw = np.array(r['values'], dtype=float)
        before, after = m.text_parts(r, raw, np.zeros(2), np.ones(2))
        self.assertTrue(before.startswith('<|begin_of_text|><|start_header_id|>system'))
        self.assertTrue(before.endswith('<|start_header_id|>user<|end_header_id|>\n\n'))
        self.assertTrue(after.endswith('<|start_header_id|>assistant<|end_header_id|>\n\n'))
        self.assertEqual(m.answer_ids(r), m.tokenizer(r['answer'])['input_ids'] + [1])
        self.assertEqual(m.token_count(r, answer=True), len(m.row(r, answer=True)[0]))

    def test_direct_chronos_bins_and_eos(self):
        class StubEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

        class StubPipeline:
            def __init__(self):
                self.tokenizer = SimpleNamespace(boundaries=torch.tensor([-1e20, -.75, 0., .75, 1e20]),
                    config=SimpleNamespace(n_special_tokens=2, pad_token_id=0, eos_token_id=1))
                self.model = self

            def encode(self, ids, mask):
                self.ids, self.mask = ids, mask
                return ids[..., None].float()

        enc = ChronosEncoder.__new__(ChronosEncoder)
        nn.Module.__init__(enc)
        enc.pipeline = StubPipeline()
        enc.encoder = StubEncoder()
        enc.context_length = 4
        _, mask = enc(np.array([[-.5], [.5], [np.nan]], dtype=np.float32))
        # Stock mean scaling would turn ±.5 into ±1 and choose different bins.
        self.assertEqual(enc.pipeline.ids.tolist(), [[4, 5, 0, 1]])
        self.assertEqual(mask.tolist(), [[True, True, False, True]])
        with self.assertRaisesRegex(ValueError, 'Chronos context'):
            enc(np.zeros((5, 1)))
        short = np.array([[-.5, .5], [.5, np.nan]], dtype=np.float32)
        long = np.zeros((4, 1), dtype=np.float32)
        encoded = enc.encode_many([short, long])
        # Short-series EOS at2, NOT the batch-wide endpoint4.
        self.assertEqual(enc.pipeline.ids.tolist(), [[4,5,1,0,0],[5,0,1,0,0],[5,5,5,5,1]])
        self.assertEqual(enc.pipeline.mask.tolist(), [[1,1,1,0,0],[1,0,1,0,0],[1,1,1,1,1]])
        self.assertEqual([tuple(x.shape) for x,_ in encoded], [(2,3,1),(1,5,1)])

    def test_batched_encoder_preserves_loss_and_gradient(self):
        class BatchEncoder(Encoder):
            calls = 0
            def encode_many(self, windows):
                self.calls += 1
                return [super(BatchEncoder,self).forward(x) for x in windows]
        serial, batched = make_model(), make_model()
        batched.encoder = BatchEncoder()
        rows = [record(), record(short=True)]
        rows[1]['values'] = rows[1]['values'][:2]
        loss_serial, loss_batched = serial(rows), batched(rows)
        self.assertEqual(batched.encoder.calls, 1)
        self.assertTrue(torch.allclose(loss_serial, loss_batched))
        loss_serial.backward()
        loss_batched.backward()
        self.assertTrue(torch.allclose(serial.boundaries.grad,batched.boundaries.grad))
        for a,b in zip(serial.projector.parameters(),batched.projector.parameters()):
            self.assertTrue(torch.allclose(a.grad,b.grad))


if __name__ == '__main__':
    unittest.main()
