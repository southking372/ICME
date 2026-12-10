"""Frozen Chronos + frozen causal LM; trainable alignment and channel boundaries.

No numeric values are serialized as the sensor input. Each observed timestep
keeps its own Chronos embedding, including the encoder EOS embedding.
"""
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import instance_normalize


def text_ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


class FrozenVocabularyHead(nn.Module):
    """Mean-initialized added output rows without duplicating the large head."""
    def __init__(self, original, added_ids):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.register_buffer("added_ids", torch.tensor(added_ids, device=original.weight.device))
        self.register_buffer("mean_row", original.weight.detach().float().mean(0).to(original.weight.dtype))
        self.output_size = max(original.weight.shape[0], max(added_ids) + 1)

    def forward(self, hidden):
        logits = self.original(hidden)
        mean_logits = F.linear(hidden, self.mean_row[None, :])
        if self.output_size > logits.shape[-1]:
            logits = torch.cat((logits, mean_logits.expand(*logits.shape[:-1], self.output_size-logits.shape[-1])), dim=-1)
        # Added tokens can occupy unused padded vocabulary rows (e.g. Qwen).
        logits = logits.clone()
        logits[..., self.added_ids] = mean_logits
        return logits


def load_language_model(path, device, dtype, kind="auto", attention="sdpa"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path)
    if kind == "auto":
        lm = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=dtype, attn_implementation=attention,
        ).to(device)
        backbone = lm.base_model
        head = lm.get_output_embeddings()
    else:
        # Existing project's Qwen3.5 checkpoint is multimodal. Load its text
        # submodel strictly rather than silently leaving missing weights random.
        from transformers import Qwen3_5Config, Qwen3_5TextModel
        from safetensors.torch import load_file
        config = Qwen3_5Config.from_pretrained(path).text_config
        config._attn_implementation = attention
        index = Path(path) / "model.safetensors.index.json"
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        state, output_weight = {}, None
        for shard in shards:
            for name, value in load_file(str(Path(path) / shard)).items():
                if name.startswith("model.language_model."):
                    state[name[len("model.language_model."):]] = value
                elif name == "lm_head.weight":
                    output_weight = value
        backbone = Qwen3_5TextModel(config)
        backbone.load_state_dict(state, strict=True)
        del state
        backbone = backbone.to(device=device, dtype=dtype)
        head = nn.Linear(config.hidden_size, config.vocab_size, bias=False).to(device=device, dtype=dtype)
        if output_weight is None:
            if not config.tie_word_embeddings:
                raise ValueError("Untied Qwen output head missing from checkpoint")
            head.weight = backbone.get_input_embeddings().weight
        else:
            head.weight.data.copy_(output_weight.to(device=device, dtype=dtype))
    for module in (backbone, head):
        module.requires_grad_(False)
        module.eval()
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define EOS")
    return backbone, head, tokenizer


class ChronosEncoder(nn.Module):
    def __init__(self, path, device, dtype):
        super().__init__()
        from chronos import ChronosPipeline
        self.pipeline = ChronosPipeline.from_pretrained(path, device_map=str(device), torch_dtype=dtype)
        self.encoder = self.pipeline.model.model
        self.encoder.requires_grad_(False).eval()
        self.hidden_size = self.encoder.config.d_model
        self.context_length = self.pipeline.model.config.context_length
        if not self.pipeline.model.config.use_eos_token:
            raise ValueError("Paper recipe requires Chronos EOS")

    @torch.no_grad()
    def forward(self, normalized):
        return self.encode_many([normalized])[0]

    @torch.no_grad()
    def encode_many(self, windows):
        """Batch frozen encoder calls across all rows and channels.

        EOS stays immediately after each real series. Moving it to the shared
        padded endpoint would change T5's relative positions and embeddings.
        """
        if not windows:
            return []
        if any(x.shape[0] > self.context_length for x in windows):
            raise ValueError("Window exceeds Chronos context; refusing silent truncation")
        # Released SensorLLM uses StanNormalizeUniformBins, not stock Chronos
        # MeanScaleUniformBins. instance_normalize already supplied z scores;
        # quantize them directly so a second scaling cannot change the signal.
        tokenizer = self.pipeline.tokenizer
        config = tokenizer.config
        size = sum(x.shape[1] for x in windows)
        longest = max(x.shape[0] for x in windows)
        ids = torch.full((size, longest+1), config.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        offset = 0
        slices = []
        for window in windows:
            context = torch.tensor(window.T.tolist(), dtype=torch.float32)
            observed = torch.isfinite(context)
            tokens = torch.bucketize(context.contiguous(), tokenizer.boundaries.cpu(), right=True)
            tokens += config.n_special_tokens
            tokens[~observed] = config.pad_token_id
            channels, length = context.shape
            ids[offset:offset+channels, :length] = tokens
            ids[offset:offset+channels, length] = config.eos_token_id
            mask[offset:offset+channels, :length] = observed
            mask[offset:offset+channels, length] = True
            slices.append((offset, channels, length))
            offset += channels
        device = next(self.encoder.parameters()).device
        encoded = self.pipeline.model.encode(ids.to(device), mask.to(device))
        mask = mask.to(device)
        return [(encoded[start:start+channels, :length+1], mask[start:start+channels, :length+1])
                for start, channels, length in slices]


class SensorLLM(nn.Module):
    def __init__(self, backbone, lm_head, tokenizer, encoder, channels,
                 projector_hidden=2048, classes=7, max_length=4096,
                 projector_hidden2=3072):
        super().__init__()
        self.backbone, self.lm_head = backbone, lm_head
        self.tokenizer, self.encoder = tokenizer, encoder
        self.channels = list(channels)
        self.max_length = max_length
        embedding = backbone.get_input_embeddings()
        hidden = embedding.weight.shape[1]
        self.projector = nn.Sequential(nn.Linear(encoder.hidden_size, projector_hidden),
                                       nn.GELU(), nn.Linear(projector_hidden, projector_hidden2),
                                       nn.GELU(), nn.Linear(projector_hidden2, hidden))
        # This bank represents the 2*C added vocabulary rows. Keeping it separate
        # prevents weight decay from changing any original vocabulary embeddings.
        self.boundaries = nn.Parameter(embedding.weight.detach().float().mean(0).repeat(len(channels), 2, 1))
        self.classifier = nn.Linear(hidden, classes, bias=False)
        self.special_tokens = [f"<{c}_{edge}>" for c in channels for edge in ("start", "end")]
        tokenizer.add_special_tokens({"additional_special_tokens": self.special_tokens})
        self.special_token_ids = [tokenizer.convert_tokens_to_ids(t) for t in self.special_tokens]
        if len(set(self.special_token_ids)) != len(self.special_tokens):
            raise ValueError("Each channel boundary must have a unique tokenizer ID")
        self.lm_head = FrozenVocabularyHead(lm_head, self.special_token_ids)
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, 'get_vocab') else {}
        self.chat_kind = ('llama3' if '<|start_header_id|>' in vocab else
                          'native' if getattr(tokenizer, 'chat_template', None) else 'plain')
        self.answer_end_id = (vocab['<|eot_id|>'] if self.chat_kind == 'llama3' else tokenizer.eos_token_id)
        self.to(device=embedding.weight.device)
        self.set_stage("align")

    @property
    def device(self):
        return self.boundaries.device

    def set_stage(self, stage, tune_projector=True):
        self.stage = stage
        self.backbone.requires_grad_(False)
        self.lm_head.requires_grad_(False)
        self.encoder.requires_grad_(False)
        self.projector.requires_grad_(stage == "align" or tune_projector)
        self.boundaries.requires_grad_(stage == "align")
        self.classifier.requires_grad_(stage == "classify")

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        # Backbone.train() is needed only to activate gradient checkpointing.
        # Pretrained dropout is explicitly disabled by the runner.
        self.lm_head.eval()
        return self

    def embed_text(self, ids):
        ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        # Added tokenizer IDs live in the separate trainable bank rather than
        # indexing beyond the frozen original vocabulary matrix.
        special = torch.tensor(self.special_token_ids, device=self.device)
        matches = ids[:, None] == special[None, :]
        is_special = matches.any(dim=1)
        safe_ids = ids.masked_fill(is_special, 0)
        embedding = self.backbone.get_input_embeddings()
        if bool(((safe_ids < 0) | (safe_ids >= embedding.num_embeddings)).any()):
            raise ValueError("Text includes an ID outside the original vocabulary or boundary bank")
        base = embedding(safe_ids).detach()
        bank = self.boundaries.reshape(-1, self.boundaries.shape[-1])
        selected = bank[matches.long().argmax(dim=1)].to(base.dtype)
        return torch.where(is_special[:, None], selected, base)

    def text_parts(self, record, raw, means, stds):
        indices = record["channel_indices"]
        instruction = (f"Analyze motion time series ({len(raw)} points, sampled at 10 Hz). "
                       "Answer the question using the supplied channel readings.\n")
        if self.stage == "classify":
            observed = np.isfinite(raw)
            if record.get('valid') is not None:
                observed &= np.asarray(record['valid'], dtype=bool)
            statistics = "\nStatistics before instance normalization:\n" + "\n".join(
                f"{self.channels[c]}: mean={means[j]:.6g}, std={stds[j]:.6g}"
                if observed[:, j].any() else f"{self.channels[c]}: mean=unavailable, std=unavailable"
                for j, c in enumerate(indices))
            question = statistics + "\nClassify the movement emotion: " + ", ".join(record["classes"]) + ".\nEmotion:"
        else:
            system = ("A dialogue between a curious researcher and an AI assistant. "
                      "The AI analyzes a sensor time-series dataset (N points, 10Hz sampling rate) "
                      "to answer specific questions. This interaction demonstrates the AI's data "
                      "analysis skills and the potential of human-AI collaboration in interpreting complex data.")
            if self.chat_kind == 'llama3':
                instruction = ((self.tokenizer.bos_token or '') +
                    '<|start_header_id|>system<|end_header_id|>\n\n' + system +
                    '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n')
                question = '\n' + record['question'].strip() + '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
            elif self.chat_kind == 'native':
                marker = 'SENSOR_SEQUENCE_INSERTION_POINT'
                rendered = self.tokenizer.apply_chat_template(
                    [{'role': 'system', 'content': system},
                     {'role': 'user', 'content': marker + '\n' + record['question'].strip()}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                if rendered.count(marker) != 1:
                    raise ValueError('Chat template must preserve sensor insertion marker exactly once')
                instruction, question = rendered.split(marker)
            else:
                question = "\nQuestion: " + record["question"] + "\nAnswer:"
        return instruction, question

    def answer_ids(self, record):
        text = record['answer'].strip() if self.chat_kind != 'plain' else ' ' + record['answer']
        return text_ids(self.tokenizer, text) + [self.answer_end_id]

    def tokenized_text(self, record, raw, means, stds, answer=False):
        instruction, question = self.text_parts(record, raw, means, stds)
        return (text_ids(self.tokenizer, instruction), text_ids(self.tokenizer, question),
                self.answer_ids(record) if answer else [])

    def row_length(self, record, tokenized):
        return sum(map(len, tokenized)) + len(record['channel_indices']) * (len(record['values']) + 3)

    def token_count(self, record, answer=False):
        """Exact row length without loading/encoding any time series."""
        raw = np.asarray(record['values'], dtype=np.float32)
        _, means, stds = instance_normalize(raw, record.get('valid'))
        return self.row_length(record, self.tokenized_text(record, raw, means, stds, answer))

    def row(self, record, answer=False, prepared=None, encoded=None, tokenized=None):
        if prepared is None:
            raw = np.asarray(record["values"], dtype=np.float32)
            normalized, means, stds = instance_normalize(raw, record.get("valid"))
        else:
            raw, normalized, means, stds = prepared
        if tokenized is None:
            tokenized = self.tokenized_text(record, raw, means, stds, answer)
        count = self.row_length(record, tokenized)
        if count > self.max_length:
            raise ValueError(f"{record['clip_id']}: {count} tokens > max_length={self.max_length}; shorten window explicitly")
        ts, ts_mask = self.encoder(normalized) if encoded is None else encoded
        projected = self.projector(ts.to(self.projector[0].weight.dtype))
        indices = record['channel_indices']
        prefix = [self.embed_text(tokenized[0])]
        for local, channel in enumerate(indices):
            bounds = self.boundaries[channel]
            # Keep masked slots in place: removing them would shift the time axis.
            prefix.extend((bounds[:1], projected[local], bounds[1:]))
        prefix.append(self.embed_text(tokenized[1]))
        dtype = self.backbone.get_input_embeddings().weight.dtype
        pieces = [p.to(dtype) for p in prefix]
        x = torch.cat(pieces)
        mask = torch.ones(len(x), dtype=torch.long, device=self.device)
        offset = len(prefix[0])
        for j in range(len(indices)):
            mask[offset + 1:offset + 1 + ts.shape[1]] = ts_mask[j].long()
            offset += ts.shape[1] + 2
        labels = torch.full((len(x),), -100, dtype=torch.long, device=self.device)
        if answer:
            ids = tokenized[2]
            x = torch.cat((x, self.embed_text(ids).to(dtype)))
            mask = torch.cat((mask, mask.new_ones(len(ids))))
            labels = torch.cat((labels, torch.tensor(ids, device=self.device)))
        if len(x) > self.max_length:
            raise ValueError(f"{record['clip_id']}: {len(x)} tokens > max_length={self.max_length}; shorten window explicitly")
        return x, mask, labels

    def forward(self, records, answer_chunk=128, return_features=False, hidden_layers=None):
        if return_features and self.stage != 'classify':
            raise ValueError('Readout features are available only in classification mode')
        prepared, tokenized = [], []
        for record in records:
            raw = np.asarray(record['values'], dtype=np.float32)
            normalized, means, stds = instance_normalize(raw, record.get('valid'))
            prepared.append((raw, normalized, means, stds))
            tokens = self.tokenized_text(record, raw, means, stds, self.stage == 'align')
            count = self.row_length(record, tokens)
            if count > self.max_length:
                raise ValueError(f"{record['clip_id']}: {count} tokens > max_length={self.max_length}")
            tokenized.append(tokens)
        encoded = (self.encoder.encode_many([row[1] for row in prepared])
                   if hasattr(self.encoder, 'encode_many') else [None]*len(records))
        rows = [self.row(r, answer=self.stage == "align", prepared=p, encoded=e, tokenized=t)
                for r, p, e, t in zip(records, prepared, encoded, tokenized)]
        lengths = [len(r[0]) for r in rows]
        size = max(lengths)
        # Right padding only, gather the last real slot for classification.
        x = torch.stack([F.pad(r[0], (0, 0, 0, size-len(r[0]))) for r in rows])
        mask = torch.stack([F.pad(r[1], (0, size-len(r[1]))) for r in rows])
        out = self.backbone(inputs_embeds=x, attention_mask=mask, use_cache=False, return_dict=True,
                            output_hidden_states=hidden_layers is not None)
        if self.stage == "classify" and hidden_layers is not None:
            # Optional depth probe: last real-token states of the requested
            # 1-based decoder layers. Default path below is unchanged.
            total = len(out.hidden_states) - 1
            if any(not 1 <= layer <= total for layer in hidden_layers):
                raise ValueError(f'hidden layer ids out of range 1..{total}: {sorted(hidden_layers)}')
            rows_index = torch.arange(len(rows), device=self.device)
            cols_index = torch.tensor(lengths, device=self.device) - 1
            return {layer: out.hidden_states[layer][rows_index, cols_index].detach().float().cpu()
                    for layer in hidden_layers}
        hidden = out.last_hidden_state
        if self.stage == "classify":
            last = hidden[torch.arange(len(rows), device=self.device), torch.tensor(lengths, device=self.device)-1]
            if return_features:
                return last.float()
            return self.classifier(last.to(self.classifier.weight.dtype))
        labels = torch.stack([F.pad(r[2], (0, size-len(r[2])), value=-100) for r in rows])
        shifted = labels[:, 1:]
        valid = shifted != -100
        states = hidden[:, :-1][valid]
        target = shifted[valid]
        # Full vocabulary CE, computed only at supervised positions. Checkpoint
        # chunks so long answers do not retain B*T*V logits in GPU memory.
        from torch.utils.checkpoint import checkpoint
        losses = []
        for start in range(0, len(target), answer_chunk):
            def loss_chunk(h, y):
                return F.cross_entropy(self.lm_head(h).float(), y, reduction="sum")
            losses.append(checkpoint(loss_chunk, states[start:start+answer_chunk],
                                     target[start:start+answer_chunk], use_reentrant=False))
        return torch.stack(losses).sum() / len(target)

    def adapter_state(self):
        return {"projector": self.projector.state_dict(), "boundaries": self.boundaries.detach().cpu(),
                "classifier": self.classifier.state_dict()}

    def load_adapter(self, state):
        self.projector.load_state_dict(state["projector"], strict=True)
        self.classifier.load_state_dict(state["classifier"], strict=True)
        with torch.no_grad():
            self.boundaries.copy_(state["boundaries"].to(self.device))
