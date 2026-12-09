"""Transfer the SLiM encoder from NTU-60 to KDAE."""

import json
import sys

import torch
from torch import nn
from torch.nn import functional as F

from preprocess import CLASSES, SHAPE

WEIGHTS_REPO = "JeonghyeokDo/SLiM"
WEIGHTS_REVISION = "6b3e488"
WEIGHTS_SUBFOLDER = "ntu60_xsub"

# Positional embedding row zero is CLS. Other rows follow the joint order.
KDAE_ROWS = (0, 1, 4, 5)
NTU_ROWS = (0, 1, 3, 4)


def load_encoder(source, weights, pretrained):
    sys.path.insert(0, str(source.resolve()))
    from slim.hub import SLiMEncoder
    from slim.layers import attention

    if not attention.XFORMERS_AVAILABLE:
        def sdpa(query, key, value, attn_bias=None):
            inputs = [tensor.transpose(1, 2) for tensor in (query, key, value)]
            return F.scaled_dot_product_attention(*inputs, attn_mask=attn_bias).transpose(1, 2)

        attention.memory_efficient_attention = sdpa
        attention.unbind = torch.unbind
        attention.XFORMERS_AVAILABLE = True

    if weights is None:
        from huggingface_hub import hf_hub_download

        config_path = hf_hub_download(
            WEIGHTS_REPO, "config.json", subfolder=WEIGHTS_SUBFOLDER, revision=WEIGHTS_REVISION
        )
    else:
        config_path = weights / "config.json"
    with open(config_path, encoding="utf-8") as stream:
        config = json.load(stream)
    encoder = SLiMEncoder.from_config({**config, "img_size": list(SHAPE[1:])})
    if pretrained:
        if weights is None:
            upstream = SLiMEncoder.from_pretrained(
                WEIGHTS_REPO, subfolder=WEIGHTS_SUBFOLDER, revision=WEIGHTS_REVISION
            )
        else:
            upstream = SLiMEncoder.from_pretrained(str(weights))
        state = upstream.state_dict()
        positions = encoder.pos_embed.detach().clone()
        positions[:, KDAE_ROWS] = state["pos_embed"][:, NTU_ROWS]
        state["pos_embed"] = positions
        encoder.load_state_dict(state, strict=True)
    return encoder


class EmotionModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(2 * encoder.embed_dim, len(CLASSES))
        self.last_blocks = None

    def set_encoder_stage(self, last_blocks):
        self.last_blocks = last_blocks
        self.encoder.requires_grad_(last_blocks is None)
        if last_blocks:
            self.encoder.blocks[-last_blocks:].requires_grad_(True)
            self.encoder.norm.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.last_blocks is not None:
            self.encoder.eval()
            if self.last_blocks:
                self.encoder.blocks[-self.last_blocks:].train()
                self.encoder.norm.train()
        return self

    def forward(self, x):
        ((patches, cls),) = self.encoder.get_intermediate_layers(
            x.unsqueeze(-1), n=1, return_class_token=True
        )
        return self.head(torch.cat((cls, patches.mean(dim=1)), dim=1))
