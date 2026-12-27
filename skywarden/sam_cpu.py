"""Run SAM's global image attention one head at a time on CPU."""

import torch
from segment_anything.modeling.image_encoder import add_decomposed_rel_pos
from torch import nn


class SequentialHeadAttention(nn.Module):
    """Reuse the trained projections and full attention field with a smaller working set."""

    def __init__(self, attention):
        super().__init__()
        self.qkv = attention.qkv
        self.proj = attention.proj
        self.num_heads = attention.num_heads
        self.scale = attention.scale
        self.use_rel_pos = attention.use_rel_pos
        if self.use_rel_pos:
            self.rel_pos_h = attention.rel_pos_h
            self.rel_pos_w = attention.rel_pos_w

    def forward(self, x):
        batch, height, width, channels = x.shape
        size = (height, width)
        projected = self.qkv(x).reshape(batch, height * width, 3, self.num_heads, -1)
        heads = []
        # Each head sees all image tokens. Only the order of computation changes.
        for head in projected.unbind(dim=3):
            query, key, value = head.unbind(dim=2)
            scores = (query * self.scale) @ key.transpose(-2, -1)
            if self.use_rel_pos:
                scores = add_decomposed_rel_pos(
                    scores, query, self.rel_pos_h, self.rel_pos_w, size, size
                )
            heads.append(scores.softmax(dim=-1) @ value)
            del scores
        output = torch.cat(heads, dim=-1).reshape(batch, height, width, channels)
        return self.proj(output)
