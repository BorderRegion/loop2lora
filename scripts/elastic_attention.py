"""A decode bucket with page-indexed KV append and one batched attention read."""

import torch
from torch.nn import functional as F


class DecodePages:
    def __init__(self, keys, values, page_size=16):
        # The input includes the current entry. Only the historical prefix is installed.
        self.page_size = page_size
        self.width = len(keys)
        lengths = [k.size(2) for k in keys]
        self.max_length = max(lengths)
        self.uniform = len(set(lengths)) == 1
        device = keys[0].device
        lengths_tensor = torch.tensor(lengths, device=device)
        positions = torch.arange(self.max_length, device=device)
        self.mask = (positions[None] < lengths_tensor[:, None])[:, None, None, :]
        self.page_cols = positions // page_size
        self.offsets = positions % page_size
        self.last_cols = ((lengths_tensor - 1) // page_size)[:, None]
        self.last_offsets = (lengths_tensor - 1) % page_size
        columns = (self.max_length + page_size - 1) // page_size
        # Interleave rows in the physical pool. Page zero is reserved as padding.
        self.table = 1 + torch.arange(columns * self.width, device=device).reshape(columns, self.width).T.contiguous()
        self.table.masked_fill_(torch.arange(columns, device=device)[None] * page_size >= lengths_tensor[:, None], 0)
        shape = ((1 + columns*self.width)*page_size, keys[0].size(1), keys[0].size(3))
        self.keys = keys[0].new_zeros(shape)
        self.values = values[0].new_zeros(shape)
        addresses = self.addresses(self.table)
        for row, (key, value, length) in enumerate(zip(keys, values, lengths)):
            if key.shape != value.shape or key.size(0) != 1:
                raise ValueError("expected matching singleton KV histories")
            index = addresses[row, :length-1]
            self.keys.index_copy_(0, index, key[0, :, :-1].transpose(0, 1).contiguous())
            self.values.index_copy_(0, index, value[0, :, :-1].transpose(0, 1).contiguous())
        self.current_k = torch.stack([k[0, :, -1] for k in keys])
        self.current_v = torch.stack([v[0, :, -1] for v in values])

    def addresses(self, table):
        return table.index_select(1, self.page_cols) * self.page_size + self.offsets

    def append(self):
        addresses = self.table.gather(1, self.last_cols).reshape(-1) * self.page_size + self.last_offsets
        self.keys.index_copy_(0, addresses, self.current_k)
        self.values.index_copy_(0, addresses, self.current_v)

    def read(self, table):
        addresses = self.addresses(table).reshape(-1)
        shape = (self.width, self.max_length, self.keys.size(1), self.keys.size(2))
        k = self.keys.index_select(0, addresses).view(shape).transpose(1, 2).contiguous()
        v = self.values.index_select(0, addresses).view(shape).transpose(1, 2).contiguous()
        return k, v

    def attend(self, q, table, ouro_attention=None):
        k, v = self.read(table)
        if ouro_attention is None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None if self.uniform else self.mask,
                                                  dropout_p=0.0, is_causal=False)
        # Ouro's pinned reference uses native eager matmul/softmax with GQA.
        native, module = ouro_attention
        mask = None
        if not self.uniform:
            mask = torch.zeros_like(self.mask, dtype=q.dtype).masked_fill_(~self.mask, torch.finfo(q.dtype).min)
        value, _ = native(module, q, k, v, mask, scaling=module.scaling)
        return value.transpose(1, 2)
