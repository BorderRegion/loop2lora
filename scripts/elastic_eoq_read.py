"""Read and causally mask Ouro history once per request/visit, batching equally wide rows."""

from collections import defaultdict
from dataclasses import dataclass

import torch


@dataclass
class ReadPlan:
    rows: list
    owners: torch.Tensor
    columns: torch.Tensor
    mask: torch.Tensor


def make_plans(groups, lengths, like, combine):
    partitions = defaultdict(list)
    for index, row in enumerate(groups):
        partitions[len(row) if combine else index].append(row)
    plans = []
    for rows in partitions.values():
        spans = [lengths[row[-1]] for row in rows]
        maximum = max(spans)
        device = like.device
        columns = torch.arange(maximum, device=device)
        # Tail padding can only address the row's own last valid KV position.
        source = torch.minimum(columns[None, :], torch.tensor(spans, device=device)[:, None]-1)
        owners = torch.tensor([row[0] for row in rows], device=device).repeat_interleave(maximum)
        ends = torch.tensor([[lengths[i] for i in row] for row in rows], device=device)
        future = columns[None, None, :] >= ends[:, :, None]
        mask = like.new_zeros(len(rows), 1, len(rows[0]), maximum)
        mask.masked_fill_(future[:, None], torch.finfo(like.dtype).min)
        plans.append(ReadPlan(rows, owners, source.flatten(), mask))
    return plans


def read_rows(attend, module, plans, queries, arena_k, arena_v, base):
    outputs = [None]*len(queries)
    for plan in plans:
        n, _, width, span = plan.mask.shape
        indices = base.index_select(0, plan.owners) + plan.columns
        k, v = (arena.index_select(0, indices).view(n, span, *arena.shape[1:]).transpose(1, 2).contiguous()
                for arena in (arena_k, arena_v))
        q = torch.cat([torch.cat([queries[i] for i in row], dim=2) for row in plan.rows])
        values, _ = attend(module, q, k, v, plan.mask, scaling=module.scaling, dropout=0.0)
        values = values.reshape(n, width, -1)
        for b, row in enumerate(plan.rows):
            for j, i in enumerate(row):
                outputs[i] = values[b:b+1, j:j+1]
    return outputs
