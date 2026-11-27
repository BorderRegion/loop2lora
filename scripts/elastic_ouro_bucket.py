"""Ouro decode buckets with native singleton reductions and shared, indexed KV storage."""

from collections import OrderedDict
from time import perf_counter

import torch


def history_groups(jobs, width):
    """Rows in each group share a request and visit and write contiguous positions in this tick."""
    by_owner = {}
    for i, (slot, visit, pos, _) in enumerate(jobs):
        by_owner.setdefault((slot, visit), []).append((pos, i))
    groups = []
    for owned in by_owner.values():
        previous = None
        for pos, i in sorted(owned):
            if previous is None or pos != previous + 1:
                groups.append([])
            groups[-1].append(i)
            previous = pos
    groups.extend([i] for i in range(len(jobs), width))
    return tuple(tuple(group) for group in groups)


def capture(fn):
    graph = torch.musa.MUSAGraph()
    begin = perf_counter()
    torch.musa.synchronize()
    with torch.musa.graph(graph):
        fn()
    torch.musa.synchronize()
    return graph, (perf_counter()-begin)*1000


class OuroStore:
    def __init__(self, model, capacities, depth):
        cfg = model.config
        self.capacities, self.depth = tuple(capacities), depth
        self.slots = len(capacities)
        self.layers = len(model.model.layers)
        self.base_offsets = []
        total = 0
        for capacity in capacities:
            self.base_offsets.extend(total + d*capacity for d in range(depth))
            total += depth*capacity
        self.stage_stride = total
        self.visit_offsets = torch.tensor(self.base_offsets,device=model.model.embed_tokens.weight.device)
        shape = (self.layers*self.stage_stride, cfg.num_key_value_heads, cfg.head_dim)
        self.keys = model.model.embed_tokens.weight.new_empty(shape)
        self.values = torch.empty_like(self.keys)

    def seed(self, slot, cache, prefix, depth=None):
        # An installing request owns its slot. The next valid write replaces any old tail.
        depth=self.depth if depth is None else depth
        if not 0<depth<=self.depth or len(cache.layers) != self.layers*depth:
            raise ValueError("prefix is missing a target visit")
        for i, item in enumerate(cache.layers):
            visit, layer = divmod(i,self.layers)
            base = layer*self.stage_stride + self.base_offsets[slot*self.depth+visit]
            for arena, src in ((self.keys,item.keys),(self.values,item.values)):
                arena[base:base+prefix].copy_(src[0,:,:prefix].transpose(0,1))

    def position(self, slot, position, depth=None):
        # Only used by the numerical audit. Match the reference order (visit, layer, K/V).
        pieces = []
        for visit in range(self.depth if depth is None else depth):
            for layer in range(self.layers):
                address = layer*self.stage_stride + self.base_offsets[slot*self.depth+visit] + position
                pieces.extend((self.keys[address],self.values[address]))
        return torch.stack(pieces)


class OuroBucket:
    """Record row-local arithmetic in projection order; replay without Python attention loops."""
    def __init__(self, model, source, bank, width, max_attention_graphs=4, attention_layout="native"):
        self.model, self.source, self.bank = model, source, bank
        self.width, self.max_attention_graphs = width, max_attention_graphs
        self.attention_layout=attention_layout
        if attention_layout not in ("native","batched","shared_gather","causal_block","width_groups","separate_groups"):
            raise ValueError("unknown attention layout")
        tr, cfg = model.model, model.config
        if cfg._attn_implementation != "eager" or any(layer.attention_type!="full_attention" for layer in tr.layers):
            raise ValueError("unregistered attention configuration")
        if any(layer.self_attn.scaling!=tr.layers[0].self_attn.scaling for layer in tr.layers):
            raise ValueError("attention stages cannot share this graph")
        self.hidden = tr.embed_tokens.weight.new_zeros(width,1,cfg.hidden_size)
        self.query = torch.empty_like(self.hidden)
        self.key = self.hidden.new_empty(width,1,cfg.num_key_value_heads*cfg.head_dim)
        self.value = torch.empty_like(self.key)
        self.context = torch.zeros_like(self.hidden)
        self.route = torch.zeros(width,device=self.hidden.device,dtype=torch.long)
        self.ends = torch.zeros_like(self.route)
        self.layer_offset = self.route.new_zeros(1)
        self.offsets = torch.arange(bank.layers,device=self.hidden.device,dtype=torch.long)*bank.stage_stride
        self.first = []
        self.second = []
        self.cold_ms = 0.0
        self.attention_graphs = OrderedDict()
        self.attention_captures = self.evictions = 0
        for layer in tr.layers:
            self.first.append(self.record(lambda layer=layer: self.project(layer)))
            self.second.append(self.record(lambda layer=layer: self.finish_layer(layer)))
        self.tail = self.record(self.finish_pass)

    def record(self, fn):
        graph, elapsed = capture(fn)
        self.cold_ms += elapsed
        return graph

    def project(self, layer):
        a = layer.self_attn
        norm = [layer.input_layernorm(x) for x in self.hidden.split(1)]
        for op, target in ((a.q_proj,self.query),(a.k_proj,self.key),(a.v_proj,self.value)):
            torch.cat([op(x) for x in norm],out=target)

    def finish_layer(self, layer):
        projected = [layer.self_attn.o_proj(y) for y in self.context.split(1)]
        residual = [x + layer.input_layernorm_2(y) for x,y in zip(self.hidden.split(1),projected)]
        norm = [layer.post_attention_layernorm(x) for x in residual]
        mlp = layer.mlp
        gate = [mlp.act_fn(mlp.gate_proj(x)) for x in norm]
        up = [mlp.up_proj(x) for x in norm]
        down = [mlp.down_proj(g*u) for g,u in zip(gate,up)]
        torch.cat([x + layer.post_attention_layernorm_2(y) for x,y in zip(residual,down)],out=self.hidden)

    def finish_pass(self):
        tr = self.model.model
        norm = [tr.norm(x) for x in self.hidden.split(1)]
        for h in norm:
            tr.early_exit_gate(h)
        torch.cat(norm,out=self.hidden)

    def attention(self, lengths, actual, layout, groups):
        if layout=="batched":
            span=1<<(max(lengths)-1).bit_length()
            key=(layout,span,actual)
        else:
            key=(layout,tuple(lengths),actual,groups)
        if key in self.attention_graphs:
            self.attention_graphs.move_to_end(key)
            return self.attention_graphs[key][0]
        if len(self.attention_graphs) == self.max_attention_graphs:
            torch.musa.current_stream().synchronize()
            self.attention_graphs.popitem(last=False)
            self.evictions += 1
        device = self.hidden.device
        bank = self.bank
        n = self.model.config.head_dim
        module = self.model.model.layers[0].self_attn
        if layout=="batched":
            columns=torch.arange(span,device=device)

            def packed():
                q,k,v=(x.view(self.width,1,-1,n).transpose(1,2) for x in (self.query,self.key,self.value))
                cos,sin=self.model.model.rotary_emb(self.hidden,self.ends[:,None])
                q,k=self.source.apply_rotary_pos_emb(q,k,cos,sin)
                base=self.layer_offset+bank.visit_offsets.index_select(0,self.route)
                dest=(base+self.ends)[:actual]
                bank.keys.index_copy_(0,dest,k[:actual,:,0])
                bank.values.index_copy_(0,dest,v[:actual,:,0])
                # Padded columns address the last legal position, including for a recycled slot.
                indices=(base[:,None]+torch.minimum(columns[None,:],self.ends[:,None])).flatten()
                key,value=(a.index_select(0,indices).view(self.width,span,-1,n).transpose(1,2).contiguous()
                           for a in (bank.keys,bank.values))
                mask=self.hidden.new_zeros(self.width,1,1,span).masked_fill(
                    columns[None,None,None,:]>self.ends[:,None,None,None],float("-inf"))
                out,_=self.source.eager_attention_forward(module,q,key,value,mask,scaling=module.scaling,dropout=0.0)
                self.context.copy_(out.reshape_as(self.context))

            graph=self.record(packed)
            self.attention_graphs[key]=(graph,packed)
            self.attention_captures+=1
            return graph
        ends = torch.tensor([l-1 for l in lengths],device=device)
        spans = [lengths[group[-1]] for group in groups]
        owners = torch.tensor([g[0] for g,span in zip(groups,spans) for _ in range(span)],device=device)
        columns = torch.tensor([j for span in spans for j in range(span)],device=device)
        rope = [self.model.model.rotary_emb(self.hidden[i:i+1],ends[i:i+1,None]) for i in range(self.width)]
        masks = [self.hidden.new_zeros(1,1,1,l) for l in lengths]
        block_masks = {}
        plans = None
        if layout in ("width_groups", "separate_groups"):
            from elastic_eoq_read import make_plans, read_rows
            plans = make_plans(groups, lengths, self.hidden, layout == "width_groups")
        if layout == "causal_block":
            for group, span in zip(groups,spans):
                if len(group)>1:
                    end = ends[list(group),None]
                    future = torch.arange(span,device=device)[None,:] > end
                    mask = self.hidden.new_zeros(len(group),span).masked_fill(future,torch.finfo(self.hidden.dtype).min)
                    block_masks[group] = mask[None,None]
        def op():
            queries, keys, values = [], [], []
            for i, (cos,sin) in enumerate(rope):
                q,k,v = (x[i:i+1].view(1,1,-1,n).transpose(1,2) for x in (self.query,self.key,self.value))
                q,k = self.source.apply_rotary_pos_emb(q,k,cos,sin)
                queries.append(q)
                keys.append(k[:,:,0])
                values.append(v[:,:,0])
            base = self.layer_offset + bank.visit_offsets.index_select(0,self.route)
            dest = (base+ends)[:actual]
            bank.keys.index_copy_(0,dest,torch.cat(keys[:actual]))
            bank.values.index_copy_(0,dest,torch.cat(values[:actual]))
            if plans is not None:
                out = read_rows(self.source.eager_attention_forward, module, plans, queries,
                                bank.keys, bank.values, base)
                torch.cat(out, out=self.context)
                return
            indices = base.index_select(0,owners) + columns
            histories = [x.index_select(0,indices).split(spans) for x in (bank.keys,bank.values)]
            outputs = [None]*self.width
            for group,k_history,v_history in zip(groups,*histories):
                if group in block_masks:
                    q = torch.cat([queries[i] for i in group],dim=2)
                    k,v = (x.transpose(0,1)[None].contiguous() for x in (k_history,v_history))
                    y,_ = self.source.eager_attention_forward(module,q,k,v,block_masks[group],
                                                              scaling=module.scaling,dropout=0.0)
                    for j,i in enumerate(group):
                        outputs[i] = y[:,j:j+1].reshape(1,1,-1)
                else:
                    for i in group:
                        k,v = (x[:lengths[i]].transpose(0,1)[None].contiguous() for x in (k_history,v_history))
                        y,_ = self.source.eager_attention_forward(module,queries[i],k,v,masks[i],
                                                                  scaling=module.scaling,dropout=0.0)
                        outputs[i] = y.reshape(1,1,-1).contiguous()
            torch.cat(outputs,out=self.context)
        graph = self.record(op)
        # The graph uses storages created before capture. Its Python handle does
        # not own those tensors, so retain the operation closure through eviction.
        self.attention_graphs[key] = (graph,op)
        self.attention_captures += 1
        return graph

    def run(self, jobs, *, attention_layout=None):
        # Each tuple is (slot, zero-based visit, position, 1x1xd hidden).
        if not 0 < len(jobs) <= self.width:
            raise ValueError("invalid bucket occupancy")
        addresses = {(s,d,p) for s,d,p,_ in jobs}
        if len(addresses)!=len(jobs) or any(not (0<=s<self.bank.slots and 0<=d<self.bank.depth
                                            and 0<=p<self.bank.capacities[s]) for s,d,p in addresses):
            raise ValueError("invalid live KV address")
        filled = [*jobs, *([jobs[0]]*(self.width-len(jobs)))]
        lengths = [p+1 for _,_,p,_ in filled]
        layout = self.attention_layout if attention_layout is None else attention_layout
        if layout in ("shared_gather","causal_block","width_groups","separate_groups"):
            groups = history_groups(jobs,self.width)
        elif layout in ("native","batched"):
            groups = tuple((i,) for i in range(self.width))
        else:
            raise ValueError("unknown attention layout")
        if layout == "batched":
            self.ends.copy_(torch.tensor([n-1 for n in lengths],device=self.hidden.device))
        torch.cat([x for _,_,_,x in filled],out=self.hidden)
        self.route.copy_(torch.tensor([s*self.bank.depth+d for s,d,_,_ in filled],device=self.hidden.device))
        for j, (first,second) in enumerate(zip(self.first,self.second)):
            first.replay()
            self.layer_offset.copy_(self.offsets[j:j+1])
            if j == 0:
                graph = self.attention(lengths,len(jobs),layout,groups)
            graph.replay()
            second.replay()
        self.tail.replay()
        return list(self.hidden[:len(jobs)].clone().split(1))
