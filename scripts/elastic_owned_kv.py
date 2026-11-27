"""Execute real Ouro CDB visits against each request's head-major KV allocation."""

from collections import OrderedDict
from time import perf_counter

import torch

from elastic_native_graph import row_linear


class OwnedStore:
    def __init__(self,model,capacities,depth):
        self.capacities = tuple(capacities)
        self.slots, self.depth = len(capacities), depth
        self.layers = len(model.model.layers)
        h, d = model.config.num_key_value_heads, model.config.head_dim
        w = model.model.embed_tokens.weight
        self.keys = [w.new_empty((depth,self.layers,h,n,d)) for n in capacities]
        self.values = [torch.empty_like(k) for k in self.keys]

    def seed(self,slot,cache,length):
        if len(cache.layers)!=self.depth*self.layers:
            raise ValueError("missing native visit")
        for i,layer in enumerate(cache.layers):
            visit,physical = divmod(i,self.layers)
            for buf,x in ((self.keys[slot],layer.keys),(self.values[slot],layer.values)):
                buf[visit,physical,:,:length].copy_(x[0,:,:length])

    def position(self,slot,position):
        kv = [x[slot][:,:,:,position] for x in (self.keys,self.values)]
        return torch.stack(kv,dim=2).flatten(0,2)

    def clear(self,slot,length):
        for buf in (self.keys[slot],self.values[slot]):
            buf[:,:,:,length:].fill_(float("nan"))


class OwnedBucket:
    use_graph = True
    copy_history = False

    def __init__(self, model, source, bank, width, max_attention_graphs=32, attention_layout="causal_block"):
        if attention_layout!="causal_block" or model.config._attn_implementation!="eager":
            raise ValueError("unexpected attention configuration")
        self.model, self.source, self.bank, self.width = model,source,bank,width
        self.limit = max_attention_graphs*bank.depth
        self.entries = OrderedDict()
        self.pools = torch.musa.graph_pool_handle() if self.use_graph else None
        self.hidden = model.model.embed_tokens.weight.new_empty((width,1,model.config.hidden_size))
        self.result = torch.empty_like(self.hidden)
        self.cold_ms = 0.0
        self.attention_captures = self.evictions = 0

    def operation(self, addresses):
        core = self.model.model
        n = self.model.config.head_dim
        ropes = []
        masks = []
        for _,_,position in addresses:
            pos = torch.tensor([[position]],device=self.hidden.device)
            ropes.append(core.rotary_emb(self.hidden[:1],pos))
            masks.append(self.hidden.new_zeros(1,1,1,position+1))
        def visit():
            h = self.hidden
            for li,layer in enumerate(core.layers):
                norm = layer.input_layernorm(h)
                attn = layer.self_attn
                q,k,v = (row_linear(proj,norm).view(self.width,1,-1,n).transpose(1,2)
                         for proj in (attn.q_proj,attn.k_proj,attn.v_proj))
                contexts = []
                for i,(slot,depth,pos) in enumerate(addresses):
                    qi,ki = self.source.apply_rotary_pos_emb(q[i:i+1],k[i:i+1],*ropes[i])
                    key = self.bank.keys[slot][depth,li,:,:pos+1][None]
                    value = self.bank.values[slot][depth,li,:,:pos+1][None]
                    key[:,:,-1:].copy_(ki)
                    value[:,:,-1:].copy_(v[i:i+1])
                    if self.copy_history:
                        key,value = key.contiguous(),value.contiguous()
                    y,_ = self.source.eager_attention_forward(attn,qi,key,value,masks[i],
                                                              scaling=attn.scaling,dropout=0.0)
                    contexts.append(y.reshape(1,1,-1))
                projected = row_linear(attn.o_proj,torch.cat(contexts))
                residual = h + layer.input_layernorm_2(projected)
                norm = layer.post_attention_layernorm(residual)
                mlp = layer.mlp
                x = mlp.act_fn(row_linear(mlp.gate_proj,norm)) * row_linear(mlp.up_proj,norm)
                h = residual + layer.post_attention_layernorm_2(row_linear(mlp.down_proj,x))
            h = core.norm(h)
            row_linear(core.early_exit_gate,h)
            self.result.copy_(h)
        return visit

    def run(self,jobs):
        addresses = tuple((s,d,p) for s,d,p,_ in jobs)
        if (len(jobs)!=self.width or len({s for s,_,_ in addresses})!=len(jobs)
                or any(not (0<=s<self.bank.slots and 0<=d<self.bank.depth and 0<=p<self.bank.capacities[s])
                       for s,d,p in addresses)):
            raise ValueError("row-owned CDB needs unique active requests with valid KV positions")
        torch.cat([x for _,_,_,x in jobs],out=self.hidden)
        if addresses not in self.entries:
            begin = perf_counter()
            visit = self.operation(addresses)
            graph = None
            if self.use_graph:
                graph = torch.musa.MUSAGraph()
                torch.musa.synchronize()
                # The only state shared between programs lives outside the pool.
                with torch.musa.graph(graph,pool=self.pools):
                    visit()
                torch.musa.synchronize()
                self.attention_captures += 1
            self.entries[addresses] = (graph,visit)
            if len(self.entries)>self.limit:
                self.entries.popitem(last=False)
                self.evictions += 1
            self.cold_ms += (perf_counter()-begin)*1000
        self.entries.move_to_end(addresses)
        graph,visit = self.entries[addresses]
        if graph is None:
            visit()
        else:
            graph.replay()
        return list(self.result.clone().split(1))


class EagerOwnedBucket(OwnedBucket):
    use_graph = False


class ContiguousOwnedBucket(OwnedBucket):
    copy_history = True
