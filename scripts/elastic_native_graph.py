"""Ouro native singleton projections with batched elementwise work and optional MUSA child graphs."""

import ctypes as ct
from time import perf_counter

import torch

from elastic_ouro_bucket import OuroBucket, history_groups


def row_linear(projection, x):
    return torch.cat([projection(row) for row in x.split(1)])


class BulkBucket(OuroBucket):
    def project(self, layer):
        norm = layer.input_layernorm(self.hidden)
        attention = layer.self_attn
        for projection, dest in ((attention.q_proj,self.query), (attention.k_proj,self.key),
                                 (attention.v_proj,self.value)):
            torch.cat([projection(x) for x in norm.split(1)], out=dest)

    def finish_layer(self, layer):
        projected = row_linear(layer.self_attn.o_proj, self.context)
        residual = self.hidden + layer.input_layernorm_2(projected)
        norm = layer.post_attention_layernorm(residual)
        mlp = layer.mlp
        gates = mlp.act_fn(row_linear(mlp.gate_proj, norm))
        hidden = gates * row_linear(mlp.up_proj, norm)
        update = layer.post_attention_layernorm_2(row_linear(mlp.down_proj, hidden))
        self.hidden.copy_(residual + update)

    def finish_pass(self):
        h = self.model.model.norm(self.hidden)
        row_linear(self.model.model.early_exit_gate, h)
        self.hidden.copy_(h)


class ChildGraph:
    def __init__(self, first, attention, second, tail):
        lib = ct.CDLL("libmusart.so")
        ptr = ct.c_void_p
        out = ct.POINTER(ptr)
        for name, signature in (
            ("musaGraphCreate",[out,ct.c_uint]),
            ("musaGraphAddChildGraphNode",[out,ptr,out,ct.c_size_t,ptr]),
            ("musaGraphInstantiate",[out,ptr,ct.c_ulonglong]),
            ("musaGraphLaunch",[ptr,ptr]),
            ("musaGraphExecDestroy",[ptr]),
            ("musaGraphDestroy",[ptr]),
        ):
            getattr(lib,name).argtypes = signature
            getattr(lib,name).restype = ct.c_int
        lib.musaGetErrorString.argtypes = [ct.c_int]
        lib.musaGetErrorString.restype = ct.c_char_p
        self.lib = lib
        self.update_api = "musaGraphExecChildGraphNodeSetParams"
        self.update_fn = getattr(lib,self.update_api,None)
        if self.update_fn is None:
            # MUSART 5.2 omits the wrapper. Both SDK headers declare the
            # same MUgraphExec_st, MUgraphNode_st and MUgraph_st handles.
            self.driver = ct.CDLL("libmusa.so.1")
            self.update_api = "muGraphExecChildGraphNodeSetParams"
            self.update_fn = getattr(self.driver,self.update_api,None)
        if self.update_fn is not None:
            self.update_fn.argtypes = [ptr,ptr,ptr]
            self.update_fn.restype = ct.c_int
        self.graph, self.program = ptr(), ptr()
        self.attention_nodes = []
        try:
            self.checked("musaGraphCreate",ct.byref(self.graph),0)
            previous = None
            def append(template):
                nonlocal previous
                node = ptr()
                self.checked("musaGraphAddChildGraphNode",ct.byref(node),self.graph,
                             ct.byref(previous) if previous is not None else None,
                             int(previous is not None),template.raw_musa_graph())
                previous = node
                return node
            for before, after in zip(first, second, strict=True):
                append(before)
                self.attention_nodes.append(append(attention))
                append(after)
            append(tail)
            self.checked("musaGraphInstantiate",ct.byref(self.program),self.graph,0)
        except BaseException:
            self.close()
            raise

    def checked(self,name,*args):
        code = getattr(self.lib,name)(*args)
        if code:
            error = self.lib.musaGetErrorString(code)
            raise RuntimeError(f"{name} status {code}: {error!r}")

    def update(self,attention):
        if self.update_fn is None:
            raise RuntimeError("child graph update entry unavailable")
        for node in self.attention_nodes:
            code = self.update_fn(self.program,node,attention.raw_musa_graph())
            if code:
                raise RuntimeError(f"{self.update_api} status {code}")

    def replay(self):
        self.checked("musaGraphLaunch",self.program,torch.musa.current_stream().musa_stream)

    def close(self):
        if self.program:
            self.checked("musaGraphExecDestroy",self.program)
            self.program = None
        if self.graph:
            self.checked("musaGraphDestroy",self.graph)
            self.graph = None


class CompositeBucket(BulkBucket):
    def __init__(self,*args,**kwargs):
        self.parent = self.active_attention = None
        self.builds = self.updates = self.rebuilds = 0
        self.update_error = None
        self.update_api = None
        self.parent_ms = 0.0
        super().__init__(*args,**kwargs)

    def record(self, fn):
        begin = perf_counter()
        graph = torch.musa.MUSAGraph(keep_graph=True)
        torch.musa.synchronize()
        with torch.musa.graph(graph):
            fn()
        torch.musa.synchronize()
        self.cold_ms += (perf_counter()-begin)*1000
        return graph

    def project(self,layer):
        super().project(layer)
        index = layer.self_attn.layer_idx
        self.layer_offset.copy_(self.offsets[index:index+1])

    def run(self,jobs,*,attention_layout=None):
        if len(jobs)!=self.width or self.attention_layout!="causal_block" or attention_layout is not None:
            raise ValueError("composite service expects its natural width and registered layout")
        addresses = {(s,d,p) for s,d,p,_ in jobs}
        if len(addresses)!=len(jobs) or any(not (0<=s<self.bank.slots and 0<=d<self.bank.depth
                                                and 0<=p<self.bank.capacities[s]) for s,d,p in addresses):
            raise ValueError("invalid live KV addresses")
        lengths = [p+1 for _,_,p,_ in jobs]
        attn = self.attention(lengths,len(jobs),self.attention_layout,history_groups(jobs,self.width))
        torch.cat([x for _,_,_,x in jobs],out=self.hidden)
        self.route.copy_(torch.tensor([s*self.bank.depth+d for s,d,_,_ in jobs],device=self.hidden.device))
        if attn is not self.active_attention:
            begin = perf_counter()
            torch.musa.synchronize()
            if self.parent is not None:
                try:
                    self.parent.update(attn)
                    self.updates += 1
                except RuntimeError as error:
                    self.update_error = str(error)
                    self.parent.close()
                    self.parent = None
                    self.rebuilds += 1
            if self.parent is None:
                self.parent = ChildGraph(self.first,attn,self.second,self.tail)
                self.update_api = self.parent.update_api
                self.builds += 1
            self.active_attention = attn
            elapsed = (perf_counter()-begin)*1000
            self.parent_ms += elapsed
            self.cold_ms += elapsed
        self.parent.replay()
        return list(self.hidden.clone().split(1))

    def close(self):
        if self.parent is not None:
            torch.musa.synchronize()
            self.parent.close()
            self.parent = None
