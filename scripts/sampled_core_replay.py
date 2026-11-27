"""Run the anchored sampled Core with fresh compact causal attention in every late loop."""

from importlib import import_module

import torch
from torch.nn import functional as F

from residual_transport import fingerprint
from sampled_core import Branch, HEADS, WIDTH, column_map, decode, dual, encode, indices, modules, packed_input_rows


class Site:
    def __init__(self,i,bank,inp,out):
        self.ids = bank["index"].to("musa")
        self.idx = indices(i,self.ids,"musa")
        self.rows = packed_input_rows(i,self.idx,out.in_features)
        self.full_rows = inp.weight.index_select(0,self.rows).contiguous()
        u = bank["u"].to("musa")
        self.original_basis = u
        self.v = bank["v"].to("musa")
        self.u_analysis = dual(u).bfloat16()
        self.v_analysis = dual(self.v)
        self.input_map = encode(self.full_rows.float(),u.float()).bfloat16().contiguous()
        self.native_map = column_map(out.weight,self.idx,self.v_analysis).bfloat16()
        fitted = bank["fit"].to("musa")
        self.maps = {s:(self.native_map.float()+s*(fitted.float()-self.native_map.float())).bfloat16()
                     for s in (0.,.5,1.)}

    def anchor(self,full):
        return Branch(full.x,full.pre.index_select(-1,self.rows),full.response.index_select(-1,self.idx),full.write)

    def preactivation(self,x,anchor,exact_rows):
        if exact_rows:
            return F.linear(x,self.full_rows)
        dx = (x.float()-anchor.x.float()).bfloat16()
        z = encode(dx,self.u_analysis)
        return (anchor.pre.float()+F.linear(z,self.input_map).float()).bfloat16()

    def complete(self,response,anchor,gain):
        change = (response.float()-anchor.response.float()).bfloat16()
        z = F.linear(change,self.maps[gain])
        return (anchor.write.float()+decode(z,self.v).float()).bfloat16()

    def project(self,true,anchor):
        change = true.write.float()-anchor.write.float()
        z = encode(change,self.v_analysis)
        return (anchor.write.float()+decode(z,self.v.float())).bfloat16()


class SampledCore:
    def __init__(self,model,calibration):
        self.model = model
        self.rotate = import_module(type(model).__module__).apply_rotary_emb_complex_like
        self.sites = [Site(i,b,inp,out) for i,(b,(inp,out)) in enumerate(zip(calibration,modules(model),strict=True))]
        self.bias = []
        for i,block in enumerate(model.transformer.core_block):
            a = block.attn
            self.bias.append(a.qk_bias.index_select(2,self.sites[2*i].ids) if a.config.qk_bias else None)

    def hashes(self):
        return [dict(rows=fingerprint(s.full_rows),input=fingerprint(s.input_map),analysis=fingerprint(s.u_analysis),
                     synthesis=fingerprint(s.v),native=fingerprint(s.native_map),fitted=fingerprint(s.maps[1.])) for s in self.sites]

    def anchors(self,full):
        return [site.anchor(b) for site,b in zip(self.sites,full,strict=True)]

    def attend(self,pre,layer,freq,index,cache):
        q,k,v = [w.unflatten(-1,(HEADS,WIDTH)) for w in pre.chunk(3,dim=-1)]
        if self.bias[layer] is not None:
            bq,bk = self.bias[layer].split(1,dim=0)
            q,k = (q+bq).to(q.dtype),(k+bk).to(k.dtype)
        q,k = self.rotate(q,k,freq)
        q,k,v = [w.transpose(1,2) for w in (q,k,v)]
        if cache is not None:
            k,v = cache.update(k,v,index)
        if q.size(2)!=k.size(2) and q.size(2)!=1:
            raise ValueError("This audit accepts whole prefixes or single incremental queries")
        y = F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=q.size(2)==k.size(2))
        return y.transpose(1,2).contiguous().flatten(2)

    def run(self,h,e,freq,anchors,gain,mode,truth=None,cache=None):
        states = {}
        for t in (6,7,8):
            h = self.model.transformer.adapter(torch.cat((h,e),dim=-1))
            for layer,block in enumerate(self.model.transformer.core_block):
                for parity in (0,1):
                    i = 2*layer+parity
                    site,anchor = self.sites[i],anchors[i]
                    if mode=="true_writes":
                        w = truth[t][i].write
                    elif mode=="true_projected":
                        w = site.project(truth[t][i],anchor)
                    elif mode=="true_samples":
                        w = site.complete(truth[t][i].response.index_select(-1,site.idx),anchor,gain)
                    elif (parity==1 and mode=="attention") or (parity==0 and mode=="ffn"):
                        w = anchor.write
                    else:
                        x = block.norm_3(h) if parity else block.norm_1(h)
                        pre = site.preactivation(x,anchor,mode=="rows")
                        if parity:
                            gate,value = pre.chunk(2,dim=-1)
                            response = block.mlp.nonlin(gate)*value
                        else:
                            response = self.attend(pre,layer,freq,2+(t-1)*4+layer,cache)
                        w = site.complete(response,anchor,0. if mode=="columns" else gain)
                    h = block.norm_4(h+w) if parity else block.norm_2(h+w)
            states[t] = h
        return states

    def quality_at_true_inputs(self,anchors,truth,gain):
        out = []
        for site,a,b in zip(self.sites,anchors,truth,strict=True):
            pre = site.preactivation(b.x,a,False)
            y = b.pre.index_select(-1,site.rows).float()
            response = b.response.index_select(-1,site.idx)
            true = b.write.float()
            def energy(x):
                return float(x.float().square().sum())
            out.append(dict(pre_error=energy(pre.float()-y),pre_motion=energy(y-a.pre.float()),
                            write_motion=energy(true-a.write.float()),
                            basis_error=energy(site.project(b,a).float()-true),
                            fitted_error=energy(site.complete(response,a,gain).float()-true),
                            column_error=energy(site.complete(response,a,0.).float()-true)))
        return out
