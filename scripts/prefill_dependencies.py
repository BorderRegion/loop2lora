"""Bound how much exact token-row pruning can save once recurrent attention supports are known."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import zlib

import numpy as np
import torch

from layer_history import REV,digest
from ouro_frontier import load_ouro


LAYERS = tuple(range(18,24))
WIDTH = 64
EMPTY = np.iinfo(np.uint16).max


class FirstLoop:
    def __init__(self,length,progress=False,selected_layers=LAYERS):
        self.length,self.progress = length,progress
        self.selected_layers = selected_layers
        self.tables = {}
        self.visits = []

    def __call__(self,module,q,k,v,mask,scaling,dropout=0.,**kwargs):
        layer = module.layer_idx
        self.visits.append(layer)
        n,h,d = self.length,q.shape[1],q.shape[-1]
        if mask is not None or n!=q.shape[2] or dropout or n%8:
            raise ValueError("unexpected causal capture geometry")
        out = torch.empty((1,h,n,d),device=q.device,dtype=q.dtype)
        positions = torch.arange(n,device=q.device)
        if layer in self.selected_layers:
            self.tables[layer]=np.full((n,h,WIDTH),EMPTY,dtype=np.uint16)
        for lo in range(0,n,256):
            hi = min(n,lo+256)
            rows = positions[lo:hi,None]
            scores = (q[:,:,lo:hi]@k[:,:,:hi].transpose(-1,-2))*scaling
            scores.masked_fill_(positions[None,:hi]>rows,-torch.inf)
            prob = scores.float().softmax(-1)
            out[:,:,lo:hi] = prob.to(v.dtype)@v[:,:,:hi]
            if layer in self.selected_layers:
                mass = prob.reshape(h,hi-lo,hi//8,8).sum(-1)
                cell = torch.arange(hi//8,device=q.device)//2
                far = (cell>0)&(cell<rows//16-1)
                peaks = mass.masked_fill(~far,-1).topk(min(WIDTH,hi//8),dim=-1).indices
                valid = far.expand(h,-1,-1).gather(-1,peaks)
                peaks = peaks.masked_fill(~valid,int(EMPTY)).transpose(0,1)
                self.tables[layer][lo:hi,:,:peaks.shape[-1]]=peaks.int().cpu().numpy().astype(np.uint16)
            del scores,prob
        if self.progress and layer in (5,11,17,23):
            print("finished anchor layer",layer,flush=True)
        return out.transpose(1,2).contiguous(),None


def previous(table,required,blocks):
    n=len(required)
    rows=np.flatnonzero(required)
    h=table.shape[1]
    starts=np.maximum(0,(rows//16-1)*16)
    diff=np.zeros(n+1,dtype=np.int32)
    np.add.at(diff,starts,1)
    np.add.at(diff,rows+1,-1)
    local=np.cumsum(diff[:-1])>0
    local[:min(16,rows[-1]+1)]=True
    per_head=np.broadcast_to(local,(h,n)).copy()
    for head in range(h):
        seen=np.zeros(n//8,dtype=bool)
        for lo in range(0,len(rows),512):
            ids=table[rows[lo:lo+512],head,:blocks]
            seen[ids[ids<n//8]]=True
        per_head[head]|=np.repeat(seen,8)
    if not per_head[:,required].all():
        raise ValueError("missing causal self-dependence")
    return per_head.any(0),per_head.sum(1)


def direct_check(table):
    n,h=table.shape[:2]
    wanted=np.zeros(n,dtype=bool)
    wanted[[0,16,73,n-3]]=True
    for blocks in (2,64):
        truth=np.zeros((h,n),dtype=bool)
        for row in np.flatnonzero(wanted):
            truth[:,:min(16,row+1)]=True
            truth[:,max(0,(row//16-1)*16):row+1]=True
            for head in range(h):
                for id_ in table[row,head,:blocks]:
                    if id_!=EMPTY:
                        start=int(id_)*8
                        if start//16==0 or start//16>=row//16-1:
                            raise ValueError("invalid remote edge")
                        truth[head,start:start+8]=True
        union,counts=previous(table,wanted,blocks)
        if not np.array_equal(union,truth.any(0)) or not np.array_equal(counts,truth.sum(1)):
            raise ValueError("vectorized dependency walk disagrees with enumeration")


def bitmap(mask):
    packed=np.packbits(mask,bitorder="little").tobytes()
    return base64.b64encode(zlib.compress(packed)).decode()


def trace(tables,n,blocks,suffix,config):
    d,h,f=config.hidden_size,config.num_attention_heads,config.intermediate_size
    kv_per_head=4*d*(d//h)
    query_and_ffn=2*(2*d*d+3*d*f)
    linear=query_and_ffn+h*kv_per_head
    pos=np.arange(n)
    remote=np.maximum(0,(pos//16-2)*16)
    pairs=pos+1-remote+np.minimum(remote,8*blocks)
    dense=24*(n*linear+4*d*n*(n+1)//2)
    one_late=n*linear+4*d*int(pairs.sum())
    head=2*d*config.vocab_size*suffix
    baseline=dense+72*one_late+head
    required=np.zeros(n,dtype=bool)
    required[-suffix:]=True
    cost=0
    steps=[]
    for layer in reversed(LAYERS):
        preds,counts=previous(tables[layer],required,blocks)
        q_rows=int(required.sum())
        cost+=q_rows*query_and_ffn+int(counts.sum())*kv_per_head+4*d*int(pairs[required].sum())
        steps.append(dict(layer=layer,output_rows=q_rows,previous_rows=int(preds.sum()),
                          kv_rows_by_head=counts.tolist(),previous_bitmap=bitmap(preds)))
        required=preds
    remaining=72-len(steps)
    floor_layer=int(required.sum())*linear+4*d*int(pairs[required].sum())
    minimum=dense+head+cost+remaining*floor_layer
    maximum=dense+head+cost+remaining*one_late
    if not (minimum<=maximum<=baseline):
        raise ValueError("inconsistent operation bounds")
    return dict(length=n,remote_tokens=8*blocks,suffix=suffix,steps=steps,native_sparse_flops=baseline,
                mandatory_flops=minimum,full_earlier_flops=maximum,op_ratio_lower=baseline/maximum,
                op_ratio_upper=baseline/minimum)


def source_ids(args,tok,count=2):
    rows=json.loads(args.panel.read_text())["books"]
    for row in sorted(rows,key=lambda r:int(r["size"]),reverse=True)[:count]:
        data=(args.texts/Path(row["name"]).name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row["sha256"]:
            raise ValueError("book checksum mismatch")
        text=data.decode("utf-8")
        start=text.index(" ",len(text)//5)+1
        ids=tok.backend_tokenizer.encode(text[start:start+400000],add_special_tokens=False).ids[:32768]
        if len(ids)!=32768:
            raise ValueError("book too short")
        yield row["name"],start,torch.tensor(ids)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start=perf_counter()
    if json.loads(args.manifest.read_text())["revision"]!=REV:
        raise ValueError("unexpected Ouro model")
    model,tok,source=load_ouro(args.ouro,args.device)
    model.model.total_ut_steps=1
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,layers=LAYERS,anchor_loops=1,sparse_loops=3,torch=str(torch.__version__),
              d=model.config.hidden_size,ffn=model.config.intermediate_size,heads=model.config.num_attention_heads,
              bitmap_encoding="base64 zlib little-endian packbits")
        for i,(name,offset,ids) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            x=ids[None].to(args.device)
            if i==0:
                small=x[:,:384]
                ref=model(input_ids=small,use_cache=False,exit_at_step=0).logits.float().log_softmax(-1)
                check=FirstLoop(384)
                with patch.object(source,"eager_attention_forward",check):
                    lp=model(input_ids=small,attention_mask={"full_attention":None},use_cache=False,
                             exit_at_step=0).logits.float().log_softmax(-1)
                kl=(ref.exp()*(ref-lp)).sum(-1).max().item()
                direct_check(check.tables[23])
                write(kind="check",native_max_kl=kl,enumerated_union=True)
                if not 0<=max(kl,0.)<.005:
                    raise ValueError("native reference mismatch")
            capture=FirstLoop(len(ids),True)
            with patch.object(source,"eager_attention_forward",capture):
                _,state,_=model.model(input_ids=x,attention_mask={"full_attention":None},use_cache=False)
            if capture.visits!=list(range(24)) or not state[-1].isfinite().all():
                raise ValueError("incomplete native anchor")
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(ids),
                  tables_sha256={l:hashlib.sha256(t).hexdigest() for l,t in capture.tables.items()})
            for length in (4096,8192,32768):
                for blocks in (2,64):
                    for suffix in (1,16):
                        write(kind="trace",i=i,**trace(capture.tables,length,blocks,suffix,model.config))
            seconds=perf_counter()-tick
            write(kind="document_complete",i=i,seconds=seconds)
            del state,capture
            if i==0 and seconds>160:
                write(kind="resource_gate",second_document=False)
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","manifest","texts","panel","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
