"""Test whether earlier recurrent queries can summarize the same physical history for a later read."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from current_blocks import BlockMeans
from history_rows import install
from layer_history import REV,digest
from ouro_frontier import load_ouro
from packed_decisions import PackedRead,packed,questions
from paired_retrieval import CAPACITY,PREFIX
from prefill_dependencies import source_ids
from prompt_kv import last_prompt
from real_row_refresh import native_build


def reduce_values(p,v):
    # A 32K-wide FP32 reduction can lose small terms when evaluated in one
    # long dot product. Reduce contiguous 128-key blocks, then add the blocks.
    heads,queries,length=p.shape
    cut=length//128*128
    if not cut:
        return p@v
    weights=p[:,:,:cut].reshape(heads,queries,-1,128).transpose(1,2)
    values=v[:,:cut].reshape(heads,-1,128,v.shape[-1])
    output=(weights@values).sum(1)
    if cut<length:
        output=output+p[:,:,cut:]@v[:,cut:]
    return output


def conditional(logits,allowed,v):
    s=logits.masked_fill(~allowed,-torch.inf)
    z=s.logsumexp(-1,keepdim=True)
    return z,reduce_values((s-z).exp(),v)


def packet(logits,selected,v):
    z=logits.masked_fill(~selected,-torch.inf).logsumexp(-1,keepdim=True)
    c,content=conditional(logits,~selected,v)
    return c-z,content


def restore(kept,zselected,stats):
    z,base=kept
    odds,remote=stats
    p=(zselected+odds-z).sigmoid()
    return base+p*(remote-base)


def directions(q1,q2,q3,q4):
    d=q3-q2
    delta=q4-q3
    alpha=(delta*d).sum(-1,keepdim=True)/d.square().sum(-1,keepdim=True).clamp_min(1e-12)
    unit=F.normalize(d,dim=-1,eps=1e-8)
    previous=q2-q1
    other=F.normalize(previous-(previous*unit).sum(-1,keepdim=True)*unit,dim=-1,eps=1e-8)
    projection=q3+(delta*unit).sum(-1,keepdim=True)*unit+(delta*other).sum(-1,keepdim=True)*other
    return alpha.clamp(-1,1),projection


def interpolate(alpha,left,center,right):
    return tuple(c+alpha.abs()*(torch.where(alpha<0,l,r)-c)
                 for l,c,r in zip(left,center,right,strict=True))


def check():
    gen=torch.Generator().manual_seed(91001)
    q,k,v=[torch.randn(3,l,8,generator=gen,dtype=torch.float64) for l in (4,22,22)]
    selected=(torch.arange(17)%3==0)[None,None,:].expand(3,4,-1)
    visible=(torch.arange(22)<=torch.arange(18,22)[:,None]).expand(3,-1,-1)
    logits=q@k.transpose(-1,-2)/8**.5
    truth=conditional(logits,visible,v)[1]
    keep=visible.clone()
    keep[:,:,:17]=selected
    zsel=logits[:,:,:17].masked_fill(~selected,-torch.inf).logsumexp(-1,keepdim=True)
    stats=packet(logits[:,:,:17],selected,v[:,:17])
    err=float((restore(conditional(logits,keep,v),zsel,stats)-truth).abs().max())
    if reduce_values is not torch.matmul:
        scores=torch.randn(3,4,513,generator=gen,dtype=q.dtype)
        value=torch.randn(3,513,8,generator=gen,dtype=q.dtype)
        mask=torch.rand(3,4,513,generator=gen)>.12
        err=max(err,float((conditional(scores,mask,value)[1]-scores.masked_fill(~mask,-torch.inf).softmax(-1)@value).abs().max()))
    d=torch.randn(q.shape,dtype=q.dtype,generator=gen)
    other=torch.randn(q.shape,dtype=q.dtype,generator=gen)
    alpha,proj=directions(q-other,q,q+d,q+2*d+.35*other)
    err=max(err,float((proj-q-2*d-.35*other).abs().max()))
    for a in (-1.,0.,1.):
        side=tuple(x+1 for x in stats)
        got=interpolate(alpha.new_full(alpha.shape,a),side,stats,side)
        target=stats if a==0 else side
        err=max(err,*(float((x-y).abs().max()) for x,y in zip(got,target,strict=True)))
    if err>1e-9:
        raise ValueError("query projection or probability packet identity failed")
    return err


class ResponseRead(PackedRead):
    def __init__(self,layout,probe,policy):
        super().__init__(layout,None,"eager")
        self.probe=probe
        self.rows=torch.tensor(probe.indices,device=layout.pos.device)
        self.saved={}

    def __call__(self,module,q,k,v,mask,scaling,**kwargs):
        depth,layer=divmod(self.count,24)
        if depth==0:
            nc=self.layout.prefix//8
            scores=((q@self.probe.means.buffers[layer][0][:,:,:nc].transpose(-2,-1))*scaling)[0]
            small=self.layout.mask(scores,"wide",128)[:,:,:self.layout.prefix-1]
            wide=self.layout.mask(scores,"wide",512)[:,:,:self.layout.prefix-1]
            self.saved[layer]=dict(small=small.index_select(1,self.rows),wide=wide.index_select(1,self.rows),
                                   union=float(small.any(1).float().mean()),single=float(small.float().mean()),q=[])
        rec=self.saved[layer]
        sample=q[0].index_select(1,self.rows).float()
        if depth<3:
            rec["q"].append(sample)
        else:
            self.measure(layer,module,k,v,scaling,rec,sample)
            del self.saved[layer]
        return super().__call__(module,q,k,v,mask,scaling,**kwargs)

    def measure(self,layer,module,k,v,scale,rec,q4):
        cut=self.layout.prefix-1
        end=self.layout.causal.shape[1]
        keys=k[0,:,:end].float().transpose(1,2)
        values=v[0,:,:end].float()
        logits=(q4@keys)*scale
        visible=self.layout.causal.index_select(0,self.rows).expand(len(values),-1,-1)
        _,truth=conditional(logits,visible,values)
        retain=visible.clone()
        retain[:,:,:cut]=rec["small"]
        kept=conditional(logits,retain,values)
        zsel=logits[:,:,:cut].masked_fill(~rec["small"],-torch.inf).logsumexp(-1,keepdim=True)
        outs={"small":kept[1]}
        retain[:,:,:cut]=rec["wide"]
        outs["wide"]=conditional(logits,retain,values)[1]
        q1,q2,q3=rec["q"]
        alpha,plane=directions(q1,q2,q3,q4)
        def summarize(x):
            return packet((x@keys[:,:,:cut])*scale,rec["small"],values[:,:cut])
        left,center,right=[summarize(x) for x in (q2,q3,2*q3-q2)]
        for mode,stats in (("hold",center),("forecast",right),("interpolated",interpolate(alpha,left,center,right)),
                           ("plane",summarize(plane)),("identity",packet(logits[:,:,:cut],rec["small"],values[:,:cut]))):
            outs[mode]=restore(kept,zsel,stats)
        o=module.o_proj.weight.float()
        def project(x):
            return F.linear(x.transpose(0,1).reshape(x.shape[1],-1),o)
        target=project(truth)
        errors={mode:float(project(x-truth).square().sum()) for mode,x in outs.items()}
        energy=float(target.square().sum())
        if errors["identity"]>max(1e-12,energy*1e-9):
            raise ValueError(f"exact held-out packet differs at layer {layer}: {errors['identity']/energy:.6g}")
        self.probe.records.append(dict(layer=layer,energy=energy,errors=errors,union=rec["union"],single=rec["single"],
                                       q_total=float((q4-q3).square().sum()),q_remaining=float((q4-plane).square().sum()),
                                       mean_abs_alpha=float(alpha.abs().mean()),clipped=float((alpha.abs()==1).float().mean())))


@torch.inference_mode()
def main(args):
    clock=perf_counter()
    torch.set_num_threads(8)
    numerical=check()
    if args.check:
        print("CPU maximum identity error",numerical)
        return
    tok=AutoTokenizer.from_pretrained(args.ouro,local_files_only=True)
    spec,_=questions(args,tok)
    if not args.output or json.loads(args.questions.read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("different materials or questions")
    model,_,source=load_ouro(args.ouro,args.device)
    resumed=[]
    if args.recover:
        previous=[json.loads(line) for line in args.recover.read_text().splitlines()]
        resumed=[r for r in previous if r["kind"]=="probe"]
        if ([r["kind"] for r in previous]!=["setup","document","probe","probe"] or
                previous[0]["revision"]!=REV or previous[1]["token_sha256"]!=spec["books"][0]["token_sha256"] or
                [r["label"] for r in resumed]!=["natural",spec["books"][0]["questions"][0]["id"]] or
                any(len(r["layers"])!=24 or r["i"]!=0 for r in resumed)):
            raise ValueError("unexpected or incomplete recovery inputs")
    with args.output.open("x",buffering=1) as file:
        def emit(**r):
            file.write(json.dumps(r,allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,torch=str(torch.__version__),device=torch.musa.get_device_name(),cpu_error=numerical,
             prefix=PREFIX,keep=1024,wide=4096,queries=[0,2,4,6])
        if resumed:
            emit(kind="recovery",charged_book_seconds=43,charged_total_seconds=50,changed="blocked FP32 value reduction")
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            start=perf_counter()
            book=spec["books"][i]
            if name!=book["name"] or offset!=book["char_offset"] or digest(cpu)!=book["token_sha256"]:
                raise ValueError("incorrect long prompt")
            ids=cpu.to(args.device)
            bank,_=native_build(model,source,ids[:PREFIX],CAPACITY,"native")
            # Keep physically separate tails for the ordinary chunk API. Only the
            # immutable prefix of the fourth logical plane is overwritten.
            install(bank,None,"three",None,args.device)
            last_prompt(model,source,bank,ids)
            means=BlockMeans(SimpleNamespace(prefix=bank.prefix,buffers=bank.buffers[:24]),keys_only=True)
            emit(kind="document",i=i,name=name,token_sha256=digest(cpu))
            chunks=[("natural",cpu[PREFIX:PREFIX+29].tolist(),list(range(29)))]
            chunks.extend((book["questions"][j]["id"],book["questions"][j]["tail_ids"],[28]) for j in (0,2,4,6))
            for label,tokens,ix in chunks:
                if not i and label in {r["label"] for r in resumed}:
                    emit(**next(r for r in resumed if r["label"]==label))
                    continue
                probe=SimpleNamespace(means=means,indices=ix,records=[])
                out,_=packed(model,source,bank,probe,tokens,"diagnose",args.device,ResponseRead)
                if len(probe.records)!=24:
                    raise ValueError("incomplete shared-history reads")
                emit(kind="probe",i=i,label=label,positions=ix,top=int(out.argmax()),layers=probe.records)
                print(name,label,flush=True)
            del probe,bank,means
            torch.musa.empty_cache()
            elapsed=perf_counter()-start+(43 if resumed and not i else 0)
            emit(kind="document_complete",i=i,seconds=elapsed)
            if not i and elapsed>62:
                break
        emit(kind="complete",seconds=perf_counter()-clock+(50 if resumed else 0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("ouro","texts","panel","questions"):
        p.add_argument(key,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--check",action="store_true")
    p.add_argument("--recover",type=Path)
    p.add_argument("--single-reduction",action="store_true",help="reproduce the long FP32 dot product of the first run")
    args=p.parse_args()
    if args.single_reduction:
        reduce_values=torch.matmul
    main(args)
