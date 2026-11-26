"""Evaluate a prompt-fitted boundary inside the final recurrent pass on real cached text."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean,median
from time import perf_counter
from unittest.mock import patch

import torch

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import match,pass_once,score
from huginn_runtime import sync
from layer_history import REV,digest
from natural_decode import prefill,run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prefix_transport import Boundary,PHASES,features,norm_boundary,partition,rows


class Bridge:
    def __init__(self,bundle,arm,device):
        self.arm=arm
        self.data={k:v.to(device) for k,v in bundle.items() if k!="models"}
        self.map={k:(v.bfloat16() if k=="weight" else v).to(device) for k,v in bundle["models"][arm].items()}

    def __call__(self,h,bank,cols,final):
        b,m=self.data,self.map
        x=h[0,0].float()
        design=(x-b["xmean"])/b["xscale"]
        if self.arm=="phase":
            v=torch.cat([bank.buffers[l][1][0,:,bank.pos].reshape(-1)[ix] for l,ix in zip(PHASES,cols)]).float()
            add=((v-b["vmean"])/b["vscale"]-m["extra_mean"])/m["extra_scale"]
            design=torch.cat((design,add))
        predicted=x+b["bias"]+(design.bfloat16()@m["weight"]).float()
        return norm_boundary(predicted,final).to(h.dtype).view_as(h)


def teacher_path(model,source,bank,ids,prefix,device):
    seen=[]
    def remember(module,inputs,out):
        seen.append(out.detach().reshape(-1).cpu())
    handle=model.model.norm.register_forward_hook(remember)
    try:
        teacher,_=run_arm(model,source,bank,ids,prefix,"full4",device,PaddedFull())
    finally:
        handle.remove()
    if len(seen)!=4*len(teacher):
        raise ValueError("invalid native boundary count")
    return teacher,torch.stack(seen[::4]),torch.stack(seen[2::4])


def arm_path(model,source,bank,ids,prefix,reader,arm,bridge,cols,final,true_h3,device,middle_cut=None):
    schedule={"123":(0,1,2),"124":(0,1,3),"134":(0,2,3)}.get(arm,(0,3))
    if middle_cut is not None and (arm!="124" or middle_cut not in range(25)):
        raise ValueError("a middle cut requires the 124 schedule and a phase in 0..24")
    positions=torch.arange(len(ids),device=device)
    output,times=[],[]
    with patch.object(source,"eager_attention_forward",reader):
        for j,pos in enumerate(range(prefix,len(ids)-1)):
            bank.pos=pos
            at=positions[pos:pos+1]
            sync(device)
            tick=perf_counter()
            reader.begin(pos)
            h=model.model.embed_tokens(ids[pos:pos+1][None])
            rotary=model.model.rotary_emb(h,at[None])
            for idx,depth in enumerate(schedule):
                if idx==1 and bridge is not None:
                    h=bridge(h,bank,cols,final)
                if idx==1 and arm=="true_h3":
                    h=true_h3[j].view_as(h)
                h=pass_once(model,h,bank,at,rotary,depth,switch_at=middle_cut if idx==1 else None)
            logits=model.lm_head(h)[0,0]
            sync(device)
            times.append(1000*(perf_counter()-tick))
            if reader.count!=24*len(schedule):
                raise ValueError("missing core visits")
            output.append(logits.float().log_softmax(-1).cpu())
    return torch.stack(output),times


@torch.inference_mode()
def main(args):
    start=perf_counter()
    torch.set_num_threads(8)
    raw,old,trained=read(args.reference),read(args.probes),read(args.transport)
    if {r[0]["revision"] for r in (raw,old,trained)}!={REV}:
        raise ValueError("different model")
    if not trained[0].get("weighted_cache_inverse"):
        raise ValueError("precision-weighted prefix fit required")
    refs={(r["i"],r["j"],r["arm"]):r for r in raw if r["kind"]=="token"}
    docs={r["name"]:r for r in raw if r["kind"]=="document"}
    deep={(r["i"],r["j"]):r["arms"]["fourth_history"] for r in old if r["kind"]=="token"}
    cpu_fits={}
    for r in (r for r in trained if r["kind"]=="fit"):
        path=args.models/f"fit-{r['i']}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r["model_sha256"]:
            raise ValueError("changed fitted parameters")
        cpu_fits[r["i"]]=torch.load(path,weights_only=True,map_location="cpu")
    prefix=raw[0]["prefix"]
    boundary=Boundary(args.ouro)
    cols=features()[0].to(args.device)
    final=boundary.final.to(args.device)
    model,tok,source=load_ouro(args.ouro,args.device)
    fitted=["own_endpoint","own_phase","other_endpoint"]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,warmup=7,
              reference_hash=hashlib.sha256(args.transport.read_bytes()).hexdigest())
        if args.recovery:
            write(kind="recovery",previous_total_seconds=45,previous_first_book_seconds=40,
                  previous_real_relative_sse={"24":.007481141481548548,"72":.005371049977838993})
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            if digest(cpu)!=docs[name]["token_sha256"] or offset!=docs[name]["char_offset"]:
                raise ValueError("different document")
            if not (args.snapshots/f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
                raise FileNotFoundError("required paid prefix")
            ids=cpu.to(args.device)
            bank=prefill(model,source,ids[:prefix],len(ids),args.device,snapshot_dir=args.snapshots)
            bank.fixed_width=True
            teacher,h1,h3=teacher_path(model,source,bank,ids,prefix,args.device)
            pos=torch.arange(prefix,len(cpu)-1)
            errors={}
            for slot,target in ((24,h1),(72,h3)):
                cal=partition(i)[0][::16]
                observed=[rows(t,cal.to(args.device)).cpu() for t in bank.buffers[slot]]
                inverse=boundary.precision_inverse(*observed,cal)
                pair=[rows(t,pos.to(args.device)).cpu() for t in bank.buffers[slot]]
                actual=boundary.recover(*pair,pos,inverse)
                errors[str(slot)]=float((actual-target.float()).square().sum()/target.float().square().sum())
            if max(errors.values())>=.002:
                raise ValueError(f"real boundary recovery failed: {errors}")
            for j,t in enumerate(teacher):
                match(score(t,t,int(cpu[prefix+j+1])),refs[i,j,"full4"])
            true_h3=h3.to(args.device)
            means=BlockMeans(bank,keys_only=True)
            arms=["123","14",*fitted,"124","134","true_h3"]
            write(kind="document",i=i,name=name,token_sha256=digest(cpu),char_offset=offset,arms=arms,
                  recovered_relative_sse=errors,setup_seconds=perf_counter()-tick)
            values={}
            for arm in arms:
                bridge=None
                if arm in fitted:
                    where,style=arm.split("_")
                    bridge=Bridge(cpu_fits[i if where=="own" else 1-i],style,args.device)
                reader=SharedReader("shared4096",means,None,len(ids),model.config.num_attention_heads,args.device)
                lp,times=arm_path(model,source,bank,ids,prefix,reader,arm,bridge,cols,final,true_h3,args.device)
                stats=[]
                for j,v in enumerate(lp):
                    label=int(cpu[prefix+j+1])
                    metric=score(v,teacher[j],label)
                    if arm=="123":
                        match(metric,refs[i,j,"shared3"])
                    if arm=="14" and (i,j) in deep:
                        match(metric,deep[i,j])
                    write(kind="token",i=i,j=j,arm=arm,label=label,ms=times[j],**metric)
                    stats.append(metric)
                values[arm]=mean(r["kl"] for r in stats)
                write(kind="arm_complete",i=i,arm=arm,median_ms=median(times[7:]),kl=values[arm])
                print("measured",i,arm,round(values[arm],5),round(perf_counter()-tick,1),flush=True)
            if i==0:
                best=min(("own_endpoint","own_phase"),key=values.get)
                fitted=[best,"other_endpoint"] if values[best]<=.8*values["14"] else []
                stop=not fitted and min(values["124"],values["134"])>.8*values["123"]
                write(kind="decision",second_book_fitted=fitted,quality_stop=stop)
            elapsed=perf_counter()-tick+(40 if args.recovery and i==0 else 0)
            write(kind="document_complete",i=i,seconds=elapsed)
            del reader,means,bank
            if args.device=="musa":
                torch.musa.empty_cache()
            if i==0 and (stop or elapsed>90):
                write(kind="gate",reason="quality" if stop else "first book exceeded 90 seconds")
                break
        write(kind="complete",seconds=perf_counter()-start+(45 if args.recovery else 0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","probes","transport","snapshots","models","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    p.add_argument("--recovery",action="store_true")
    main(p.parse_args())
