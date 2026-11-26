"""Read multiple stage-aligned KV histories in one set of shared physical sweeps."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers

from candidate_margins import documents
from causal_control import REV, TRAIN_HASH
from delayed_secants import attention_history
from huginn_runtime import article_panel, initial, load_model, step, sync
from logit_direction import digest, read
from midpoint_response import token_digest
from return_head import coda


PATHS = {"A":(3,4,5), "B":(3,5,7), "C":(5,6,7), "D":(3,(4,4,6,6),7)}
PAIRS = ["".join(x) for x in combinations(PATHS,2)]


def address(name, sweep, layer):
    if sweep<=2:
        return sweep
    stage = PATHS[name][sweep-3]
    return stage[layer] if isinstance(stage,tuple) else stage


def scores(logits, teacher, labels):
    lp = logits.log_softmax(-1)
    return dict(kl=(teacher.exp()*(teacher-lp)).sum(-1).tolist(),
                nll=(-lp.gather(-1,labels[:,None]).squeeze(1)).tolist(),chosen=logits.argmax(-1).tolist())


def collect(model, cpu, length, seed, device, audit=False):
    pos = torch.arange(len(cpu)-1,device=device)
    e,_ = model.embed_inputs(cpu[None,:-1].to(device),position_ids=pos)
    origin = initial(model,e,seed)[:,:length].contiguous()
    e = e[:,:length].contiguous()
    freq = model.freqs_cis[:,:length]
    states = {0:origin}
    banks = {}
    for depth in range(1,9):
        with attention_history() as kv:
            states[depth] = step(model,states[depth-1],e,freq,depth)
        banks[depth] = kv
    with attention_history() as coda_bank:
        native7 = coda(model,states[7],freq)[0]
    native = {depth:coda(model,states[depth],freq)[0] for depth in (5,6,8)}
    native[7] = native7
    # Explicit attention audits check lane zero, so put the path with the largest depth displacement first.
    names = ["C","D","B","A"]
    h = states[2].expand(len(names),-1,-1).contiguous()
    embeddings = e.expand_as(h).contiguous()
    checks = [] if audit else None
    for sweep in (3,4,5):
        combined = []
        for layer in range(4):
            rows = [banks[address(n,sweep,layer)][layer] for n in names]
            combined.append(tuple(torch.cat(column,dim=0) for column in zip(*rows,strict=True)))
        with attention_history(combined,checks):
            h = step(model,h,embeddings,freq,sweep)
    if not torch.equal(h[names.index("A")],states[5][0]):
        raise ValueError("the normal five-sweep Core changed in the shared call")
    historical_coda = [(k.expand(len(names),-1,-1,-1).contiguous(),v.expand(len(names),-1,-1,-1).contiguous())
                       for k,v in coda_bank]
    with attention_history(historical_coda,checks):
        out = coda(model,h,freq)
    return dict(zip(names,out)),native,(origin,e,freq),checks


def solve_scalar(base, direction, teacher, lo, hi, per_position):
    prob = teacher.exp()
    moment = (prob*direction).sum(-1,keepdim=True)
    zero = torch.zeros_like(moment) if per_position else moment.new_zeros(())
    left, right = zero+lo, zero+hi
    for _ in range(18):
        center = (left+right)*.5
        grad = ((base+center*direction).softmax(-1)*direction).sum(-1,keepdim=True)-moment
        grad = grad if per_position else grad.mean()
        left,right = torch.where(grad<0,center,left),torch.where(grad<0,right,center)
    a = (left+right)*.5
    logits = base+a*direction
    lp = logits.log_softmax(-1)
    kl = (prob*(teacher-lp)).sum(-1,keepdim=True)
    grad = (lp.exp()*direction).sum(-1,keepdim=True)-moment
    if not per_position:
        return float(a),float(kl.mean())
    lower = kl + torch.minimum(grad*(left-a),grad*(right-a))
    return logits,a[:,0],kl[:,0],lower[:,0]


def fit(examples):
    bank = {key:torch.cat([e[key] for e in examples]) for key in (*PATHS,"teacher")}
    teacher = bank.pop("teacher")
    scales, temp_loss, alpha, pair_loss = {}, {}, {}, {}
    for name,logits in bank.items():
        scales[name],temp_loss[name] = solve_scalar(torch.zeros_like(logits),logits,teacher,.65,1.5,False)
    for pair in PAIRS:
        a,b = pair
        x,y = scales[a]*bank[a],scales[b]*bank[b]
        alpha[pair],pair_loss[pair] = solve_scalar(x,y-x,teacher,-4.,5.,False)
    return dict(scales=scales,single_kl=temp_loss,alpha=alpha,pair_kl=pair_loss,
                single=min(temp_loss,key=temp_loss.get),pair=min(pair_loss,key=pair_loss.get))


class HistoryBank:
    """Write only canonical rows. Every reader must find a fully produced strict prefix."""

    def __init__(self,length):
        self.length = length
        self.data = {}
        self.written = {}
        self.native = F.scaled_dot_product_attention

    def operation(self,stage_keys,positions,write_rows,layer):
        def apply(q,k,v,*args,**kwargs):
            i = layer[0]
            layer[0] += 1
            keys = [(key(i),i) for key in stage_keys]
            for row in write_rows:
                key = keys[row]
                pos = positions[row]
                if key not in self.data:
                    shape = (1,k.shape[1],self.length,k.shape[-1])
                    self.data[key] = k.new_zeros(shape),v.new_zeros(shape)
                    self.written[key] = 0
                if self.written[key]!=pos:
                    raise ValueError("canonical bank is missing an earlier write")
                sk,sv = self.data[key]
                sk[:,:,pos:pos+1] = k[:,:,row:row+1]
                sv[:,:,pos:pos+1] = v[:,:,row:row+1]
                self.written[key] += 1
            out = []
            for row,(key,pos) in enumerate(zip(keys,positions,strict=True)):
                kr,vr = k[:,:,row:row+1],v[:,:,row:row+1]
                if pos:
                    if self.written.get(key,0)<pos:
                        raise ValueError("current query read an unfinished deep prefix")
                    sk,sv = self.data[key]
                    kr,vr = torch.cat((sk[:,:,:pos],kr),2),torch.cat((sv[:,:,:pos],vr),2)
                out.append(self.native(q[:,:,row:row+1].contiguous(),kr.contiguous(),vr.contiguous(),is_causal=False))
            return torch.cat(out,2)
        return apply


def stream(model, inputs, native, length=24):
    origin,e,freq = inputs
    cache = HistoryBank(length)
    pending = origin[:,0:1]
    names = list(PATHS)
    outputs = []
    for t in range(length):
        positions = [max(0,t-1)]+[t]*len(names)
        at = torch.tensor(positions,device=e.device)
        h = torch.cat([pending]+[origin[:,t:t+1]]*len(names),1)
        embedding, angles = e.index_select(1,at),freq.index_select(1,at)
        for sweep in range(1,6):
            layer = [0]
            keys = [lambda i:sweep+2]+[lambda i,n=n:address(n,sweep,i) for n in names]
            write = ([0] if t else []) + ([1] if sweep<=2 else [])
            with patch.object(F,"scaled_dot_product_attention",cache.operation(keys,positions,write,layer)):
                h = step(model,h,embedding,angles,sweep)
            if layer[0]!=4:
                raise ValueError("shared sweep missed a physical block")
            if sweep==2:
                pending = h[:,1:2].contiguous()
        layer = [0]
        with patch.object(F,"scaled_dot_product_attention",cache.operation([lambda i:0]*len(positions),positions,
                                                                          [0] if t else [],layer)):
            out = coda(model,h,angles)[0]
        if layer[0]!=2:
            raise ValueError("wrong number of shared Coda layers")
        outputs.append(out)
    packed = torch.stack(outputs)
    original = native[7][:length-1]
    reference = original.log_softmax(-1)
    lp = packed[1:,0].log_softmax(-1)
    prev_kl = (reference.exp()*(reference-lp)).sum(-1)
    return ({n:packed[:,j+1] for j,n in enumerate(names)},
            dict(previous_kl=prev_kl.tolist(),previous_chosen=packed[1:,0].argmax(-1).tolist(),
                 native_chosen=original.argmax(-1).tolist(),paid_core_calls=5*length))


@torch.inference_mode()
def run(args):
    start = perf_counter()
    archive = read(args.previous)
    cal = json.loads(args.calibration.read_text())
    if (archive[0]["revision"]!=REV or cal["revision"]!=REV or digest(args.train)!=TRAIN_HASH
            or digest(args.books)!=archive[0]["pg19_panel_sha256"] or digest(args.assets/"test.parquet")!=archive[0]["wiki_test_sha256"]):
        raise ValueError("model or dataset version changed")
    docs = {(r["corpus"],r["i"]):r for r in archive if r["kind"]=="document"}
    ref = {(r["corpus"],r["i"],r["arm"]):r for r in archive if r["kind"]=="arm"}
    model,tok = load_model(args.assets/"huginn",args.device)
    if model.config.test_time_noise or len(model.transformer.core_block)!=4:
        raise ValueError("requires the deterministic shared four-layer Core")
    training = article_panel(args.train,tok,96,16,62020)
    if ([m for m,_ in training]!=cal["documents"][:16] or
            set(m["article"] for m,_ in training).intersection(d["meta"].get("article") for d in docs.values())):
        raise ValueError("calibration identity or train/test split")
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")

        emit(kind="setup",revision=REV,wiki_revision=archive[0]["wiki_revision"],pg19_panel_sha256=digest(args.books),
             wiki_test_sha256=archive[0]["wiki_test_sha256"],train_sha256=TRAIN_HASH,
             previous_sha256=digest(args.previous),protocol_sha256=digest(args.protocol),calibration_sha256=digest(args.calibration),
             train_documents=[m for m,_ in training],torch=str(torch.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name())
        examples = []
        for i,(_,cpu) in enumerate(training):
            logits,native,_,_ = collect(model,cpu,96,206200+i,args.device)
            idx = torch.arange(i%6,96,6,device=args.device)
            examples.append({**{n:v.index_select(0,idx) for n,v in logits.items()},
                             "teacher":native[8].index_select(0,idx).log_softmax(-1)})
        learned = fit(examples)
        emit(kind="fit",positions=sum(len(e["teacher"]) for e in examples),**learned)
        del examples
        count = 0
        for corpus,i,meta,cpu in documents(args,tok):
            if (corpus,i) not in docs:
                continue
            doc = docs[corpus,i]
            if token_digest(cpu)!=doc["source_token_sha256"] or meta!=doc["meta"]:
                raise ValueError("evaluation input mismatch")
            logits,native,inputs,audit = collect(model,cpu,64,doc["seed"],args.device,i==0)
            teacher = native[8].log_softmax(-1)
            labels = cpu[1:65].to(args.device)
            def event(**data):
                emit(corpus=corpus,i=i,**data)
            def record(name,predicted):
                event(kind="arm",arm=name,**scores(predicted,teacher,labels))
            for d,x in native.items():
                vals = scores(x,teacher,labels)
                original = ref[corpus,i,f"native{d}"]
                if vals["chosen"]!=original["chosen"] or max(abs(a-b) for a,b in zip(vals["kl"],original["kl"],strict=True))>1e-6:
                    raise ValueError("native output changed")
            scaled = {n:learned["scales"][n]*v for n,v in logits.items()}
            for n in PATHS:
                record(n,logits[n])
                record("scaled_"+n,scaled[n])
            lower,upper,oracle = [],[],[]
            first_token_range = max(float((v[0]-logits["A"][0]).abs().max()) for v in logits.values())
            checks = []
            for pair in PAIRS:
                a,b = pair
                first,delta = scaled[a],scaled[b]-scaled[a]
                record("fit_"+pair,first+learned["alpha"][pair]*delta)
                mixed = torch.logaddexp(first.log_softmax(-1),scaled[b].log_softmax(-1))
                record("average_"+pair,mixed)
                best,alpha,up,low = solve_scalar(first,delta,teacher,-4.,5.,True)
                upper.append(up)
                lower.append(low)
                oracle.append(best)
                event(kind="interval",pair=pair,alpha=alpha.tolist(),lower=low.tolist(),upper=up.tolist())
                if audit is not None:
                    t = 37
                    # Form the held-out check in FP64 directly from the archived raw BF16-valued scores.
                    tx = native[8][t:t+1].cpu().double().log_softmax(-1)
                    ax = learned["scales"][a]*logits[a][t:t+1].cpu().double()
                    bx = learned["scales"][b]*logits[b][t:t+1].cpu().double()
                    _,coeff,hi,lo = solve_scalar(ax,bx-ax,tx,-4.,5.,True)
                    checks.append(dict(pair=pair,t=t,fp64_alpha=float(coeff),fp64_interval=[float(lo),float(hi)],
                                       fp32_interval=[float(low[t]),float(up[t])]))
            best_ids = torch.stack(upper).argmin(0)
            oracle_logits = torch.stack(oracle)[best_ids,torch.arange(64,device=args.device)]
            record("oracle_pair",oracle_logits)
            event(kind="document",meta=meta,seed=doc["seed"],prefix_token_sha256=doc["prefix_token_sha256"],
                  labels=labels.tolist(),best_ids=best_ids.tolist(),lower=torch.stack(lower).amin(0).tolist(),
                  first_token_max_logit=first_token_range,attention_audits=audit or [],fp64_checks=checks)
            if i==0:
                streaming,detail = stream(model,inputs,native)
                for n,prediction in streaming.items():
                    data = scores(prediction,teacher[:len(prediction)],labels[:len(prediction)])
                    event(kind="stream",arm=n,**data)
                event(kind="canonical",**detail)
            count += 64
        sync(args.device)
        if count!=512 or out.tell()>3*2**20:
            raise ValueError("position or output budget changed")
        emit(kind="complete",positions=count,seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("assets","books","train","previous","calibration","protocol","output"):
        p.add_argument(n,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
