"""Form paired late prompt KV from a measured displacement at an intermediate physical layer."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch

from history_probes import pass_once, score
from layer_history import REV, digest
from ouro_decode import decode
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from prompt_kv import last_prompt, reader_for
from request_budget import prefill


CUT, CAL, RANK = 6, 2048, 96
MOVES = ("carry", "scalar", "rank")


class PromptStates:
    def __init__(self, model):
        self.old = {}
        self.calibration = {}
        self.boundary = None
        self.handles = []
        counts = [0] * 24
        def hook(layer):
            def observe(module, arguments):
                depth = counts[layer]
                counts[layer] += 1
                h = arguments[0].detach()
                if layer >= CUT and depth == 1:
                    self.old[layer] = h.to("cpu")
                if layer >= CUT and depth == 2:
                    self.calibration[layer] = h[:, :CAL].to("cpu")
                    if layer == CUT:
                        self.boundary = h
            return observe
        for layer, module in enumerate(model.model.layers):
            self.handles.append(module.register_forward_pre_hook(hook(layer)))

    def remove(self):
        for h in self.handles:
            h.remove()


class Displacement:
    def __init__(self, states):
        self.states = states
        h = states.boundary[0]
        self.device, self.dtype = h.device, h.dtype
        self.delta = h.float() - states.old[CUT][0].to(h.device).float()
        self.avg = self.delta[:CAL].mean(0)
        self.centered = self.delta - self.avg
        generator = torch.Generator().manual_seed(63096)
        projection = torch.randn(h.shape[-1], RANK, generator=generator) / h.shape[-1]**.5
        coords = (self.centered.bfloat16() @ projection.to(h.device, torch.bfloat16)).float()
        coords -= coords[:CAL].mean(0)
        coords /= coords[:CAL].square().mean(0).clamp_min(1e-6).sqrt()
        design = coords[:CAL].double().cpu()
        gram = design.T @ design + .05 * CAL * torch.eye(RANK, dtype=torch.float64)
        self.fit = torch.linalg.solve(gram, design.T).to(h.device, torch.bfloat16)
        self.coords = coords.bfloat16()
        self.variance = self.centered[:CAL].square().sum().clamp_min(1e-8)

    def predict(self, arm, layer):
        if arm == "single":
            return self.states.boundary, {}
        old = self.states.old[layer][0].to(self.device).float()
        if arm == "carry":
            return (old+self.delta).to(self.dtype)[None], {}
        observed = self.states.calibration[layer][0].to(self.device).float() - old[:CAL]
        offset = observed.mean(0)
        slope = ((observed-offset)*self.centered[:CAL]).sum()/self.variance
        predicted = old + offset + slope*self.centered
        if arm == "rank":
            residual = observed - offset - slope*self.centered[:CAL]
            mapping = self.fit @ residual.bfloat16()
            predicted += (self.coords @ mapping).float()
        return predicted.to(self.dtype)[None], dict(slope=float(slope))


def projected_pair(module, state, rotary, source):
    x = module.input_layernorm(state)
    attention = module.self_attn
    shape = (*x.shape[:-1], -1, attention.head_dim)
    k = attention.k_proj(x).view(shape).transpose(1,2)
    v = attention.v_proj(x).view(shape).transpose(1,2)
    cos, sin = rotary
    return k*cos[:,None] + source.rotate_half(k)*sin[:,None], v


def install(arm, bank, true_prefix, displacement, model, rotary, source):
    """Arms run in descending order of exact physical depth, ending at the two-pass baseline."""
    end = bank.prefix - 1
    slopes = {}
    for l, module in enumerate(model.model.layers):
        late = bank.buffers[48+l]
        if arm == "two" or (arm == "cut10" and l > 10) or (arm in ("cut6", "cal_only") and l > CUT):
            for dest, old in zip(late,bank.buffers[24+l],strict=True):
                dest[:,:,:end].copy_(old[:,:,:end])
        elif arm in ("single", *MOVES) and l > CUT:
            state, info = displacement.predict(arm, l)
            pair = projected_pair(module, state, rotary, source)
            for dest, new in zip(late,pair,strict=True):
                dest[:,:,:end].copy_(new[:,:,:end])
            if info:
                slopes[l] = info["slope"]
            del state, pair, new
        if arm in ("cal_only","single",*MOVES) and l > CUT:
            for dest, exact in zip(late,true_prefix[l],strict=True):
                dest[:,:,:CAL].copy_(exact)
        for dest, new in zip(bank.buffers[72+l],late,strict=True):
            dest[:,:,:end].copy_(new[:,:,:end])
    return slopes


class ShallowSuffix:
    """Real shallow paths are common to interventions that touch only the deep prompt."""
    def __init__(self, model, source, bank, ids, device):
        self.model, self.source, self.bank = model, source, bank
        self.ids, self.prefix = ids, bank.prefix
        self.positions = torch.arange(len(ids),device=device)
        self.reader = reader_for(bank,model,device)
        self.states, self.supports = [], []

    def record(self):
        results = []
        with patch.object(self.source,"eager_attention_forward",self.reader):
            for pos in range(self.prefix,len(self.ids)-1):
                self.bank.pos = pos
                self.reader.begin(pos)
                at = self.positions[pos:pos+1]
                h = self.model.model.embed_tokens(self.ids[pos:pos+1][None])
                rot = self.model.model.rotary_emb(h,at[None])
                for depth in range(4):
                    h = pass_once(self.model,h,self.bank,at,rot,depth)
                    if depth == 1:
                        self.states.append(h)
                if self.reader.count != 96:
                    raise ValueError("incomplete target")
                self.supports.append(torch.stack([self.reader.selected[l] for l in range(24)]).to(torch.int16))
                results.append(self.model.lm_head(h)[0,0].float().log_softmax(-1).cpu())
        return torch.stack(results)

    def replay(self):
        results = []
        with patch.object(self.source,"eager_attention_forward",self.reader):
            for j, (initial, support) in enumerate(zip(self.states,self.supports,strict=True)):
                pos = self.prefix+j
                self.bank.pos = pos
                self.reader.begin(pos)
                self.reader.selected = support.long().unbind(0)
                self.reader.count = 48
                at = self.positions[pos:pos+1]
                rot = self.model.model.rotary_emb(initial,at[None])
                h = pass_once(self.model,initial,self.bank,at,rot,2)
                h = pass_once(self.model,h,self.bank,at,rot,3)
                if self.reader.count != 96:
                    raise ValueError("incomplete continuation")
                results.append(self.model.lm_head(h)[0,0].float().log_softmax(-1).cpu())
        return torch.stack(results)

    def check(self, outputs):
        errors = []
        with patch.object(self.source,"eager_attention_forward",self.reader):
            for j in (len(outputs)-1,0):
                pos = self.prefix+j
                self.bank.pos = pos
                self.reader.begin(pos)
                logits = decode(self.model,self.bank,self.ids[pos:pos+1][None],self.positions[pos:pos+1],4)
                lp = logits.float().log_softmax(-1).cpu()
                errors.append(float((lp-outputs[j]).abs().max()))
        if not all(e <= .001 for e in errors):
            raise ValueError(f"late replay changed vocabulary: {errors}")
        return errors


def assess(outputs, teacher, cpu, prefix, write, i, arm):
    results = []
    for j, lp in enumerate(outputs):
        label = int(cpu[prefix+j])
        values = score(lp,teacher[j],label)
        write(kind="token",i=i,j=j,arm=arm,label=label,**values)
        if j:
            results.append(values["kl"])
    return mean(results)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    model, tok, source = load_ouro(args.ouro,args.device)
    if json.loads(args.manifest.read_text())["revision"]!=REV:
        raise ValueError("unexpected frozen model")
    prefix = 32704
    second = None
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),prefix=prefix,cut=CUT,cal=CAL,rank=RANK,seed=63096)
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick = perf_counter()
            ids = cpu.to(args.device)
            torch.musa.empty_cache()
            capture = PromptStates(model)
            try:
                bank,fused = prefill(model,source,ids[:prefix],len(ids),"musa_flash",1)
            finally:
                capture.remove()
            true_prefix = {l:[t[:,:,:CAL].cpu() for t in bank.buffers[48+l]] for l in range(CUT+1,24)}
            transport = Displacement(capture)
            positions = torch.arange(prefix,device=args.device)[None]
            rotary = model.model.rotary_emb(capture.boundary,positions)
            # Project an exact observed input through the same frozen rotary K and native V maps.
            projected = projected_pair(model.model.layers[CUT],capture.boundary,rotary,source)
            projection_errors = [float((new[:,:,:32]-actual[:,:,:32]).abs().max())
                                 for new,actual in zip(projected,bank.buffers[48+CUT],strict=True)]
            del projected
            if max(projection_errors) != 0:
                raise ValueError(f"exact paired projection mismatch: {projection_errors}")
            arms = second if second is not None else ["native","three","cut10","cut6","cal_only","single",*MOVES,"two"]
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu),arms=arms,
                  paired_projection_errors=projection_errors)
            results = {}
            for arm in arms:
                slopes = {} if arm=="native" else install(arm,bank,true_prefix,transport,model,rotary,source)
                first = last_prompt(model,source,bank,ids)
                if arm == "native":
                    base_kl = score(first,fused[0].float().log_softmax(-1).cpu(),int(cpu[prefix]))["kl"]
                    if base_kl > .005:
                        raise ValueError("last prompt word differs from fused native")
                    write(kind="first_check",i=i,kl=base_kl)
                    suffix = ShallowSuffix(model,source,bank,ids,args.device)
                    following = suffix.record()
                else:
                    following = suffix.replay()
                checks = suffix.check(following)
                outputs = torch.cat((first[None],following))
                if arm == "native":
                    teacher = outputs
                results[arm] = assess(outputs,teacher,cpu,prefix,write,i,arm)
                write(kind="arm_complete",i=i,arm=arm,kl=results[arm],replay_errors=checks,slopes=slopes)
                print(i,arm,round(results[arm],5),round(perf_counter()-tick,1),flush=True)
            seconds = perf_counter()-tick
            write(kind="document_complete",i=i,seconds=seconds)
            if i==0:
                chosen = min(MOVES,key=results.get)
                second = ["native","three","cut10","cal_only","single",chosen,"two"]
                stop = seconds>100 or results["three"]>.03
                write(kind="decision",stop=stop,chosen=chosen,second=second)
                if stop:
                    break
            del suffix, bank, true_prefix, transport, capture, rotary, teacher, outputs
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","manifest","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="musa")
    main(parser.parse_args())
