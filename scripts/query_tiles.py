"""Measure full-versus-local counterfactual losses on every contiguous recurrent query tile."""

import argparse
import base64
import json
import zlib
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F

from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from request_budget import fused


def packed(x):
    data = x.contiguous().float().cpu().numpy().astype("<f4", copy=False).tobytes()
    return base64.b64encode(zlib.compress(data)).decode("ascii")


def local_attention(q, k, v, full, scaling):
    heads, n, size = q.shape[1:]
    width = 256
    pad = -n % width

    def blocks(x):
        a = F.pad(x[0], (0, 0, 0, pad)) if pad else x[0]
        return a.reshape(heads, -1, width, size).transpose(0, 1).contiguous()

    block, logz, _, _ = torch.ops.aten._scaled_dot_product_attention_flash_musa(
        blocks(q), blocks(k), blocks(v), None, 0., True, False, scale=scaling)
    if logz.shape != block.shape[:-1]:
        raise ValueError(f"unexpected local kernel partitions {tuple(logz.shape)}, {tuple(block.shape)}")
    current = block.transpose(0, 1).reshape(heads, -1, size)[:, :n].float()
    logz = logz.transpose(0, 1).reshape(heads, -1)[:, :n].float()
    scores = ((q @ k[:, :, :16].transpose(-1, -2)) * scaling)[0].float()
    weight = (scores.logsumexp(-1)-logz).sigmoid()[..., None]
    sink = scores.softmax(-1) @ v[0, :, :16].float()
    result = (current + weight*(sink-current)).transpose(0, 1).to(q.dtype)
    result[:width] = full[:width]
    return result


def explicit_check(q, k, v, pos, local, scaling):
    columns = torch.arange(256, device=q.device)
    past_block = (pos[:, None] // 256)*256 + columns
    sink = columns[:16].expand(len(pos), -1)
    ids = torch.cat((sink,past_block),dim=1)
    mask = (ids<=pos[:,None]) & torch.cat(((pos>=256)[:,None].expand_as(sink),
                                           torch.ones_like(past_block,dtype=torch.bool)),dim=1)
    ids = ids.clamp_max(q.shape[2]-1)
    query = q[0, :, pos, :].unsqueeze(-2)
    scores = ((query @ k[0, :, ids, :].transpose(-1,-2)) * scaling).float()
    weights = scores.masked_fill(~mask[None,:,None], -torch.inf).softmax(-1)
    actual = (weights @ v[0, :, ids, :].float()).squeeze(-2).transpose(0,1)
    return float((actual-local[pos].float()).square().sum()/actual.square().sum())


class Tiles:
    def __init__(self, model, positions, write, book):
        self.model = model
        self.positions = positions
        self.write = write
        self.book = book
        self.pending = None
        self.count = 0
        self.observed = {}

    def __call__(self, module, q, k, v, mask, scaling, **kwargs):
        output = fused(module, q, k, v, mask, scaling, **kwargs)
        full = output[0][0]
        depth, layer = divmod(self.count, 24)
        self.count += 1
        if layer != module.layer_idx or self.pending is not None:
            raise ValueError("wrong attention callback order")
        local = local_attention(q, k, v, full, scaling)
        if depth==0 and layer==0:
            pos = torch.cat((self.positions.new_tensor([0,15,255,256,511]), self.positions))
            diff = explicit_check(q,k,v,pos,local,scaling)
            self.write(kind="kernel_check",i=self.book,error=diff)
            if diff > .001:
                raise ValueError("local partition differs from explicit local attention")
        # Only the two sentinel queries per tile are used for the raw-input signal.
        delta = full.unflatten(0,(-1,32))[:,7::16].float() - local.unflatten(0,(-1,32))[:,7::16].float()
        pre = delta.square().sum((1,2,3))*16
        self.pending = depth+1,layer,local.flatten(1),pre
        return output

    def residual(self, expected_layer):
        def observe(module, args, output):
            depth, layer, local, pre = self.pending
            self.pending = None
            if layer!=expected_layer:
                raise ValueError("incorrect addition site")
            native = output[0].float()
            mod = self.model.model.layers[layer]
            after = mod.input_layernorm_2.forward(mod.self_attn.o_proj(local[None]))[0].float()
            loss = (after-native).square().sum(1)
            by_tile = loss.view(-1,32)
            energy = native.square().sum(1).view(-1,32).sum(1)
            if not torch.isfinite(loss).all() or float(loss[:256].sum()/energy[:8].sum())>1e-6:
                raise ValueError("nonfinite residual or different all-local prefix")
            loss[:256] = 0
            probe = loss[self.positions]
            self.observed[depth,layer] = probe.cpu().tolist()
            self.write(kind="layer",i=self.book,depth=depth,layer=layer,energy=packed(energy),
                       local=packed(by_tile.sum(1)),two_post=packed(by_tile[:,7::16].sum(1)*16),
                       two_pre=packed(pre),old_positions=probe.cpu().tolist())
        return observe


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    ref = read(args.reference)
    if ref[0]["revision"]!=REV:
        raise ValueError("model differs")
    n = ref[0]["prefix"]
    docs = {r["name"]:r for r in ref if r["kind"]=="document"}
    ground = {(r["i"],r["depth"],r["layer"]):r["sse"]["local"] for r in ref if r["kind"]=="layer"}
    model,tok,source = load_ouro(args.ouro,args.device)
    pos = torch.tensor(ref[0]["positions"],device=args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")

        write(kind="setup",revision=REV,torch=str(torch.__version__),device=torch.musa.get_device_name(),
              prefix=n,query_tile=32,local_block=256,sink=16,encoding="base64 zlib little-endian float32")
        for i,(name,offset,cpu) in enumerate(source_ids(args,tok)):
            tick=perf_counter()
            doc=docs[name]
            if offset!=doc["char_offset"] or digest(cpu)!=doc["token_sha256"] or n%32:
                raise ValueError("different input")
            write(kind="document",i=i,name=name,char_offset=offset,token_sha256=digest(cpu))
            capture=Tiles(model,pos,write,i)
            handles=[m.input_layernorm_2.register_forward_hook(capture.residual(l)) for l,m in enumerate(model.model.layers)]
            try:
                with patch.object(model.model,"total_ut_steps",3),patch.object(source,"eager_attention_forward",capture):
                    model.model(input_ids=cpu[:n][None].to(args.device),attention_mask={"full_attention":None},use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            if capture.count!=72 or len(capture.observed)!=72:
                raise ValueError("incomplete causal prompt")
            for d in (2,3):
                before=sum(sum(ground[i,d,l]) for l in range(24))
                now=sum(sum(capture.observed[d,l]) for l in range(24))
                diff=abs(now/before-1)
                write(kind="control",i=i,depth=d,error=diff)
                if diff>.04:
                    raise ValueError("counterfactual differs from independent explicit calculation")
            elapsed=perf_counter()-tick
            print(name, round(elapsed,1), flush=True)
            write(kind="document_complete",i=i,seconds=elapsed)
            if i==0 and elapsed>60:
                break
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","texts","panel","reference","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
