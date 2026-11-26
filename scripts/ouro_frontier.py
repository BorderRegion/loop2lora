"""Replicate the frozen-value routing bounds on Ouro's native four-loop architecture."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer

from evaluate import metrics,read_row
from value_hull import bounds,cat_heads,check_line_segment


LAYERS = (0,3,6,9,12,15,18,23)


def load_ouro(path,device):
    if device == "musa":
        import torch_musa  # noqa: F401
    path = path.resolve()
    sys.path.insert(0,str(path.parent))
    source = import_module(path.name+".modeling_ouro")
    model = source.OuroForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation="eager",
                                                   local_files_only=True).to(device).eval()
    return model,AutoTokenizer.from_pretrained(path,local_files_only=True),source


class Capture:
    def __init__(self,native,picked):
        self.native,self.picked = native,picked
        self.visits = [0]*24
        self.records = {}

    def observe(self,module,q,k,v,mask,*args,**kwargs):
        out,weights = self.native(module,q,k,v,mask,*args,**kwargs)
        layer = module.layer_idx
        self.visits[layer] += 1
        depth = self.visits[layer]
        if layer in LAYERS and depth in (1,2,4):
            ps = weights[0,:,self.picked].float()
            future = torch.arange(v.shape[2],device=v.device)[None,:] > self.picked[:,None]
            if ps.masked_select(future[None]).abs().sum().item() != 0.:
                raise ValueError("future value received attention")
            ps = ps/ps.sum(-1,keepdim=True)
            self.records[depth,layer] = v[0],ps,out[0,self.picked].transpose(0,1)
        return out,weights


def text_documents(args,huginn,ouro,reference):
    books = json.loads(args.books.read_text())["records"]
    for rec in [x for x in reference if x["kind"]=="document"]:
        corpus,i = rec["corpus"],rec["i"]
        if corpus == "wiki":
            old = read_row(args.scratch,i)["ids"].tolist()
        else:
            if books[i]["sha256"] != rec["sha256"]:
                raise ValueError("book identity mismatch")
            old = books[i]["tokens"][:rec["length"]+1]
        if len(old) != rec["length"]+1:
            raise ValueError("original text window length mismatch")
        passage = huginn.decode(old,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        ids = torch.tensor(ouro.backend_tokenizer.encode(passage,add_special_tokens=False).ids)
        meta = dict(original_sha256=rec["sha256"],text_sha256=hashlib.sha256(passage.encode()).hexdigest(),
                    token_sha256=hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest(),
                    replacement_characters=passage.count("\ufffd"),length=len(ids)-1)
        yield corpus,i,ids,meta


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    manifest = json.loads(args.manifest.read_text())
    if manifest["revision"] != "574fa66cb8bf5abdc979642d01cf2b79b16bfab1":
        raise ValueError("unexpected Ouro revision")
    reference = [json.loads(s) for s in args.audit.read_text().splitlines()]
    if reference[-1]["kind"] != "complete":
        raise ValueError("Huginn reference missing")
    line_error = check_line_segment()
    model,tokenizer,source = load_ouro(args.ouro,args.device)
    if (model.model.total_ut_steps, len(model.model.layers),model.config.num_key_value_heads) != (4,24,16):
        raise ValueError("unexpected architecture")
    huginn = AutoTokenizer.from_pretrained(args.huginn,local_files_only=True)
    weights = {l:model.model.layers[l].self_attn.o_proj.weight.float() for l in LAYERS}
    audits = {l:w.cpu().double() for l,w in weights.items()}
    core_bytes = sum(p.numel()*p.element_size() for layer in model.model.layers for p in layer.parameters() if p.ndim==2)
    kv_bytes = 2*len(model.model.layers)*model.config.num_key_value_heads*model.config.head_dim*2
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=manifest["revision"],line_segment_error=line_error,layers=LAYERS,
              target_loops=[4],banks=["two","one_and_two"],transformers=transformers.__version__,
              dtype="bfloat16",implementation="official eager; fixed exit_at_step",core_matrix_bytes=core_bytes,
              head_bytes=model.lm_head.weight.numel()*model.lm_head.weight.element_size(),
              kv_bytes_per_loop_per_position=kv_bytes,block_size=model.config.max_position_embeddings,
              torch=str(torch.__version__))
        for corpus,i,ids,metadata in text_documents(args,huginn,tokenizer,reference):
            length = len(ids)-1
            if length < 16:
                raise ValueError("too few positions")
            rng = random.Random(62800+i+(0 if corpus=="wiki" else 1000))
            sel = torch.tensor([rng.randrange(j*length//16,(j+1)*length//16) for j in range(16)],device=args.device)
            mask = torch.arange(length,device=args.device)[None,:]>sel[:,None]
            cap = Capture(source.eager_attention_forward,sel)
            x = ids[None,:-1].to(args.device)
            with patch.object(source,"eager_attention_forward",cap.observe):
                _,states,_ = model.model(input_ids=x,use_cache=False)
            if cap.visits != [4]*24 or len(states) != 4:
                raise ValueError("failed to capture all four official loops")
            logits = [model.lm_head(h) for h in states]
            if (corpus,i) in (("wiki",32),("pg19",0)):
                for d in (2,4):
                    native = model(input_ids=x,use_cache=False,exit_at_step=d-1).logits
                    err = (native-logits[d-1]).abs().max().item()
                    if err != 0:
                        raise ValueError(f"official fixed-depth readout mismatch: {err}")
                    write(kind="native_check",corpus=corpus,i=i,depth=d,max_logit_error=err)
            logp = [l.float().log_softmax(-1) for l in logits]
            labels = ids[1:].to(args.device)
            write(kind="document",corpus=corpus,i=i,queries=sel.tolist(),**metadata)
            for d,lp in enumerate(logp,1):
                write(kind="article",corpus=corpus,i=i,arm=f"native{d}",**metrics(lp,logp[-1],labels))
            for l in LAYERS:
                old,p0,before = cap.records[2,l]
                early = cap.records[1,l][0].float()
                _,p1,target = cap.records[4,l]
                old,target = old.float(),target.float()
                weight = weights[l]
                baseline = (cat_heads(p0@old-target)@weight.T).square().sum().item()
                rounding = (cat_heads(p0@old-before.float())@weight.T).square().sum().item()
                for bank in ("two","one_and_two"):
                    if bank == "two":
                        v,blocked,base,route = old,mask,p0,p1
                    else:
                        v,blocked = torch.cat((old,early),1),torch.cat((mask,mask),1)
                        base,route = F.pad(p0,(0,length)),F.pad(p1,(0,length))
                    result = bounds(v,blocked,target,weight,base,route,64,audits[l])
                    write(kind="hull",corpus=corpus,i=i,layer=l,future=4,bank=bank,
                          baseline_rounding_fraction=rounding/max(baseline,1e-20),
                          **{k:v.tolist() for k,v in result.items()})
            print("certified",corpus,i,flush=True)
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro","huginn","manifest","scratch","books","audit","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
