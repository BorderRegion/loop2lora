"""Counterfactually swap the target words of four previously fixed natural quotations."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from coalesced_refresh import Execution
from core_depth_report import read
from layer_history import REV, digest
from ouro_frontier import load_ouro
from paired_retrieval import CAPACITY, PREFIX, answers, paired_conditions, retained
from prefill_dependencies import source_ids
from real_row_refresh import native_build


def materials(args, tok):
    frozen = json.loads(args.original.read_text())
    name, offset, cpu = next(source_ids(args,tok))
    source = frozen["books"][0]
    if (name!=source["name"] or offset!=source["char_offset"] or digest(cpu)!=source["token_sha256"]
            or frozen["revision"]!=REV or frozen["prefix"]!=PREFIX):
        raise ValueError("different source or tokenization")
    qs = [q for q in frozen["queries"] if q["source"]==0 and q["pair"]<2]
    if [q["id"] for q in qs]!=["0-0-0","0-0-1","0-1-0","0-1-1"]:
        raise ValueError("different question selection")
    instruction = tok.backend_tokenizer.encode(frozen["instruction"],add_special_tokens=False).ids
    base = cpu[:PREFIX]
    altered = base.clone()
    for q in qs:
        pos = q["position"]
        if int(base[pos])!=q["gold"] or q["tail_ids"]!=instruction+q["quote_ids"]:
            raise ValueError("question or original answer changed")
        altered[pos]=q["foil"]
    positions = (base!=altered).nonzero().flatten().tolist()
    if positions!=sorted(q["position"] for q in qs) or sorted(base[positions].tolist())!=sorted(altered[positions].tolist()):
        raise ValueError("counterfactual changed frequencies or additional positions")
    for q in qs:
        if altered[q["position"]-12:q["position"]].tolist()!=q["quote_ids"]:
            raise ValueError("other edit overwrote a query")
    spec = dict(questions_hash=hashlib.sha256(args.original.read_bytes()).hexdigest(),name=name,source_token_sha256=digest(cpu),
                variants=[digest(x) for x in (base,altered)], positions=positions, queries=[q["id"] for q in qs])
    return spec, (base,altered), qs, instruction


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    tok = AutoTokenizer.from_pretrained(args.ouro, local_files_only=True)
    spec, contexts, qs, instruction = materials(args, tok)
    if args.prepare:
        with args.manifest.open("x") as out:
            out.write(json.dumps(spec,indent=2)+"\n")
        return
    if json.loads(args.manifest.read_text())!=spec or not args.output:
        raise ValueError("different prepared questions")
    original = read(args.reference)
    if original[0]["manifest_sha256"]!=spec["questions_hash"] or original[0]["revision"]!=REV:
        raise ValueError("different original task")
    old = {(r["arm"],r["query"]):r for r in original if r["kind"]=="answer" and r["context"]==0}
    model, _, source = load_ouro(args.ouro,args.device)
    engine = Execution(args.device,None)
    queries = [dict(id=q["id"],tail=q["quote_ids"]) for q in qs]
    with args.output.open("x",buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,torch=str(torch.__version__),device=torch.musa.get_device_name(),prefix=PREFIX,**spec)
        arms, match = {}, {}
        def run(arm, modes):
            data = {m:[] for m in modes}
            for swap, context in enumerate(contexts):
                ids=context.to(args.device)
                bank,_=engine(model,source,ids,CAPACITY,"fixed") if arm=="fixed" else native_build(model,source,ids,CAPACITY,arm)
                for mode in modes:
                    outputs,_ = answers(model,source,bank,mode,ids,instruction,queries,False)
                    fields = {}
                    for q in qs:
                        gold,foil=(q["foil"],q["gold"]) if swap else (q["gold"],q["foil"])
                        lp=outputs[q["id"]]
                        top=int(lp.argmax())
                        fields[q["id"]]=dict(gold=gold,foil=foil,gold_logp=float(lp[gold]),foil_logp=float(lp[foil]),
                                             margin=float(lp[gold]-lp[foil]),top=top,top_text=tok.decode([top]),
                                             rank=1+int((lp>lp[gold]).sum()))
                    label="dense" if mode=="dense" else arm
                    data[mode].append(fields)
                    write(kind="answer",arm=label,swap=swap,responses=fields,
                          refresh_blocks=engine.last["block_ids"] if arm=="fixed" else None)
                    if not swap and arm=="native":
                        prior="full4" if mode=="dense" else "shared4096"
                        diff={q:r["margin"]-(old[prior,q]["gold_logp"]-old[prior,q]["foil_logp"]) for q,r in fields.items()}
                        match[label]=all((r["margin"]>0)==(old[prior,q]["gold_logp"]>old[prior,q]["foil_logp"])
                                         for q,r in fields.items())
                        write(kind="original_control",arm=label,margin_difference=diff,choices_match=match[label])
                del bank
                torch.musa.empty_cache()
            for mode, fields in data.items():
                label="dense" if mode=="dense" else arm
                arms[label]=paired_conditions(fields)
                write(kind="paired",arm=label,queries=arms[label])
                print(label,[(q,v["reverses"],round(v["mean_margin"],2)) for q,v in arms[label].items()],flush=True)

        tick=perf_counter()
        run("native",("dense","wide"))
        common=[q for q in arms["dense"] if arms["dense"][q]["reverses"] and arms["native"][q]["reverses"]]
        elapsed=perf_counter()-tick
        reason=None
        if not all(match.values()):
            reason="did not reproduce original choices"
        elif len(common)<3:
            reason="fewer than three jointly reversible questions"
        elif elapsed>95:
            reason="reference time"
        write(kind="gate",reference_s=elapsed,common=common,reason=reason)
        if reason is None:
            for arm in ("three","fixed","two"):
                if 235-(perf_counter()-start)<42:
                    reason="insufficient time for next complete arm"
                    break
                run(arm,("wide",))
                write(kind="retention",arm=arm,retains=retained(arms[arm],arms["native"],common))
        write(kind="complete",seconds=perf_counter()-start,reason=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("ouro","texts","panel","original","reference","manifest"):
        p.add_argument(key,type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--device",default="musa")
    p.add_argument("--prepare",action="store_true")
    main(p.parse_args())
