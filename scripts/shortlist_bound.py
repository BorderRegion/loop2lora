"""Exact teacher-KL floor for changing only shallow top-K logits at a fixed prefix."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluate import metrics, read_row
from huginn_runtime import article_panel, initial, load_model, step
from return_head import coda


def fit_temperature(model, panel, scratch, freq):
    """Fit one inverse temperature by solving the convex held-calibration KL derivative."""
    logits = []
    target_mean = freq.real.new_zeros((),dtype=torch.float32)
    tokens = 0
    for rec in panel:
        if rec.get("partition") != "calibration":
            continue
        row = read_row(scratch,rec["i"])
        shallow = coda(model,row["h4"][None].to(freq.device),freq)
        teacher = coda(model,row["h8"][None].to(freq.device),freq).softmax(-1)
        target_mean += (shallow*teacher).sum()
        tokens += shallow.shape[1]
        logits.append(shallow.to(torch.bfloat16))
    target_mean /= tokens

    def derivative(beta):
        total = torch.zeros_like(target_mean)
        for bank in logits:
            x = bank.float()
            total += ((beta*x).softmax(-1)*x).sum()
        return (total/tokens-target_mean).item()

    low, high = .1, 5.
    if derivative(low) > 0 or derivative(high) < 0:
        raise ValueError("temperature root outside the calibration bracket")
    for _ in range(15):
        mid = .5*(low+high)
        if derivative(mid) < 0:
            low = mid
        else:
            high = mid
    return .5*(low+high)


def oracle(ref, q, shortlist):
    p = ref.exp()
    head_p, head_q = ref.gather(-1,shortlist), q.gather(-1,shortlist)
    log_ph, log_qh = head_p.logsumexp(-1), head_q.logsumexp(-1)
    log_pt = ref.scatter(-1,shortlist,-torch.inf).logsumexp(-1)
    log_qt = q.scatter(-1,shortlist,-torch.inf).logsumexp(-1)
    p_h, p_t = log_ph.exp(), log_pt.exp()
    err = p*(ref-q)
    mass = p_h*(log_ph-log_qh)+p_t*(log_pt-log_qt)
    head = (head_p.exp()*(head_p-head_q)).sum(-1)-p_h*(log_ph-log_qh)
    tail = err.scatter(-1,shortlist,0.).sum(-1)-p_t*(log_pt-log_qt)
    best = (q+(log_pt-log_qt).unsqueeze(-1)).scatter(-1,shortlist,head_p)
    chain_err = (err.sum(-1)-mass-head-tail).abs().max().item()
    explicit_err = ((p*(ref-best)).sum(-1)-tail).abs().max().item()
    normalization_err = best.logsumexp(-1).abs().max().item()
    if max(explicit_err,normalization_err,chain_err) > .00005:
        raise ValueError(f"KL partition check failed: {explicit_err}, {normalization_err}, {chain_err}")
    inside = shortlist.eq(ref.argmax(-1,keepdim=True)).any(-1).float()
    return best,dict(mass_kl=mass.mean().item(),within_head_kl=head.mean().item(),
                     tail_kl=tail.mean().item(),teacher_head_mass=p_h.mean().item(),
                     teacher_top_coverage=inside.mean().item(),explicit_error=explicit_err,
                     normalization_error=normalization_err,chain_error=chain_err)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    model,tok = load_model(args.assets/"huginn",args.device)
    panel = [json.loads(s) for s in args.panel.read_text().splitlines()]
    if panel[-1]["kind"] != "complete":
        raise ValueError("incomplete calibration panel")
    wiki = args.assets/"test.parquet"
    inputs = dict(wiki_sha256=hashlib.sha256(wiki.read_bytes()).hexdigest(),
                  book_panel_sha256=hashlib.sha256(args.books.read_bytes()).hexdigest())
    if (inputs["wiki_sha256"] != "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
        or inputs["book_panel_sha256"] != "df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56"):
        raise ValueError("held-out corpus fingerprint mismatch")
    docs = [("wiki_test",i,meta,ids) for i,(meta,ids) in enumerate(article_panel(wiki,tok,96,16,62201))]
    for i,rec in enumerate(json.loads(args.books.read_text())["records"]):
        docs.append(("pg19",i,{k:v for k,v in rec.items() if k!="tokens"},torch.tensor(rec["tokens"][:257])))
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        beta = fit_temperature(model,panel,args.scratch,model.freqs_cis[:,:panel[0]["length"]])
        write(kind="setup",model_revision="bb6621b65e90b6a4b9b29ef88dc83866d450470c",beta=beta,
              primary_k=32,checks=[8,32,128],torch=str(torch.__version__),**inputs)
        for corpus,i,meta,ids in docs:
            pos = torch.arange(len(ids)-1,device=args.device)
            freq = model.freqs_cis.index_select(1,pos)
            ids = ids.to(args.device)
            e,_ = model.embed_inputs(ids[None,:-1],position_ids=pos)
            seed = (622100 if corpus=="wiki_test" else 610211)+i
            h = initial(model,e,seed)
            write(kind="document",corpus=corpus,i=i,seed=seed,length=len(pos),metadata=meta)
            logits = {}
            for depth in range(1,9):
                h = step(model,h,e,freq,depth)
                if depth in (4,5,6,8):
                    logits[depth] = coda(model,h,freq).log_softmax(-1)
            ref = logits[8]
            q = logits[4]
            calibrated = (beta*q).log_softmax(-1)
            for name,logp in [(f"native{d}",v) for d,v in logits.items()]+[("temperature",calibrated)]:
                write(kind="article",corpus=corpus,i=i,arm=name,**metrics(logp,ref,ids[1:]))
            ordered = q.topk(128,dim=-1).indices
            for k in (8,32,128):
                for name,base in (("native",q),("temperature",calibrated)):
                    best,parts = oracle(ref,base,ordered[:,:,:k])
                    write(kind="article",corpus=corpus,i=i,arm=f"{name}_oracle{k}",
                          **metrics(best,ref,ids[1:]),**parts)
        write(kind="complete",seconds=perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","scratch","panel","books","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
