"""Keep zero, one or two real early passes before the same two-pass omission and a deep contiguous suffix."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
import transformers

from causal_control import REV, TRAIN_HASH
from delayed_secants import attention_history
from depth_bank_readouts import scores
from huginn_runtime import article_panel, initial, load_model, step, sync
from logit_direction import digest, read
from midpoint_response import token_digest
from midpoint_response_fit import RIDGE, basis, channel_fit
from return_head import coda


def initialize(model,cpu,seed,device):
    pos = torch.arange(len(cpu)-1,device=device)
    e,_ = model.embed_inputs(cpu[None,:-1].to(device),position_ids=pos)
    return e,initial(model,e,seed),model.freqs_cis[:,:len(pos)]


def fit(rows, mappings=None):
    data = {k:np.concatenate([doc[k] for doc in rows]).astype(np.float32) for k in rows[0]}
    means = {n:value.mean(0,dtype=np.float64).astype(np.float32) for n,value in data.items()}
    scaled, scales = {},{}
    for n,value in data.items():
        value = value-means[n]
        scales[n] = np.maximum(np.sqrt(np.einsum("nd,nd->d",value,value)/len(value)),1e-5)
        scaled[n] = value/scales[n]
    packed,info = {},{}
    if mappings is None:
        mappings = [(str(i),str(i),str(i+2),(str(i),"e"),155000+i) for i in range(3)]
    for key,source,goal,names,seed in mappings:
        y = data[goal]-data[source]
        center = y.mean(0,dtype=np.float64).astype(np.float32)
        y -= center
        coeff,residual = channel_fit(scaled,names,y)
        u = basis(residual,seed)[:,:32].copy()
        n,d = y.shape
        gram = sum(scaled[name]@scaled[name].T for name in names)/(len(names)*d)
        gram.flat[::n+1] += RIDGE
        coordinates = residual@u
        alpha = cho_solve(cho_factor(gram),coordinates)
        weights = np.stack([scaled[name].T@alpha/(len(names)*d) for name in names])
        error = np.linalg.norm(gram@alpha-coordinates)/np.linalg.norm(coordinates)
        if not np.isfinite(error) or error>.001:
            raise ValueError("ridge solution changed")
        params = dict(gain=coeff,basis=u,weights=weights,bias=center,mean=np.stack([means[x] for x in names]),
                      scale=np.stack([scales[x] for x in names]))
        for field,value in params.items():
            tensor = value.astype(np.float16)
            if not np.isfinite(tensor).all() or (field=="scale" and np.any(tensor<=0)):
                raise ValueError("unrepresentable calibrated coefficients")
            packed[f"{key}_{field}"] = tensor
        info[key] = dict(normal_relative=float(error),bytes=sum(packed[f"{key}_{k}"].nbytes for k in params),
                         diagonal_bytes=sum(packed[f"{key}_{k}"].nbytes for k in ("gain","mean","scale","bias")))
    return packed,info


def predict(weights,early,h,e):
    return predict_inputs(weights,early,h,(h,e))


def predict_inputs(weights,early,h,inputs):
    p = {key:weights[f"{early}_{key}"] for key in ("mean","scale","gain","bias","basis","weights")}
    local = p["bias"]
    coords = 0.
    for i,value in enumerate(inputs):
        normalized = (value.float()-p["mean"][i])/p["scale"][i]
        local = local + normalized*p["gain"][i]
        coords = coords + normalized@p["weights"][i]
    return (h.float()+local).to(h.dtype),(h.float()+local+coords@p["basis"].T).to(h.dtype)


def expand(kv,width):
    return [(k.expand(width,-1,-1,-1).contiguous(),v.expand(width,-1,-1,-1).contiguous()) for k,v in kv]


@torch.inference_mode()
def run(args):
    start = perf_counter()
    ref = read(args.reference)
    previous = {(r["corpus"],r["i"]):r for r in ref if r["kind"]=="document"}
    cal = json.loads(args.calibration.read_text())
    if (ref[0]["revision"]!=REV or cal["revision"]!=REV or digest(args.train)!=TRAIN_HASH
            or ref[0]["wiki_test_sha256"]!=digest(args.assets/"test.parquet") or ref[0]["pg19_panel_sha256"]!=digest(args.books)):
        raise ValueError("data/weights changed")
    model,tok = load_model(args.assets/"huginn",args.device)
    training = article_panel(args.train,tok,96,16,62020)
    if [m for m,_ in training]!=cal["documents"][:16]:
        raise ValueError("calibration changed")
    excluded = {r["meta"]["article"] for (name,_),r in previous.items() if name=="wiki_test"}
    excluded.update(m["article"] for m,_ in training)
    wiki = article_panel(args.assets/"test.parquet",tok,128,8,155607,exclude_titles=excluded)
    held = [("wiki_test",i,m,cpu) for i,(m,cpu) in enumerate(wiki)]
    for i,rec in enumerate(json.loads(args.books.read_text())["records"]):
        meta = {k:v for k,v in rec.items() if k!="tokens"}
        if meta!=previous["pg19",i]["meta"]:
            raise ValueError("book identity changed")
        held.append(("pg19",i,{**meta,"panel_offset":704},torch.tensor(rec["tokens"][704:833])))
    if len(held)!=16 or any(len(cpu)!=129 for _,_,_,cpu in held):
        raise ValueError("wrong independent window")
    with args.output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",revision=REV,wiki_revision=ref[0]["wiki_revision"],test_sha256=ref[0]["wiki_test_sha256"],
             pg19_sha256=digest(args.books),train_sha256=TRAIN_HASH,reference_sha256=digest(args.reference),
             calibration_sha256=digest(args.calibration),protocol_sha256=digest(args.protocol),
             train_documents=[m for m,_ in training],torch=str(torch.__version__),transformers=transformers.__version__,
             device=torch.musa.get_device_name())
        rows = []
        for i,(_,cpu) in enumerate(training):
            e,h,freq = initialize(model,cpu,206200+i,args.device)
            row = {"0":h[0].float().cpu().numpy(),"e":e[0].float().cpu().numpy()}
            for depth in range(1,5):
                h = step(model,h,e,freq,depth)
                row[str(depth)] = h[0].float().cpu().numpy()
            rows.append(row)
        arrays,diagnostics = fit(rows)
        del rows
        with args.weights.open("xb") as f:
            np.savez_compressed(f,**arrays)
        with np.load(args.weights,allow_pickle=False) as pack:
            weights = {k:torch.from_numpy(pack[k]).float().to(args.device) for k in pack.files}
        emit(kind="fit",positions=1536,diagnostics=diagnostics,weights_sha256=digest(args.weights),
             weight_file_bytes=args.weights.stat().st_size)
        for corpus,i,meta,cpu in held:
            seed = 155010+i+(400 if corpus=="pg19" else 0)
            e,h0,freq = initialize(model,cpu,seed,args.device)
            states,banks = {0:h0},{}
            for depth in range(1,9):
                with attention_history() as kv:
                    states[depth] = step(model,states[depth-1],e,freq,depth)
                banks[depth] = kv
            with attention_history() as coda_kv:
                full = coda(model,states[7],freq)[0]
            teacher_logits = coda(model,states[8],freq)[0]
            teacher = teacher_logits.log_softmax(-1)
            labels = cpu[1:].to(args.device)
            def record(name,logits):
                emit(kind="arm",corpus=corpus,i=i,arm=name,**scores(logits,teacher,labels))
            for depth in (5,6):
                record(f"native{depth}",coda(model,states[depth],freq)[0])
            record("native7",full)
            record("native8",teacher_logits)
            audits = [] if i==0 else None
            for early in range(3):
                h = states[early]
                diag,pred = predict(weights,early,h,e)
                paths = torch.cat((pred,diag,h,states[early+2]))
                for d in range(early+3,8):
                    with attention_history(expand(banks[d],4),audits):
                        paths = step(model,paths,e.expand_as(paths).contiguous(),freq,d)
                with attention_history(expand(coda_kv,4),audits):
                    logits = coda(model,paths,freq)
                if not torch.equal(logits[3],full):
                    raise ValueError("true entry did not restore native seven across the whole vocabulary")
                for j,name in enumerate(("rank","diag","raw")):
                    record(f"{name}{early}",logits[j])
            emit(kind="document",corpus=corpus,i=i,meta=meta,token_sha256=token_digest(cpu),seed=seed,
                 inputs=cpu.tolist(),attention_audits=audits or [])
        sync(args.device)
        if out.tell()>3*2**20 or args.weights.stat().st_size>4*2**20:
            raise ValueError("evidence or calibrated weights exceed budget")
        emit(kind="complete",positions=sum(len(cpu)-1 for _,_,_,cpu in held),seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("assets","books","train","reference","calibration","protocol","weights","output"):
        p.add_argument(n,type=Path)
    p.add_argument("--device",default="musa")
    run(p.parse_args())
