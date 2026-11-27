"""Fit a single conditional readout on calibration text and price candidate evidence."""

import argparse
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata

from logit_direction import digest, read
from source_additivity import min_cost


MODES = ("ordinary","lexical","swapped","real")


def basic(data):
    lp = data["p4"]
    n,k = lp.shape
    rank = np.broadcast_to(np.eye(k,dtype=np.float32),(n,k,k))
    mass = np.exp(lp).sum(1,keepdims=True)
    gap = data["gap"][:,None]
    rel = lp - lp[:,:1]
    vec = np.stack((lp,rel,np.exp(lp),np.broadcast_to(gap,lp.shape),np.broadcast_to(mass,lp.shape),
                    rel*gap,rel*mass),axis=-1)
    return np.concatenate((rank,vec),axis=-1)


def grouped_logz(lp, delta):
    tail = np.maximum(1 - np.exp(lp).sum(1),1e-12)
    return logsumexp(np.column_stack((lp+delta,np.log(tail))),axis=1)


def fit(features, train, p4, true):
    n,k = p4.shape
    center = features[train].mean((0,1),dtype=np.float64)
    scale = np.maximum(features[train].std((0,1),dtype=np.float64),1e-5)
    x = np.ascontiguousarray((features[train] - center)/scale)
    x = np.column_stack((x.reshape(-1,len(center)),np.ones(train.sum()*k)))
    lp, target = p4[train], np.exp(true[train])
    def objective(beta):
        correction = (x@beta).reshape(lp.shape)
        z = grouped_logz(lp,correction)
        diff = np.exp(lp + correction - z[:,None]) - target
        loss = np.mean(z-(target*correction).sum(1)) + .005*(beta@beta)
        grad = x.T@diff.ravel()/len(lp) + .01*beta
        return loss,grad
    result = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                      options=dict(maxiter=100,ftol=1e-12,gtol=2e-6))
    grad = float(np.max(np.abs(result.jac)))
    if not np.isfinite(result.fun) or grad>.00035:
        raise ValueError(f"uncertain calibration optimum: {result.message}, gradient {grad}")
    beta = result.x
    slope = beta[:-1]/scale
    intercept = beta[-1]-center@slope
    adjusted = (features.reshape(n*k,-1)@slope+intercept).reshape(n,k)
    return adjusted,np.r_[slope,intercept],dict(max_gradient=grad,iterations=result.nit,training_loss=result.fun)


def auc(s, y):
    p = int(y.sum())
    n = len(y)-p
    return float((rankdata(s)[y].sum()-p*(p+1)/2)/(p*n)) if p and n else None


def quality(data, delta):
    lp = data["p4"].astype(np.float64)
    z = grouped_logz(lp,delta)
    tp = np.exp(data["p8"].astype(np.float64))
    kl = data["kl4"] + z - np.sum(tp*delta,axis=1)
    nll = data["nll4"] + z - np.sum(delta*(data["ids"]==data["labels"][:,None]),axis=1)
    scores = np.column_stack((lp+delta,data["outside_lp"]))
    ids = np.column_stack((data["ids"],data["outside"]))
    top = np.where(scores==scores.max(1,keepdims=True),ids,np.iinfo(np.int64).max).min(1)
    return kl,nll,top


def oracle(data):
    lp,tp = (data[k].astype(np.float64) for k in ("p4","p8"))
    tail4,tail8 = [np.maximum(1-np.exp(v).sum(1),1e-12) for v in (lp,tp)]
    return tp-lp+np.log(tail4/tail8)[:,None]


def full_audit(args, records, domain, num, data, dp, predictions):
    source = read(args.full_capture)
    if source[0]["panel_sha256"]!=records[0]["panel_sha256"] or source[-1]["positions"]!=896:
        raise ValueError("independent full-vocabulary archive changed")
    max_error = 0.
    top_errors = 0
    words = 0
    for row in (r for r in source if r["kind"]=="document"):
        path = args.full_scratch/row["file"]
        if digest(path)!=row["file_sha256"]:
            raise ValueError("independent score identity mismatch")
        with np.load(path) as f:
            bits = f["bits"]
        ids = np.flatnonzero((domain==row["corpus"]) & (num==row["i"]))[row["positions"]]
        raw = (bits[:,1:].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        q,p = raw[:,0], raw[:,1]
        p = p-logsumexp(p,axis=1,keepdims=True)
        ti = np.arange(len(ids))[:,None]
        candidates = data["ids"][ids]
        for k in ("real","oracle"):
            approx = q.copy()
            approx[ti,candidates] += predictions[k][ids]
            lp = approx-logsumexp(approx,axis=1,keepdims=True)
            kl = (np.exp(p)*(p-lp)).sum(1)
            max_error = max(max_error,float(np.max(np.abs(dp[k][0][ids]-kl))))
            if k=="real":
                top_errors += int(np.sum(approx.argmax(1)!=dp[k][2][ids]))
        words += len(ids)
    if words!=896 or max_error>2e-5 or top_errors:
        raise ValueError(f"full-vocabulary mismatch at {words} positions: {max_error}, {top_errors}")
    return dict(positions=words,max_kl_error=max_error,real_top_disagreements=top_errors)


def main(args):
    start = perf_counter()
    records = read(args.capture)
    if records[-1]["kind"]!="complete" or records[0]["protocol_sha256"]!=digest(args.protocol):
        raise ValueError("evidence incomplete or changed")
    doclist = [r for r in records if r["kind"]=="document"]
    accumulated = {}
    domain, num, pos = [],[],[]
    for r in doclist:
        path = args.scratch/r["scratch_name"]
        if digest(path)!=r["raw_sha256"]:
            raise ValueError("raw observations changed")
        with np.load(path) as bank:
            for k in bank.files:
                accumulated.setdefault(k,[]).append(bank[k])
        domain.extend([r["domain"]]*r["positions"])
        num.extend([r["i"]]*r["positions"])
        pos.extend(range(r["positions"]))
    data = {k:np.concatenate(v) for k,v in accumulated.items()}
    del accumulated
    domain,num,pos = np.array(domain),np.array(num),np.array(pos)
    train = domain=="train"
    if train.sum()!=2560 or (~train).sum()!=3584:
        raise ValueError("different calibration or test size")
    base = basic(data)
    dp = {f"native{t}":(data[f"kl{t}"],data[f"nll{t}"],data[f"top{t}"]) for t in (4,5,6,8)}
    predictions, params, audits = {},{},{}
    for mode in MODES:
        inputs = [base]
        if mode!="ordinary":
            inputs.append(data["lexical"])
        if mode in ("real","swapped"):
            inputs.append(data[mode])
        features = np.concatenate(inputs,axis=-1)
        delta,params[mode],audits[mode] = fit(features,train,data["p4"].astype(np.float64),data["p8"].astype(np.float64))
        dp[mode] = quality(data,delta)
        predictions[mode] = delta.astype(np.float32)
        del features
    ideal = oracle(data)
    dp["oracle"] = quality(data,ideal)
    predictions["oracle"] = ideal.astype(np.float32)
    old = {(r["corpus"],r["i"],r["arm"]):r["kl"] for r in read(args.ceiling) if r["kind"]=="article"}
    tie_differences, native_differences = [],[]
    for r in doclist:
        if r["domain"]!="train":
            mask = (domain==r["domain"]) & (num==r["i"])
            tie_differences.append(abs(float(dp["oracle"][0][mask].mean())-old[r["domain"],r["i"],"native_oracle8"]))
            native_differences.append(abs(float(dp["native4"][0][mask].mean())-old[r["domain"],r["i"],"native4"]))
    if max(native_differences)>.0001:
        raise ValueError("unmodified native readout differs")
    audit = full_audit(args,records,domain,num,data,dp,predictions)
    costs = json.loads(args.prices.read_text())["prices"]
    core_bytes = (costs["bf16_6"]-costs["bf16_4"])//2
    if costs["bf16_4"]+4*core_bytes != costs["bf16_8"]:
        raise ValueError("native matrix geometry differs across depths")
    width = data["ids"].shape[1]
    d = records[0]["heads"]*records[0]["head_dim"]
    norm_bytes = 2*d
    table = 65536*4*d*2
    packed_rows = (4*width+1)*d*2
    # Both embedding rows and head rows are fetched in the on-demand variant.
    computed_rows = (2*width+1)*d*2
    out = {}
    for tag in ("wiki_test","pg19"):
        mask = domain==tag
        hbytes = float(np.minimum(pos[mask]+1,records[0]["window"]).mean()*2*d*2)
        priced = {f"native{t}":costs["bf16_4"]+(t-4)*core_bytes for t in (4,5,6,8)}
        for mode in MODES:
            extra = 0
            if mode=="lexical":
                extra = width*4*records[0]["heads"]*2
            if mode in ("real","swapped"):
                extra = hbytes+packed_rows
            priced[mode] = priced["native4"] + extra + params[mode].nbytes
        on_demand = priced["native4"] + 4*d*d*2 + computed_rows + norm_bytes + hbytes + params["real"].nbytes
        metrics = {k:dict(kl=float(v[0][mask].mean()), nll=float(v[1][mask].mean()),
                          matches=int((v[2][mask]==data["top8"][mask]).sum())) for k,v in dp.items()}
        native = [(priced[k],metrics[k]["kl"]) for k in ("native4","native5","native6","native8")]
        strong = native+[(priced[k],metrics[k]["kl"]) for k in ("ordinary","lexical","swapped")]
        def same_cost(kl, references):
            return min_cost(kl,sorted(references))
        true_cost = same_cost(metrics["real"]["kl"],strong)
        fixed = mask & (data["gap"]==.125)
        winner = data["ids"][:,0]
        fixed_direction = {}
        for k,delta in predictions.items():
            contrast = delta[:,0]-delta[:,1]
            fixed_direction[k] = dict(auc_stays=auc(contrast[fixed],(data["top8"]==winner)[fixed]),
                first=int((dp[k][2][fixed]==data["top8"][fixed]).sum()),
                fixed_positions=int(fixed.sum()))
        out[tag] = dict(metrics=metrics,costs=priced,on_demand_cost=on_demand,
                        same_kl_vs_native=same_cost(metrics["real"]["kl"],native)/priced["real"],
                        same_kl_vs_controls=true_cost/priced["real"],same_kl_on_demand=true_cost/on_demand,
                        high_precision_oracle_vs_controls=same_cost(metrics["oracle"]["kl"],strong)/priced["real"],
                        paid_history_bytes=hbytes,same_gap=fixed_direction)
    raw = {k:data[k][~train] for k in data if k not in ("real","swapped","lexical")}
    raw.update(domain=domain[~train],document=num[~train],position=pos[~train])
    raw.update({f"delta_{k}":v[~train] for k,v in predictions.items()})
    with args.rows.open("xb") as f:
        np.savez_compressed(f,**raw)
    with args.fit.open("xb") as f:
        np.savez_compressed(f,**params)
    hashes = {k:digest(getattr(args,k)) for k in ("capture","prices","protocol","ceiling","full_capture","rows","fit")}
    print(json.dumps(dict(revision=records[0]["revision"],hashes=hashes,script_sha256=digest(Path(__file__)),
          table_bytes=table,offline_fit=audits,full_audit=audit,old_native_error=max(native_differences),
          different_topk_tie_convention_max_kl=max(tie_differences),domains=out,seconds=perf_counter()-start),
          indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("capture","scratch","prices","ceiling","full_capture","full_scratch","protocol","rows","fit"):
        p.add_argument(arg,type=Path)
    main(p.parse_args())
