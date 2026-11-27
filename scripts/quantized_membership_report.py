"""Measure and price signed lookahead, binary likelihood corrections, and ordinary quantized endpoints."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from binary_vocabulary_fold import group_stats, output
from logit_direction import digest, read
from source_additivity import min_cost
from sparse_score_bound import from_bits, logprob


SOURCES=("q4_6","q4_8","anchor_6","anchor_8","absolute_6","absolute_8")


def vocab_rows(docs,scratch,teacher_dir):
    for doc in docs:
        base_path=scratch/doc["file"]
        true_path=teacher_dir/doc["teacher_file"]
        if digest(base_path)!=doc["sha256"] or digest(true_path)!=doc["teacher_sha256"]:
            raise ValueError("raw logit file changed")
        with np.load(base_path,allow_pickle=False) as f:
            raw={k:f[k] for k in f.files}
        with np.load(true_path,allow_pickle=False) as f:
            teacher=f["bits"][:,2]
        for t in range(len(teacher)):
            yield (doc["domain"],doc["i"],doc["positions"][t]),from_bits(raw["q4_4"][t]),from_bits(teacher[t]),raw,t


def cut(values,inverse,P,Q):
    if len(values)==1:
        return np.zeros(len(inverse),dtype=bool),0.
    pl,ql=P.cumsum()[:-1],Q.cumsum()[:-1]
    pr,qr=P[::-1].cumsum()[-2::-1],Q[::-1].cumsum()[-2::-1]
    gain=ql*np.log(ql/pl)+qr*np.log(qr/pr)
    j=int(gain.argmax())
    return inverse<=j,float(gain[j])


def corpus_fit(rows):
    def binary_loss(a):
        delta=a*changes
        return float(np.mean(np.logaddexp(lin+delta,lout)-true_mass*delta))
    changes=np.array([r["delta"] for r in rows])
    lin,lout,true_mass=(np.array([r["mask"][k] for r in rows]) for k in ("log_in","log_out","q_in"))
    def full_loss(a):
        return float(np.mean([logsumexp(lp+a*v)-a*mean for lp,v,mean in histograms]))
    histograms=[r["hist"] for r in rows]
    def solve(f):
        s=minimize_scalar(f,bounds=(-8.,8.),method="bounded",options={"xatol":1e-8})
        if not s.success:
            raise ValueError("one-dimensional calibration failed")
        return float(min((0.,1.,s.x,-8.,8.),key=f))
    return solve(binary_loss),solve(full_loss)


def raw_metrics(lp,lq,q,label):
    return dict(kl=float(q@(lq-lp)),nll=float(-lp[label]),top=int(lp.argmax()))


def summarize(rows,domain,teacher_top):
    mask=rows["domain"]==domain
    return {a.split("__")[0]:dict(kl=float(rows[a][mask].mean(dtype=np.float64)),
                nll=float(rows[a.replace("__kl","__nll")][mask].mean(dtype=np.float64)),
                matches=int((rows[a.replace("__kl","__top")][mask]==teacher_top[mask]).sum()))
            for a in rows if a.endswith("__kl")}


def at_budget(budget,names,costs,stats):
    triples=[(costs[a],stats[a]["kl"],stats[a]["nll"]) for a in names]
    fits=[(kl,nll) for c,kl,nll in triples if c<=budget]
    for ca,ka,na in triples:
        for cb,kb,nb in triples:
            if ca<budget<cb:
                t=(budget-ca)/(cb-ca)
                fits.append((ka+t*(kb-ka),na+t*(nb-na)))
    return min(fits)


def prices(setup,old,metrics):
    layers=setup["layers"]
    weights=sum(m["shape"][0]*m["shape"][1] for m in layers)
    scale=2*sum(m["groups"] for m in layers)
    anchor_bytes=2*sum(sum(m["shape"]) for m in layers)
    scans={b:weights*b//8+scale+setup["adapter_bytes"] for b in (1,2,3,4)}
    prefix=old["fixed_boundary_bytes"]
    price={}
    for arm in (k.split("__")[0] for k in metrics if k.endswith("__kl")):
        if arm.startswith("q"):
            name,depth=arm.split("_")
            price[arm]=prefix+int(depth)*scans[int(name[1:])]
            hist=old["prices"].get(arm)
            if hist is not None and price[arm]!=hist:
                raise ValueError("quantized matrix ledger differs")
        elif arm.startswith("merged"):
            price[arm]=prefix+4*scans[4]
        else:
            label,end=arm.split("_")
            steps=int(end)-4
            price[arm]=prefix+4*scans[4]+steps*scans[1]+(1+steps)*anchor_bytes*(label=="anchor")
    return price,dict(weights=weights,group_scale_bytes=scale,scans=scans,anchor_bytes=anchor_bytes,
                      additional_persistent_sign_bank=scans[1]-setup["adapter_bytes"],
                      kv_bytes_per_history_token_per_extra_loop=setup["core"]*setup["kv_heads"]*setup["head_dim"]*4,
                      kv_bytes_per_history_token_for_second_coda=setup["coda"]*setup["kv_heads"]*setup["head_dim"]*4)


def main(args):
    start=perf_counter()
    cap=read(args.capture)
    metrics=np.load(args.metrics,allow_pickle=False)
    earlier=np.load(args.previous_rows,allow_pickle=False)
    old=json.loads(args.base_prices.read_text())
    p180=json.loads(args.schedules.read_text())
    if (cap[-1]["positions"]!=896 or cap[-1]["metrics_sha256"]!=digest(args.metrics)
            or cap[0]["hashes"].get(str(args.protocol))!=digest(args.protocol)
            or p180["hashes"].get(str(args.previous_rows))!=digest(args.previous_rows)):
        raise ValueError("source capture or schedule changed")
    costs,layout=prices(cap[0],old,metrics)
    costs.update(p180["prices"])
    source_keys=[(str(d),int(i),int(t)) for d,i,t in zip(earlier["domain"],earlier["document"],earlier["position"],strict=True)]
    lookup={v:i for i,v in enumerate(source_keys)}
    labels=metrics["target"]
    true_tops=metrics["teacher_top"]
    base4=[]
    indices=[]
    cases={s:[] for s in SOURCES+("ideal",)}
    outputs={}
    def append(name,entry):
        outputs.setdefault(name,[]).append(entry)
    max_err=0.
    docs=cap[1:-1]
    for j,(key,r4,r8,raw,t) in enumerate(vocab_rows(docs,args.scratch,args.teachers)):
        idx=lookup[key]
        indices.append(idx)
        if (key!=(metrics["domain"][j],metrics["document"][j],metrics["position"][j])
                or labels[j]!=earlier["target"][idx] or true_tops[j]!=int(r8.argmax())):
            raise ValueError("unaligned selected positions")
        l4,l8=logprob(r4),logprob(r8)
        p,q=np.exp(l4),np.exp(l8)
        base=raw_metrics(l4,l8,q,labels[j])
        base4.append(base)
        max_err=max(max_err,abs(metrics["q4_4__kl"][j]-base["kl"]))
        for name in cases:
            real=name=="ideal"
            endpoint=r8 if real else from_bits(raw[name][t])
            s=q if real else np.exp(logprob(endpoint))
            d=endpoint-r4
            values,ids=np.unique(d,return_inverse=True)
            P=np.bincount(ids,weights=p)
            Q=np.bincount(ids,weights=q)
            B=Q if real else np.bincount(ids,weights=s)
            mask,gain=cut(values,ids,P,Q)
            st=group_stats(mask,l4,p,q,labels[j])
            result=output(base,st,st["oracle_delta"])
            if abs(result["kl"]-base["kl"]+gain)>2e-9:
                raise ValueError("binary KL identity failed")
            append(name+"_oracle",result)
            if real:
                cases[name].append(st)
                continue
            obs,_=cut(values,ids,P,B)
            actual=group_stats(obs,l4,p,q,labels[j])
            shadow=group_stats(obs,l4,p,s,labels[j])
            delta=shadow["oracle_delta"]
            cases[name].append(dict(mask=actual,delta=delta,hist=(np.log(P),values,float(Q@values))))
            append(name+"_self",output(base,actual,delta))
            append(name+"_self_oracle",output(base,actual,actual["oracle_delta"]))
    indices=np.array(indices)
    domains=metrics["domain"]
    names=("wiki_test","pg19")
    trained={}
    for d,other in (names,names[::-1]):
        held=np.flatnonzero(domains==other)
        trained[d]={n:corpus_fit([cases[n][j] for j in held]) for n in SOURCES}
        fit_stats=[cases["ideal"][j] for j in held]
        def loss(delta):
            return float(np.mean([np.logaddexp(s["log_in"]+delta,s["log_out"])-delta*s["q_in"] for s in fit_stats]))
        opt=minimize_scalar(loss,bounds=(-16,0),method="bounded",options={"xatol":1e-8})
        if not opt.success:
            raise ValueError("common ideal magnitude failed")
        trained[d]["ideal"]=float(opt.x)
    for j,(key,r4,r8,raw,t) in enumerate(vocab_rows(docs,args.scratch,args.teachers)):
        fit=trained[key[0]]
        base=base4[j]
        l8=logprob(r8)
        q=np.exp(l8)
        append("ideal_constant",output(base,cases["ideal"][j],fit["ideal"]))
        for n in SOURCES:
            b,a=fit[n]
            state=cases[n][j]
            append(n+"_binary",output(base,state["mask"],b*state["delta"]))
            z=from_bits(raw[n][t])
            append(n+"_smooth",raw_metrics(logprob(r4+a*(z-r4)),l8,q,labels[j]))
            check=raw_metrics(logprob(z),l8,q,labels[j])
            max_err=max(max_err,abs(check["kl"]-metrics[n+"__kl"][j]),abs(check["nll"]-metrics[n+"__nll"][j]))
            if check["top"]!=metrics[n+"__top"][j]:
                raise ValueError("direct full-vocabulary output mismatch")
    if max_err>2e-5:
        raise ValueError("independent BF16 reference differs")
    rows={k:metrics[k] for k in ("domain","document","position","target","teacher_top")}
    for a,results in outputs.items():
        for k in ("kl","nll","top"):
            rows[f"{a}__{k}"]=np.array([v[k] for v in results],dtype=np.int32 if k=="top" else np.float64)
    with args.rows.open("xb") as f:
        np.savez_compressed(f,**rows)
    for a in outputs:
        if a.startswith("ideal"):
            costs[a]=costs["q4_4"]
        else:
            source=next(s for s in SOURCES if a.startswith(s+"_"))
            costs[a]=costs[source]+3*65536*4
    coda=json.loads(args.coda_price.read_text())["matrix_budget"]["coda_and_head_bytes"]
    bf_oracle=json.loads(args.old_oracle.read_text())
    bf_fixed=json.loads(args.old_fixed.read_text())
    prior_rows={k:earlier[k][indices] for k in earlier.files if "__" in k or k=="domain"}
    report={}
    for d in names:
        stats=summarize(metrics,d,true_tops)|summarize(prior_rows,d,true_tops)|summarize(rows,d,true_tops)
        ordinary=[a for a in stats if a in p180["prices"] or a.startswith("merged_q4_")
                  or (a.startswith("q") and a.count("_")==1)]
        raw=ordinary+[a for a in SOURCES if a not in ordinary]
        rich=raw+[n+"_smooth" for n in SOURCES]
        def menu(n):
            if n=="q4_4" or n.startswith("ideal") or n in SOURCES:
                return ordinary
            return raw if n.endswith("_smooth") else rich
        def matched(kl,items):
            return min_cost(kl,sorted((costs[a],stats[a]["kl"]) for a in items))
        ratios={}
        for n in list(outputs)+list(SOURCES):
            price=costs[n]
            ctrl=menu(n)
            q=stats[n]["kl"]
            per=matched(q,ctrl)
            k,nll=at_budget(price,ctrl,costs,stats)
            ratios[n]=dict(vs_ordinary=matched(q,ordinary)/price,vs_controls=per/price,
                           separate_readout_ratio=per/(price+coda) if n in outputs and not n.startswith("ideal") else None,
                           nll_of_best_kl_at_cost=nll,kl_of_control_at_cost=k,
                           nll_gate=stats[n]["nll"]<=nll,pass_gate=per/price>=1.15 and stats[n]["nll"]<=nll,
                           extra_bytes_for_1_15=per/1.15-price)
        old_ideal=bf_oracle["domains"][d]["scores"]["likelihood"]["kl"]
        old_constant=bf_fixed["domains"][d]["kl_at_common_delta"]
        report[d]=dict(positions=int((domains==d).sum()),metrics=stats,frontier=ratios,
                       bf16_earlier_oracle_with_quantized_controls=matched(old_ideal,ordinary)/costs["native4"],
                       bf16_earlier_constant_with_quantized_controls=matched(old_constant,ordinary)/costs["native4"])
    print(json.dumps(dict(revision=cap[0]["revision"],wiki_revision=cap[0]["wiki_revision"],domains=report,
                          fitted_on_other_domain=trained,prices=costs,layout=layout,coda_bytes=coda,
                          max_reference_error=float(max_err),seconds=perf_counter()-start,
                          peak=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          hashes={str(p):digest(p) for p in (args.capture,args.metrics,args.previous_rows,args.schedules,
                                args.base_prices,args.coda_price,args.old_oracle,args.old_fixed,args.protocol,args.rows,Path(__file__))}),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","metrics","scratch","teachers","previous_rows","schedules","base_prices",
                 "coda_price","old_oracle","old_fixed","protocol","rows"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
