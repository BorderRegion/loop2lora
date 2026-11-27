"""Recompute physical refinement prices and compare to same-corpus static and dynamic baselines."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from coda_margin_dynamics import metrics
from completion_frontier import baseline_curve
from logit_direction import digest,read
from source_additivity import affordable_kl,min_cost


DOMAINS=("wiki_test","pg19")
METHODS=("event","magnitude","anchor","cyclic","burst")


def part(name):
    method,d=name.split("_")
    for m in METHODS:
        if method.startswith(m):
            return m,int(method[len(m):])/100,int(d)
    return method,0.,int(d)


def audit_packing(layers):
    for v in layers:
        sample=v["sample"]
        m,n=sample["shape"]
        def unpack(key):
            plane=bytes.fromhex(sample[key])
            return np.array([(b>>(2*j))&3 for b in plane for j in range(4)],dtype=np.uint8)
        hi=unpack("high_hex").reshape(m,n)
        lo=unpack("low_hex").reshape(n,m).T
        raw=(hi<<2)|lo
        if sha256(raw.tobytes()).hexdigest()!=sample["sha256"]:
            raise ValueError("stored high/low planes fail independent code hash")
        paid=m*n//4+len(sample["selected"])*m//4
        if paid!=sample["bytes_read"]:
            raise ValueError("stored bytes do not represent selected columns")


def common(stats,prices,menu,target):
    def quality(n):
        return np.array([v for d in DOMAINS for v in (stats[d][n]["kl"],stats[d][n]["nll"],
                                                    1-stats[d][n]["matches"]/256)])
    excess=np.stack([quality(n)-quality(target) for n in menu],axis=1)
    res=linprog([prices[n]/1e9 for n in menu],A_ub=excess,b_ub=np.zeros(6),
                A_eq=np.ones((1,len(menu))),b_eq=[1],bounds=(0,1),method="highs")
    if not res.success:
        if res.status==2:
            return dict(feasible=False)
        raise ValueError(res.message)
    if np.max(excess@res.x)>1e-7:
        raise ValueError("mismatched shared quality constraint")
    return dict(feasible=True,ratio=float(res.fun*1e9/prices[target]),weights={
        n:float(w) for n,w in zip(menu,res.x) if w>1e-8})


def run(args):
    raw,ref=read(args.raw),read(args.reference)
    old=json.loads(args.baseline.read_text())
    docs=[r for r in raw if r["kind"]=="document"]
    held=[r for r in ref if r["kind"]=="document" and r["corpus"]!="train" and r["i"]>=4]
    setup=raw[0]
    if (raw[-1]["kind"]!="complete" or len(docs)!=8 or setup["reference_sha256"]!=digest(args.reference)
            or setup["script_sha256"]!=digest(args.capture) or setup["protocol_sha256"]!=digest(args.protocol)
            or setup["revision"]!=old["revision"] or any(r["token_sha256"]!=p["token_sha256"] for r,p in zip(docs,held,strict=True))):
        raise ValueError("capture or disjoint evaluation set changed")
    layers=setup["layers"]
    audit_packing(layers)
    count=sum(v["m"]*v["n"] for v in layers)
    scale=2*sum(v["groups"] for v in layers)
    norms=2*sum(v["n"] for v in layers)
    state=norms+4*sum(v["m"] for v in layers)
    boundary=old["fixed_boundary_bytes"]
    adapter=setup["adapter_bytes"]
    def scan(b):
        return adapter+scale+count*b/8
    names=list(docs[0]["metrics"])
    fixed=[n for n in names if part(n)[0] not in METHODS]
    ordinary_plus_control=[n for n in names if part(n)[0]!="event"]
    paid=[n for n in names if part(n)[0] in METHODS]
    physical,prices={},{}
    for n in names:
        m,f,d=part(n)
        overhead=0
        scale_again=0
        if m=="bf16":
            total=boundary+d*(adapter+2*count)
        elif m in ("q2","q3","q4","coarse"):
            bits=int(m[1:]) if m[0]=="q" else 2
            total=boundary+d*scan(bits)
        elif m=="burst":
            full=1+(d-1)//int(1/f)
            total=boundary+full*scan(4)+(d-full)*scan(2)
        else:
            read_norms=norms if m in ("event","anchor","magnitude") else 0
            total=boundary+scan(4)+(d-1)*(scan(2)+count*f/4+read_norms)
            overhead=int((d-1)*count*f/4)
            scale_again=int((d-1)*scale)
        prices[n]=int(total)
        physical[n]=dict(fused=int(total),separate_extra_high_bits=overhead,separate_extra_scale_max=scale_again)
    for n in ("q3_12","q4_16","bf16_32"):
        if prices[n]!=old["prices"][n]:
            raise ValueError("ordinary physical inventory disagrees with archived costs")
    stats,rates,coverage={}, {}, {}
    for dom in DOMAINS:
        rows=[r for r in docs if r["corpus"]==dom]
        truth=np.concatenate([r["metrics"]["bf16_32"]["chosen"] for r in rows])
        stats[dom]={}
        for n in names:
            vec={k:np.concatenate([r["metrics"][n][k] for r in rows]) for k in ("kl","nll","chosen")}
            stats[dom][n]=metrics(vec,truth)
        curves={}
        for tag,menu in (("static",fixed),("with_controls",ordinary_plus_control)):
            curves[tag]=baseline_curve({n:stats[dom][n]["kl"] for n in menu},{n:prices[n]/1e9 for n in menu})
        rates[dom]={}
        for n in paid:
            rate={tag:min_cost(stats[dom][n]["kl"],curve)*1e9/prices[n] for tag,curve in curves.items()}
            rate["kl_needed"]=affordable_kl(1.15*prices[n]/1e9,curves["static"])
            rates[dom][n]=rate
        audited=next(r["checks"] for r in rows if r["checks"])
        coverage[dom]={}
        for tag,table in audited.items():
            coverage[dom][tag]={}
            for d in ("12","16"):
                vals=[a[d] for a in table.values()]
                coverage[dom][tag][d]=dict(mean_covered=float(np.mean([a["covered"] for a in vals])),
                                          max_residual=max(a["relative_residual"] for a in vals),
                                          max_output=max(a["relative_output"] for a in vals),
                                          by_type={key:float(np.mean([a[d]["covered"] for name,a in table.items()
                                                                     if name.split("_",1)[1]==key])) for key in
                                                   ("qkv","attention_output","gate_value","mlp_output")})
    matched={n:common(stats,prices,fixed,n) for n in paid}
    others={n:common(stats,prices,ordinary_plus_control,n) for n in paid if part(n)[0]=="event"}
    return dict(revision=setup["revision"],wiki_revision=setup["wiki_revision"],
                hashes={k:digest(getattr(args,k)) for k in ("raw","reference","baseline","protocol","capture")},
                seconds=raw[-1]["seconds"],prepare_seconds=setup["prepare_seconds"],weight_count=count,
                persistent_fourbit_code_and_scale_bytes=int(count/2+scale),norm_metadata_bytes=norms,
                temporal_state_bytes_per_live_token=state,fixed_boundary_bytes=boundary,
                prices=prices,split_read_penalty=physical,domains=stats,equal_kl=rates,
                common_six_static=matched,common_six_with_controls=others,coverage=coverage)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("raw","reference","baseline","protocol","capture"):
        p.add_argument(f,type=Path)
    print(json.dumps(run(p.parse_args()),separators=(",",":"),allow_nan=False))
