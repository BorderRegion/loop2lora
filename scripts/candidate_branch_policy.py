"""Fit candidate-specific recurrent-write histories and measure the value of the accept decision."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from candidate_channel_policy import (AMPLITUDE, base_features, best_challenger, evaluate,
    normalized, policy_rows, train_scorer, validated_threshold)
from logit_direction import digest
from source_additivity import affordable_kl, min_cost


FULL_COST = 800_000
SMALL_COST = 280_000


def threshold_bounds(ids, teacher, challenger, advantage):
    n = len(ids)
    bounds = {}
    for direction in (1,-1):
        diff = direction*advantage
        cut = validated_threshold(challenger,diff,ids,teacher)
        action = np.zeros(n,dtype=int) if cut is None else np.where(diff>=cut,challenger,0)
        bounds["increasing" if direction==1 else "decreasing"] = int((ids[np.arange(n),action]==teacher).sum())
    bounds["per_position"] = int(((ids[:,0]==teacher) | (ids[np.arange(n),challenger]==teacher)).sum())
    return bounds


def signals(fields):
    x = fields["aligned"].astype(np.float64)
    prev = fields["shifted"].astype(np.float64)
    n,k,t,b = x.shape
    rng = np.random.default_rng(189001)
    order = rng.random((n,t)).argsort(axis=1)
    shuffled = np.take_along_axis(x,order[:,None,:,None],axis=2)
    offset = rng.integers(1,k,n)
    alternative = (np.arange(k)[None,:] + offset[:,None]) % k
    if not np.allclose(shuffled.mean(axis=2),x.mean(axis=2),atol=1e-12,rtol=0):
        raise ValueError("Time permutation changed a branch average")
    x = x.reshape(n,k,t*b)
    return dict(score=x[:,:,:0],linear=x,mean=x.reshape(n,k,t,b).mean(axis=2),last=x[:,:,-b:],
        aligned=x,time=shuffled.reshape(n,k,t*b),previous=prev.reshape(n,k,t*b),
        candidate=x[np.arange(n)[:,None],alternative])


def measured_cost(arm, fit):
    if fit["threshold"] is None or arm in ("score","linear"):
        return 0
    return SMALL_COST if arm in ("mean","last") else FULL_COST


def price(panel,domain,quant,scaling,dense,channel,fits):
    n = panel["positions"]
    base = quant["prices"]["merged_q4_phase"]
    native = [(quant["prices"][name],1-v["matches"]/n)
              for name,v in quant["domains"][domain]["metrics"].items()
              if name in quant["prices"] and "oracle" not in name and not name.startswith("ideal")]
    for a in ("lens","last","temporal"):
        spec = scaling["domains"][domain]["metrics"][a+"_global_hidden"]
        native.append((dense["active_price"][a],1-spec["matches"]/n))
    for v in channel["domains"][domain]["matched"]["policies"].values():
        native.append((v["price"],1-v["matches"]/n))
    prices = {a:base+measured_cost(a,f) for a,f in fits.items()}
    modes = panel["policies"]
    fixed = sorted(native+[(prices[a],1-s["matches"]/n) for a,s in modes.items() if a!="aligned"])
    for a,s in modes.items():
        s["price"] = prices[a]
        s["ratio"] = min_cost(1-s["matches"]/n,fixed)/prices[a]
        threshold = max(s["threshold_bounds"][k] for k in ("increasing","decreasing"))
        s["oracle_threshold_ratio"] = min_cost(1-threshold/n,fixed)/(base+FULL_COST)
        s["oracle_veto_ratio"] = min_cost(1-s["oracle_veto_matches"]/n,fixed)/(base+FULL_COST)
    target = n*(1-affordable_kl(1.15*(base+FULL_COST),fixed))
    panel.update(required_matches=int(np.ceil(target-1e-10)),
                 threshold_fractional_matches=target,full_action_price=base+FULL_COST)


def analyze(rows, mask):
    main = evaluate(rows,mask)
    ids, teacher = rows["ids"][mask],rows["teacher"][mask]
    rank2 = np.where(rows["possible"][mask,1],1,0)
    margin = rows["scores"][mask,1]-rows["scores"][mask,0]
    main["runner_up"] = threshold_bounds(ids,teacher,rank2,margin)
    for arm,stats in main["policies"].items():
        stats["threshold_bounds"] = threshold_bounds(ids,teacher,rows[arm+"__best_challenger"][mask],
                                                     rows[arm+"__advantage"][mask])
    return main


def main(args):
    start = perf_counter()
    cap,quant,dense,scaling,channel = [json.loads(p.read_text()) for p in (
        args.capture,args.quant,args.dense,args.scaling,args.channel)]
    if (cap["hashes"][str(args.fields)]!=digest(args.fields) or cap["hashes"][str(args.protocol)]!=digest(args.protocol)
            or channel["hashes"][str(args.reference)]!=digest(args.reference)):
        raise ValueError("Branch capture or frontier identity changed")
    with np.load(args.fields,allow_pickle=False) as raw:
        fields = dict(raw)
    torch.set_num_threads(8)
    fit,valid = fields["domain"]=="fit",fields["domain"]=="validation"
    test = ~(fit|valid)
    ids,teacher,scores = fields["ids"],fields["teacher"],fields["scores"].astype(np.float64)
    possible = (scores+AMPLITUDE>scores[:,:1]) | ((scores+AMPLITUDE==scores[:,:1]) & (ids<=ids[:,:1]))
    true_actions = possible & (ids==teacher[:,None])
    train = torch.from_numpy(fit & true_actions.any(axis=1))
    label = torch.from_numpy(true_actions.argmax(axis=1))
    gaps = torch.from_numpy(scores-scores[:,:1])
    base,base_scale = normalized(base_features(scores),fit)
    rows = {k:v[test] for k,v in fields.items() if k not in ("aligned","shifted","p","q")}
    rows["possible"] = possible[test]
    fits,weights = {},dict(base_scale=base_scale)
    for arm,raw in signals(fields).items():
        x,scale = normalized(raw,fit)
        evidence,theta,record = train_scorer(base,x,gaps,torch.from_numpy(possible),label,train,
                                             arm not in ("score","linear"))
        alt,diff = best_challenger(evidence,possible)
        cut = validated_threshold(alt[valid],diff[valid],ids[valid],teacher[valid])
        action = np.zeros(len(ids),dtype=int) if cut is None else np.where(diff>=cut,alt,0)
        result = policy_rows(fields,action,alt,diff)
        rows.update({arm+"__"+k:v[test] for k,v in result.items()})
        record.update(threshold=cut,validation_matches=int((result["top"][valid]==teacher[valid]).sum()),
                      training_matches=int((result["top"][fit]==teacher[fit]).sum()))
        fits[arm] = record
        weights[arm+"_scale"],weights[arm+"_theta"] = scale,theta
    ref = np.load(args.reference,allow_pickle=False)
    lookup = {(d,int(i),int(t)):j for j,(d,i,t) in
              enumerate(zip(rows["domain"],rows["document"],rows["position"],strict=True))}
    index = [lookup[d,int(i),int(t)] for d,i,t in zip(ref["domain"],ref["document"],ref["position"],strict=True)]
    matched = {k:v[index] for k,v in rows.items()}
    if (not np.array_equal(matched["teacher"],ref["teacher_top"])
            or not np.array_equal(matched["ids"][:,0],ref["merged_q4_phase__top"])):
        raise ValueError("Physical on-card shallow/deep reference differs")
    reports = {}
    for d in ("wiki_test","pg19"):
        full = analyze(rows,rows["domain"]==d)
        panel = analyze(matched,matched["domain"]==d)
        price(panel,d,quant,scaling,dense,channel,fits)
        docs = {int(i):evaluate(rows,(rows["domain"]==d)&(rows["document"]==i))
                for i in np.unique(rows["document"][rows["domain"]==d])}
        reports[d] = dict(all_held=full,matched=panel,documents=docs)
    for file,data in ((args.rows,rows),(args.weights,weights)):
        with file.open("xb") as f:
            np.savez_compressed(f,**data)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak>4*2**30 or args.rows.stat().st_size+args.weights.stat().st_size>5*2**20:
        raise MemoryError("Registered fit cap exceeded")
    paths = (args.fields,args.capture,args.quant,args.reference,args.dense,args.scaling,args.channel,
             args.protocol,args.rows,args.weights,Path(__file__),Path(__file__).with_name("candidate_channel_policy.py"))
    print(json.dumps(dict(revision=cap["revision"],wiki_revision=cap["wiki_revision"],domains=reports,
        fits=fits,reachable_train=int(train.sum()),validation_base=int((ids[valid,0]==teacher[valid]).sum()),
        seconds=perf_counter()-start,peak_bytes=peak,hashes={str(p):digest(p) for p in paths}),
        indent=2,allow_nan=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","fields","quant","reference","dense","scaling","channel","protocol","rows","weights"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
