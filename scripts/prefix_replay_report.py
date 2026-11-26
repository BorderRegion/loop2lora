"""Compare committed outputs, native mixtures and hindsight frontiers for shared deep-history reads."""

import argparse
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path

import numpy as np

from logit_direction import digest, read
from matched_response_cost import optimize
from replay_frontier import check_short_prefix, envelope, prefix_optima, prefix_path


N = 64
POSITION = np.arange(N)
GROUP_MASKS = range(256)
NATIVES = ("native5","native6","native7","native8")


def row_mask(positions):
    return sum(1 << int(t) for t in positions)


def members(mask, endpoints=False):
    return [t for t in range(N) if mask & (1 << (t//8)) and (not endpoints or t%8==7)]


def quantities(row, teacher):
    chosen = np.asarray(row["chosen"])
    return np.column_stack((row["kl"],row["nll"],chosen!=teacher,chosen))


def fill_quota(scores, selected, t, width):
    remaining = width - t%width
    if selected and selected[-1]//width==t//width:
        return
    past = scores[max(0,t-32):t]
    if remaining==1 or not past or scores[t]>=np.quantile(past,1-1/remaining):
        selected.append(t)


def online_routes(doc):
    w = np.asarray(doc["shallow_attention"])
    move = np.asarray(doc["movement"])
    if np.max(np.abs(w.sum(1)-1))>2e-5 or np.count_nonzero(np.triu(w,1)):
        raise ValueError("shallow attention weights or causality")
    group_scores, group_events = [], []
    for g in range(8):
        t = 8*g+7
        group_scores.append(float(w[t,8*g:t+1] @ move[8*g:t+1]))
        fill_quota(group_scores,group_events,g,4)
    scores, events = [], []
    for t in range(N):
        start = events[-1]+1 if events else 0
        scores.append(float(w[t,start:t+1] @ move[start:t+1]))
        fill_quota(scores,events,t,4)
    if len(group_events)!=2 or len(events)!=16:
        raise ValueError("online budgets changed")
    return row_mask(group_events), events


def hybrid_curve(groups):
    modes = (np.arange(3**8)[:,None] // (3**np.arange(8))) % 3
    counts = ((modes==1) + 8*(modes==2)).sum(1)
    total = np.zeros(len(modes))
    prior = np.zeros(len(modes),dtype=int)
    for g in range(8):
        selected = prior + (1<<g)*(modes[:,g]!=0)
        for t in range(8*g,8*g+8):
            available = np.where((modes[:,g]==2)|(t%8==7),selected,prior)
            total += groups[available,t,0]
        prior = selected
    exact = np.full(N+1,np.inf)
    np.minimum.at(exact,counts,total/N)
    # Some exact costs cannot be spent by a ternary action; unused reads can be discarded.
    return np.minimum.accumulate(exact)


def evaluate_document(rows, doc, prior_doc, native):
    teacher = np.array(native["native8"]["chosen"])
    scores = {name:quantities(x,teacher) for name,x in native.items()}
    static = {int(r["mask"],16):quantities(r,teacher) for r in rows if r["kind"]=="static"}
    groups = np.stack([static[row_mask(members(m))] for m in GROUP_MASKS])
    prefixes = np.stack([static[(1<<n)-1] for n in range(N+1)])
    available = (1<<((POSITION+1)//8))-1
    burst = np.stack([groups[m & available,POSITION] for m in GROUP_MASKS])
    count = np.array([m.bit_count() for m in GROUP_MASKS])
    direct = 0.
    for m in range(1,256):
        g = m.bit_length()-1
        if g:
            direct = max(direct,float(np.max(np.abs(groups[m,:8*g]-groups[m^(1<<g),:8*g]))))
    for n in range(1,N+1):
        direct = max(direct,float(np.max(np.abs(prefixes[n,:n]-prefixes[-1,:n]))))
    endpoint = {name:dict(max_abs_kl_nll=float(np.max(np.abs(raw[:,:2]-scores[name][:,:2]))),
                          different_choices=int(np.sum(raw[:,3]!=scores[name][:,3])))
                for name,raw in (("native5",groups[0]),("native7",groups[-1]))}
    if direct>1e-6 or max(v["max_abs_kl_nll"] for v in endpoint.values())>.01:
        raise ValueError(f"static endpoint or prefix inconsistency {direct} {endpoint}")
    ordinary_prefix = np.broadcast_to(scores["native5"],prefixes.shape).copy()
    ordinary_prefix[POSITION+1,POSITION] = scores["native7"]
    sync_loss, sync_choices = prefix_optima(ordinary_prefix)
    prefix_loss, prefix_choices = prefix_optima(prefixes)
    ranked = np.sort(scores["native5"][:,0]-scores["native7"][:,0])[::-1]
    sorted_loss = scores["native5"][:,0].mean()-np.r_[0.,np.cumsum(ranked)]/N
    if np.max(np.abs(sorted_loss-sync_loss))>1e-10:
        raise ValueError("ordinary synchronization does not reproduce exact ranking")
    paths = {name:(arr,0) for name,arr in scores.items()}
    online_groups, events = online_routes(doc)
    for name,active in [("online4",events)]+[(f"period{n}",list(range(n-1,N,n))) for n in (2,4,8)]:
        paths["prefix_"+name] = prefix_path(prefixes,active),len(active)
        paths["sync_"+name] = prefix_path(ordinary_prefix,active),len(active)
    curves = {"prefix":prefix_loss,"ordinary_sync":sync_loss,"group_hybrid":hybrid_curve(groups)}
    pairs = np.flatnonzero(count==2)
    index = {name:int(pairs[np.argmin(x[pairs,:,0].mean(1))]) for name,x in (("best_burst",burst),("best_early",groups))}
    index.update(online=online_groups, **{f"phase{p}":(1<<p)|(1<<(p+4)) for p in range(4)})
    single = np.asarray(prior_doc["single_gain"])
    effects = {}
    for tag,mask in index.items():
        locations = members(mask)
        ends = members(mask,True)
        ordinary = prefix_path(ordinary_prefix,ends)
        for label,result,cost in (("early",groups[mask],16),("burst",burst[mask],2),
                                  ("end",static[row_mask(ends)],2),("sync",ordinary,2)):
            paths["group_"+tag+"_"+label] = result,cost
        solo = float(single[locations].sum()/N)
        base = groups[0,:,0].mean()
        group_solo = sum(base - groups[1<<(t//8),:,0].mean() for t in ends)
        joint = base - groups[mask,:,0].mean()
        effects[tag] = dict(mask=mask, single_gain=solo, within_groups=float(group_solo-solo),
                            between_groups=float(joint-group_solo), early_joint=float(joint),
                            lost_before_close=float(burst[mask,:,0].mean()-groups[mask,:,0].mean()))
    curves["group_burst"] = np.array([burst[count==k,:,0].mean(1).min() for k in range(9)])
    curves["group_early"] = np.array([groups[count==k,:,0].mean(1).min() for k in range(9)])
    literal = {}
    for row in rows:
        if row["kind"]=="literal":
            actual = quantities(row,teacher)
            ev = row["events"]
            theory = (prefix_path(prefixes,ev) if row["mode"]=="prefix"
                      else burst[row_mask([n//8 for n in ev])])
            delta = actual-theory
            literal[row["mode"]] = dict(events=ev, mean_signed_kl=float(delta[:,0].mean()),
                mean_abs_kl=float(np.abs(delta[:,0]).mean()), max_abs_kl=float(np.abs(delta[:,0]).max()),
                max_abs_nll=float(np.abs(delta[:,1]).max()), same_choice=int((delta[:,3]==0).sum()))
    audit = dict(static_prior_max=direct, endpoints=endpoint, literal=literal,
                 ten_position_brute_max=check_short_prefix(prefixes))
    witnesses = dict(prefix=prefix_choices,ordinary_sync=sync_choices)
    return paths, curves, effects, audit, witnesses


def report(raw, previous, costs, protocol):
    with gzip.open(raw,"rt",encoding="utf-8") as f:
        data = list(map(json.loads,f))
    prior = read(previous)
    s = json.loads(costs.read_text())
    if (data[0]["previous_sha256"]!=digest(previous) or s["sources_sha256"]!=digest(previous)
            or data[0]["protocol_sha256"]!=digest(protocol) or data[-1].get("positions")!=512):
        raise ValueError("incomplete or mismatched runs")
    prices = s["native_matrix_bytes"].copy()
    step = prices["native7"]-prices["native5"]
    prior_docs = {(r["corpus"],r["i"]):r for r in prior if r["kind"]=="document"}
    data_docs = {(r["corpus"],r["i"]):r for r in data if r["kind"]=="document"}
    if set(data_docs)!=set(prior_docs) or len(prior_docs)!=8:
        raise ValueError("unexpected document set")
    arms,domains = {},{}
    for corpus in ("wiki_test","pg19"):
        results,curve_docs,effect_docs,audits,plans = [],[],[],[],[]
        for i in range(4):
            key = corpus,i
            doc,old = data_docs[key],prior_docs[key]
            if doc["prefix_token_sha256"]!=old["prefix_token_sha256"] or doc["labels"]!=old["labels"]:
                raise ValueError("text identity changed")
            native = {r["arm"]:r for r in prior if (r.get("corpus"),r.get("i"))==key and r.get("arm") in NATIVES}
            rows = [r for r in data if (r.get("corpus"),r.get("i"))==key]
            if len({r["mask"] for r in rows if r["kind"]=="static"})!=data[0]["mask_count"]:
                raise ValueError("incomplete schedule table")
            paths,curves,effects,audit,witnesses = evaluate_document(rows,doc,old,native)
            results.append(paths)
            curve_docs.append(curves)
            effect_docs.append(effects)
            audits.append(audit)
            plans.append(witnesses)
        table = {}
        for name in results[0]:
            cells = np.vstack([doc[name][0][:,:3] for doc in results])
            metrics = [sum(map(Q,column),Q(0))/len(cells) for column in cells.T]
            arms.setdefault(name,[]).extend(metrics)
            events = [doc[name][1] for doc in results]
            if len(set(events))!=1:
                raise ValueError("variable tariff for a named fixed-count policy")
            if name not in NATIVES:
                prices[name] = prices["native5"]+step*events[0]//N
            table[name] = dict(kl=float(metrics[0]),nll=float(metrics[1]),teacher_matches=int(len(cells)*(1-metrics[2])))
        native_order = [(prices[n]/1e9,table[n]["kl"]) for n in NATIVES]
        frontiers = {name:envelope([doc[name] for doc in curve_docs],8 if name=="group_early" else 1,native_order,N)
                     for name in curve_docs[0]}
        domains[corpus] = dict(scores=table, frontiers=frontiers, group_effects=effect_docs, audits=audits,
                               prefix_witnesses=plans)
    compare = {}
    for name in ("group_online_burst","group_best_burst_burst","group_best_early_early",
                 "prefix_period2","prefix_period4","prefix_period8","prefix_online4"):
        menus = {"native":NATIVES, "native_or_sync":(*NATIVES,"sync_period2","sync_period4","sync_period8","sync_online4")}
        compare[name] = {k:optimize(arms,prices,menu,name) for k,menu in menus.items()}
        for res in compare[name].values():
            res["matched_matrix_ratio"] = res["mean_GB"]*1e9/prices[name]
    return dict(revision=data[0]["revision"],raw_sha256=digest(raw), previous_sha256=digest(previous),
                prices_sha256=digest(costs), protocol_sha256=digest(protocol),seconds=data[-1]["seconds"],
                masks_per_text=data[0]["mask_count"],matrix_bytes=prices,common_quality=compare,corpora=domains)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","previous","costs","protocol"):
        p.add_argument(name,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
