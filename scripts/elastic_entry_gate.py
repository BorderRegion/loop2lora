"""Bound complete requests using real cached readouts, a disjoint corpus and causal input times."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

from elastic_arrival_dual import check, epochs, separator
from elastic_arrival_envelope import digest, records
from elastic_arrival_schedule import costs, prefill_prices
from elastic_entry_sources import PARENT, entry_span, load, obligations, snapshot_sources, source_bounds


def donor_reads(path, refs, tokens):
    log = records(path)
    assert log[0]["gold_sha256"] == digest(Path("evidence/217/frontier.jsonl"))
    result = {}
    for rid in {r["row"] for r in log if r["kind"]=="row_complete"}:
        ref,ids = refs[rid],tokens[str(rid)]["ouro"]
        row = [r for r in log if r.get("row")==rid]
        identity, = (r for r in row if r["kind"]=="identity")
        assert all(identity[k]==ref[k] for k in ("words","first_logits_sha","suffix_logits_sha256","suffix_kv_sha"))
        assert all(identity["matches"].values()) and identity["prompt_sha"] == ref["prompt_sha"]
        checks, = (r for r in row if r["kind"]=="draw_checks")
        assert checks["terminal_count"] == len(ref["words"])
        table = {(r["pos"],r["visit"]):r for r in row if r["kind"]=="source"}
        words = ids+ref["words"]
        queries=[]
        for r in (r for r in row if r["kind"]=="query"):
            i,pos = r["i"],r["pos"]
            key,target = r["key"],r["target"]
            assert i==len(queries) and pos==len(ids)+i and words[pos:pos+2]==[key,target]
            earlier = [j for j in range(pos) if words[j]==key]
            assert [(p,v) for p,v,_,_ in r["pairs"]]==list(product(earlier,range(1,ref["depth"]+1)))
            def common(p):
                length=1
                while p>=length and words[p-length]==words[pos-length]:
                    length+=1
                return length,p
            near = earlier[-1] if earlier else None
            longest = max(earlier,key=common) if earlier else None
            event = dict(positions=len(earlier),nearest_draw=None,longest_draw=None,paid_draw=None,
                         any_draw=False,paid_oracle=False,best_rank_bound=None,terminal_rank_bound=None)
            for p,v,draw,score in r["pairs"]:
                s=table[p,v]
                cut=s["scores"]
                assert s["key"]==key and len(cut)==32 and cut==sorted(cut,reverse=True)
                if target in s["top"]:
                    assert score==cut[s["top"].index(target)]
                else:
                    assert score<=cut[-1]
                rank=1+sum(value>score for value in cut) if score>=cut[-1] else None
                if rank is not None:
                    event["best_rank_bound"]=min(event["best_rank_bound"] or 33,rank)
                    if v==ref["depth"]:
                        event["terminal_rank_bound"]=min(event["terminal_rank_bound"] or 33,rank)
                event["any_draw"] |= draw==target
                if v==ref["depth"]:
                    if p==near:
                        event["nearest_draw"]=draw
                    if p==longest:
                        event["longest_draw"]=draw
                    if p>=len(ids)-1:
                        event["paid_draw"]=draw
                        event["paid_oracle"] |= draw==target or rank is not None
            queries.append(event)
        assert len(queries)==len(ref["words"])-1
        result[rid]=queries
    return result


def merge(refs,tokens,meta,corpus_path,native_path):
    corpus=json.loads(corpus_path.read_bytes())
    native=donor_reads(native_path,refs,tokens)
    events=snapshot_sources(refs,tokens,meta)
    for rid,row in events.items():
        for i,(e,look) in enumerate(zip(row,corpus["events"][str(rid)],strict=True)):
            d=native[rid][i] if rid in native else None
            labels = [look[n]["rank_if_seen"] for n in ("one","two")]
            rank=min((r for r in labels if r is not None),default=None)
            pick=look["two"]["pick"] if look["two"]["pick"] is not None else look["one"]["pick"]
            e.update(dict_id=pick,dict_pick=pick==e["actual"],corpus_rank=rank,
                     any_corpus=e["edge"] or rank is not None,readout=d)
            e["recycle_paid"] = e["edge"] or (d["paid_oracle"] if d else e["paid_key"])
            e["recent_draw"] = e["edge"] or (d["nearest_draw"]==e["actual"] if d else e["all_key"])
            for k in (1,8,32):
                e[f"dict{k}"]=e["edge"] or (rank is not None and rank<=k)
                can_read=(d["any_draw"] or (d["best_rank_bound"] or 33)<=k) if d else e["all_key"]
                e[f"native{k}"]=e["edge"] or can_read
                e[f"union{k}"]=e[f"dict{k}"] or can_read
            e["unlimited_dictionary"]=e["any_corpus"] or e["native32"]
            e["gift_other_native32"]=e["native32"] if d is not None else True
            e["gift_other_union32"]=e["union32"] if d is not None else True
    return events


def gift_spans(steps,depth):
    """Minimum causal height at each budget of additional correct pre-Core inputs."""
    if not steps:
        return [0]
    states={(0,depth):0}
    for delay in steps[:-1]:
        nxt={}
        actions=((0,delay),(1,0)) if delay else ((0,0),)
        for (spent,gap),now in states.items():
            for fee,d in actions:
                advance=max(d,depth-gap)
                key=spent+fee,advance
                nxt[key]=min(nxt.get(key,now+advance),now+advance)
        states=nxt
    costs=[min(v for (k,_),v in states.items() if k==b)+depth for b in range(1+max(k for k,_ in states))]
    costs=[min(costs[:b+1]) for b in range(len(costs))]
    assert costs[0]==entry_span(steps,depth) and costs[-1]==entry_span([0]*len(steps),depth)
    return costs


def exhaust_gifts():
    tests=0
    for depth in (2,3):
        for n in range(1,6):
            for delays in product(range(depth+1),repeat=n-1):
                steps=[*delays,depth]
                candidates=[i for i,d in enumerate(delays) if d]
                truth=[]
                for budget in range(len(candidates)+1):
                    truth.append(min(entry_span([0 if i in gift else d for i,d in enumerate(steps)],depth)
                                     for gift in combinations(candidates,budget)))
                assert gift_spans(steps,depth)==truth
                tests+=1
    return tests


def necessity(offers,end,events,estimates,core,groups):
    # A price separator at b-1 also excludes every smaller budget, because extra correct
    # entries can always be ignored. In each row the other streams receive every input free.
    results=[]
    for source in ("edge","native32","dict8","union32"):
        for g in groups:
            for target in [rid for rid in (14130,14127) if rid in g]:
                o=next(o for o in offers if o.row==target)
                steps=[0 if e[source] else e["shallow"] for e in events[target]]
                curve=gift_spans(steps,o.depth)
                rows=[r for r in obligations(offers,end,events,source,prefill_prices("dev",estimates),
                                             gifts=set(g)-{target}) if r["row"] in g]
                lane=next(r for r in rows if r["row"]==target)
                def cert(b):
                    lane["span"]=curve[b]
                    proof=separator(rows,2,core)
                    if proof:
                        a,s=check(rows,epochs(rows),2,core,proof["weights"])
                        assert a>s
                    return proof
                assert cert(len(curve)-1) is None
                lo,hi=-1,len(curve)-1
                while hi-lo>1:
                    mid=(lo+hi)//2
                    if cert(mid):
                        lo=mid
                    else:
                        hi=mid
                results.append(dict(source=source,group=g,target=target,necessary_extra=hi,
                                    span_by_budget=curve,certificate_below=cert(lo) if lo>=0 else None))
    return results


def main(args):
    refs,tokens,meta=load()
    offers,end,estimates,core,_=costs()
    events=merge(refs,tokens,meta,args.corpus,args.native)
    names=["dict_pick","recycle_paid","recent_draw","any_corpus","unlimited_dictionary",
           "gift_other_native32","gift_other_union32"]
    names.extend(f"{family}{k}" for family in ("dict","native","union") for k in (1,8,32))
    panels=source_bounds(offers,end,events,names,estimates,core)
    groups=[g["rows"] for g in panels["dev"]["native32"]["groups"]]
    needed=necessity(offers,end,events,estimates,core,groups)
    tests=exhaust_gifts()
    result=dict(sources={str(p):digest(p) for p in (args.corpus,args.native,PARENT,Path("evidence/218/preflight.json"))},
                events=events,panels=panels,necessary=needed,dp_exhaustive_cases=tests,
                scope="All bounds also grant the earliest correct shallow read, with free oracle selection. "
                      "Unmeasured native donor logits optimistically give the answer on any matching key. "
                      "gift_other arms even supply new keys for every unmeasured request. "
                      "No certificate means unresolved. dev pricing includes serial development prefill.")
    args.output.write_text(json.dumps(result,separators=(",",":"))+"\n")
    print({s:v["upper"] for s,v in panels["dev"].items()})
    print([(r["source"],r["group"][1],r["target"],r["necessary_extra"]) for r in needed])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","native","output"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
