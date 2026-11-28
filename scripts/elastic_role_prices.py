"""Price an ordinary merged drafter separately from a native target on archived S4000 arrivals."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
import json
from pathlib import Path
from statistics import median

from elastic_admission import cost
from elastic_arrival_envelope import CORE, MANIFEST, Offer, digest, records
from elastic_arrival_schedule import PREFILL, costs, prefill_prices
from elastic_flood_envelope import count_panel
from elastic_flood_service import PACKET, TAPES, load_tapes, matched, replay
from elastic_mixed_draft_bound import CAP, actions, certificate, packet_prices
from elastic_role_inputs import OUT


INDEX = OUT/"native-index.json"
MERGED = OUT/"merged.jsonl"
SLOTS = MANIFEST.parent/"slot-prices.json"


def read_inputs():
    index = json.loads(INDEX.read_bytes())
    assert all(digest(Path(p)) == sha for p,sha in index["sources"].items())
    refs = {int(k):v for k,v in index["rows"].items()}
    setup = records(MERGED)[0]
    assert setup["refs_sha256"] == digest(INDEX)
    return refs,load_tapes(refs,[MERGED]),setup


def fast_prices():
    rows = []
    sources = json.loads(SLOTS.read_bytes())["sources"]
    for source in sources:
        path = SLOTS.parent/source["file"]
        assert digest(path) == source["sha256"]
        for r in records(path):
            if r["kind"] != "price" or r["stage"] != "core" or r["policy"] != "packed":
                continue
            samples = r["event_host_ms"].get("graph",[])
            if len(samples) < 20:
                continue
            rows.append(dict(file=path.name,length=r["length"],width=r["logical_w"],physical=r["physical_w"],
                             histories=r["kv_rows"],host_median_ns=round(median(x[1] for x in samples)*1e6),
                             samples=len(samples),target_different_kv_elements=r["graph_kv_diff"]))
    fees,selected = {},{}
    for label in ("fastest","128","512","2048"):
        eligible = [r for r in rows if label == "fastest" or r["length"] == int(label)]
        menu = {w:min(r["host_median_ns"] for r in eligible if r["width"] == w)
                for w in sorted({r["width"] for r in eligible})}
        fees[label] = packet_prices(menu,CAP//PACKET)
        selected[label] = [r for r in eligible if r["width"] >= PACKET and
                           r["host_median_ns"] == fees[label][1]]
    return fees,selected,rows


def tariffs(draft,core,mode):
    @cache
    def price(d,w):
        return max(draft[d],core[w]) if mode == "overlap" else draft[d]+core[w]
    return price


def history_fee(base, lengths, profiles):
    fee=base[len(lengths)]
    if profiles:
        medium=sum(128<length<=2048 for length in lengths)
        long=sum(512<length<=2048 for length in lengths)
        fee=max(fee,profiles["512"][medium],profiles["2048"][long])
    return fee


def cohorts(refs):
    offers,end,est,core,head = costs()
    out = [(f"handback_{label}",offers,end,est,prefill_prices(label,est)) for label in ("paid_guest","dev")]
    deadline = next(p for p in json.loads(PREFILL.read_bytes())["panels"] if p["model"] == "ouro")
    table = {(r["depth"],r["upper"],r["slo"]):r for r in deadline["deadline_table"]}
    manifest = json.loads(MANIFEST.read_bytes())["requests"]
    for q,scale in product((2,3),(1,20)):
        original = [r for r in manifest if r["quarter"] == q]
        origin = original[0]["arrival_100ns"]
        observed,est = [],{}
        for r in original:
            rid = r["row"]
            if rid not in refs or not refs[rid]["complete"]:
                continue
            arrival = (r["arrival_100ns"]-origin)*100*scale
            pre,total,cell = cost(r,"ouro",table)
            observed.append(Offer(rid,r["ouro_depth"],r["output_budget"],arrival,arrival,
                                  arrival+cell["ttft_ns"],cell["itl_ns"]))
            est[rid] = pre,total
        end = max(o.first_due+(o.cap-1)*o.gap for o in observed)
        out.append((f"q{q}_x{scale}",observed,end,est,prefill_prices("dev",est)))
    return out,core,head


def solo_curve(gold,tape,depth,core,head,draft_price):
    # Shortest total decode time on the already released stream, disregarding its deadlines.
    # Native is always available. Free and charged versions see the same prefix matches.
    n = len(gold)-1
    best = [0]*(n+1)
    parents = [None]*n
    for i in reversed(range(n)):
        hits = matched(tape[i][0],gold[i+1:])
        options = []
        for k in range(1,min(n-i,hits+1)+1):
            t = depth*core[k]+head[k] + (draft_price if k > 1 else 0)
            options.append((t+best[i+k],k))
        best[i],parents[i] = min(options)
    blocks = Counter()
    i = 0
    while i < n:
        k = parents[i]
        blocks[k] += 1
        i += k
    return dict(ns=best[0],blocks=dict(sorted(blocks.items())))


def summarize_clock(run,incumbent):
    events = run.pop("actions")
    ticks = [a for a in events if a["kind"] == "tick"]
    joint = [a for a in ticks if a["verifies"] and a["drafts"]]
    passes = run["passed"]
    return dict(passed=sorted(passes),count=len(passes) if incumbent is None or incumbent in passes else 0,
                incumbent_required=incumbent,offered=len(run["clients"])+len(run["declined"]),
                clients=run["clients"],declined=run["declined"],end_ns=run["end_ns"],
                draft_packets=sum(len(a["drafts"]) for a in ticks),joint_decisions=len(joint),ticks=len(ticks))


def public_control(refs,tapes):
    previous = load_tapes(refs,TAPES)
    report = {}
    for r,curr in tapes.items():
        gold = refs[r]["words"]
        hits = [matched(words,gold[i+1:]) for i,(words,_) in enumerate(curr)]
        out = dict(anchors=len(curr),first_correct=sum(x>0 for x in hits),matching_prefix_total=sum(hits))
        if r in previous:
            old = [matched(words,gold[i+1:]) for i,(words,_) in enumerate(previous[r])]
            out.update(unmerged_first_correct=sum(x>0 for x in old),unmerged_matching_prefix_total=sum(old),
                       identical_first=sum(a[0][0] == b[0][0] for a,b in zip(curr,previous[r],strict=True)),
                       identical_ids=sum(x == y for a,b in zip(curr,previous[r],strict=True)
                                         for x,y in zip(a[0],b[0],strict=True)))
        report[r] = out
    return report


def main(output):
    refs,tapes,setup = read_inputs()
    profiles,chosen,samples = fast_prices()
    panels,core,head = cohorts(refs)
    fast = profiles["fastest"]
    charges = {mode:tariffs(fast,core,mode) for mode in ("split","overlap")}
    solo = {}
    for rid,tape in tapes.items():
        gold = refs[rid]["words"]
        depth = refs[rid]["depth"]
        solo[rid] = {label:solo_curve(gold,tape,depth,core,head,p) for label,p in (
            ("charged",fast[1]+head[PACKET]),("entire_draft_free",0),("long_core",profiles["2048"][1]+head[PACKET]))}
    work = {}
    for b,depth in product((1,2,4,8,16,32),(4,8)):
        candidates = actions(b,core,fast,charges["overlap"])
        work[f"{b}/{depth}"] = certificate(candidates,depth)

    policies = [("native","separate_edf"),("full","separate_edf"),("binary1","separate_edf"),
                ("binary2","separate_edf"),("uniform","split"),("uniform","mixed"),
                *product(("ranked","deadline","bounded"),("separate_edf","split","mixed"))]
    services,bounds,examples = {},{},{}
    for label,offers,end,est,pref in panels:
        first = offers[0].row if label.startswith("handback") else None
        services[label] = {}
        for (arm,policy),protect in product(policies,(False,True)):
            name = f"{arm}/{policy}/"+("reserve" if protect else "admit")
            run = replay(offers,end,est,pref,refs,tapes,core,head,charges["overlap"],arm,policy,
                         protect_ingress=protect)
            if arm == "bounded" and protect and policy in ("split","mixed"):
                examples[f"{label}/{name}"] = run["actions"]
            services[label][name] = summarize_clock(run,first)
        # This panel is deliberately repeated with the long-context draft proxy on both sides.
        for policy in ("split","mixed"):
            run = replay(offers,end,est,pref,refs,tapes,core,head,tariffs(profiles["2048"],core,"overlap"),
                         "bounded",policy,protect_ingress=True)
            services[label][f"bounded/{policy}/long"] = summarize_clock(run,first)
        if first is None:
            # The price-cutoff admission rule was selected on busy development windows.
            # An idle ordinary engine may accept a long stream directly.
            for arm,policy in policies:
                for cap in (1,3):
                    run=replay(offers,end,est,pref,refs,tapes,core,head,charges["overlap"],arm,policy,
                               protect_ingress=True,admit_idle=True,capacity=cap)
                    services[label][f"{arm}/{policy}/idle{cap}"]=summarize_clock(run,first)
        if first is not None:
            for mode,joint in charges.items():
                key = label+"/"+mode
                bounds[key] = count_panel(offers,end,refs,tapes,core,[0]*len(head),joint,pref,0,True)
    with output.open("x") as f:
        json.dump(dict(inputs={str(p):digest(p) for p in (MANIFEST,INDEX,MERGED,CORE,PREFILL,SLOTS)},
                       draft_core_ns=profiles,published_extra_projection_bytes=setup["merged_projection_bytes"],
                       chosen_one_packet=chosen,source_cells=samples,target_core_ns=core,heads_ns=head,
                       predictions=public_control(refs,tapes),solo=solo,work=work,service=services,bounds=bounds,
                       scope="CPU proposals and priced service only. Disjoint-role overlap pays the maximum of both "
                             "role prices. Unknown requests excluded only in the explicitly selected subloads. "
                             "The E216 twelve-arrival bound gives censored streams an immediate best possible EOS "
                             "at their last observed length and perfect proposals through that point."),
                  f,separators=(",",":"))
        f.write("\n")
    actions_path=output.with_name(output.stem+"-actions.jsonl")
    with actions_path.open("x") as f:
        for arm,events in examples.items():
            f.write(json.dumps(dict(arm=arm,events=events),separators=(",",":"))+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
