"""Price true-prefix causal depth and pre-issue copy pruning on verified Ouro service logs."""

import argparse
from collections import Counter
from functools import cache
import hashlib
import json
from pathlib import Path
import struct

from elastic_block_report import read_log, sha
from elastic_copy_entry import audit_service, entry_replay, price_fixed_clock
from elastic_copy_frontier import block_draft, common
from elastic_pack_report import replay


def runs_from_history(prompt, ref, width, source):
    inputs = ref["words"][:-1]
    runs = []
    for i in range(len(inputs)):
        history = prompt+inputs[:i+1]
        remaining = inputs[i+1:i+width]
        if source == "recent":
            run = common(block_draft(history, len(inputs)-i, width-1, set(ref["eos"])),
                         remaining, len(remaining))
        elif source == "any":
            # Grant overlapping self-copies. A match reaching the end of history repeats its period.
            run = 0
            for j, token in enumerate(history[:-1]):
                if token == history[-1]:
                    period = len(history)-1-j
                    proposal = [history[j+(k+1)%period] for k in range(len(remaining))]
                    run = max(run, common(proposal,remaining,len(remaining)))
        else:
            run = 0
        runs.append(run)
    return runs


def earliest_cells(ref, predictions, runs, source):
    # Pass numbers start at 1. An input discovered in pass p can enter Core in pass p+1.
    words = ref["words"]
    entries, cells = [], []
    for i, run in enumerate(runs):
        if i == 0 or source == "given":
            entry = 0
        else:
            choices = [cells[i-1][v] for v in range(4)
                       if (v==3 or source!="native") and words[i] in predictions[i-1][v]]
            choices.extend(entries[j] for j in range(i) if j+runs[j]>=i)
            entry = min(choices)
        row = []
        for v in range(4):
            previous_kv = cells[i-1][v] if i else 0
            row.append(max(previous_kv, (row[v-1] if v else entry)+1))
        entries.append(entry)
        cells.append(row)
    if entries != sorted(entries) or any(c[-1] < 4 for c in cells):
        raise ValueError("causal clock is inconsistent")
    return dict(runs=runs, input_available=entries, verified=[c[-1] for c in cells], cells=cells)


class WidthPrices:
    def __init__(self, options):
        self.menu = {}
        for width, ns in options:
            if width <= 0 or ns <= 0:
                raise ValueError("invalid width price")
            self.menu[width] = min(ns, self.menu.get(width,ns))
        self.cost = cache(self._cost)

    def _cost(self, cells, passes):
        if cells <= 0 and passes <= 0:
            return 0, 0
        return min((ns+self.cost(max(0,cells-w),max(0,passes-1))[0], w)
                   for w,ns in self.menu.items())

    def witness(self, cells, passes):
        ns = self.cost(cells,passes)[0]
        widths = []
        while cells>0 or passes>0:
            w = self.cost(cells,passes)[1]
            widths.append(w)
            cells = max(0,cells-w)
            passes = max(0,passes-1)
        if sum(self.menu[w] for w in widths) != ns:
            raise ValueError("width-price witness does not attain its minimum")
        return dict(ns=ns, widths=dict(sorted(Counter(widths).items())))


def deadline_bound(lanes, limits, prices, donated, free_last=False):
    heads = [ttft if donated else 0 for _,ttft in limits]
    times = sorted({h+j*itl for (itl,_),h,lane in zip(limits,heads,lanes,strict=True)
                    for j in range(1,len(lane["verified"])+1)})
    records = []
    for t in times:
        due = [min(len(lane["verified"]),max(0,(t-h)//itl))
               for (itl,_),h,lane in zip(limits,heads,lanes,strict=True)]
        passes = max(lane["verified"][n-1] if n else 0 for n,lane in zip(due,lanes,strict=True))
        # A native word may be received inside the final pass. For the strongest sensitivity
        # donate that pass in full, including the fourth visit of EVERY required target.
        cells = (3 if free_last else 4)*sum(due)
        charged_passes = passes-int(free_last)
        ns = prices.cost(cells,charged_passes)[0]
        records.append(dict(deadline_ns=t, due=due, cells=cells, dependency_passes=charged_passes,
                            cost_floor_ns=ns, deficit_ns=ns-t))
    worst = max(records,key=lambda r:r["deficit_ns"])
    return dict(all_prefixes_permitted=worst["deficit_ns"]<=0, tested_deadlines=len(records),
                first_excluded=next((r for r in records if r["deficit_ns"]>0),None),
                worst=worst, price_witness=prices.witness(worst["cells"],worst["dependency_passes"]))


def constructive_clocks(lanes, limits, prices):
    # Two elementary schedules in the stated width-only model. The clock is a price-model witness.
    def summarize(stamps):
        gaps = [[b-a for a,b in zip([0]+ts,ts)] for ts in stamps]
        return dict(worst_gap_ns=[max(s) for s in gaps], all_pass=all(max(s)<=d for s,(d,_) in zip(gaps,limits,strict=True)),
                    delivered=[len(s) for s in stamps], duration_ns=max(s[-1] for s in stamps))

    clock = 0
    ordinary = [[] for _ in lanes]
    for i in range(max(len(lane["cells"]) for lane in lanes)):
        active = [s for s,lane in enumerate(lanes) if i<len(lane["cells"])]
        clock += 4*prices.cost(len(active),1)[0]
        for s in active:
            ordinary[s].append(clock)
    widths = Counter(p for lane in lanes for cell in lane["cells"] for p in cell)
    after = [0]
    for p in range(1,max(widths)+1):
        if not widths[p]:
            raise ValueError("causal wave contains an empty intermediate pass")
        after.append(after[-1]+prices.cost(widths[p],1)[0])
    wave = [[after[p] for p in lane["verified"]] for lane in lanes]
    return dict(ordinary_lockstep=summarize(ordinary), all_earliest=summarize(wave))


def first_receipt_pair(prices, bare, limits):
    # Project any mixed dispatch onto the first mandatory position of each client.
    # Each pass advances at most one visit per client. Extra work is free to omit or pad.
    cost = {n:min(ns for w,ns in prices.menu.items() if w>=n) for n in (1,2)}
    core = {n:min(cost[n],min(ns for w,ns in bare.menu.items() if w>=n)) for n in (1,2)}
    answer = {}
    for name, release in (("start", {1:0,2:0}),("after_bare_core",core),("end",cost)):
        paths = []
        def visit(a, b, now, receipts, steps):
            if (a,b)==(4,4):
                late = max(stamp-d for stamp,(d,_) in zip(receipts,limits,strict=True))
                paths.append((late,max(receipts),receipts,steps))
                return
            for da,db in ((1,0),(0,1),(1,1)):
                if a+da>4 or b+db>4:
                    continue
                n = da+db
                t = now+release[n]
                next_receipts = (t if a+da==4 and da else receipts[0], t if b+db==4 and db else receipts[1])
                visit(a+da,b+db,now+cost[n],next_receipts,steps+[(da,db)])
        visit(0,0,0,(None,None),[])
        if len(paths)!=321:
            raise ValueError("missing first-pair interleaving")
        late, _, receipts, steps = min(paths)
        answer[name] = dict(paths=len(paths), smallest_max_lateness_ns=late, receipts_ns=receipts,
                            steps=steps, passes_both=late<=0, min_release_ns=release)
    return dict(full_pass_ns=cost,models=answer)


def mixed_first_receipts(screened, bare, limits):
    # Pay for a complete screened dispatch only when marked. For both policies a receiver
    # may observe its target as soon as the bare Core finishes, with all subsequent work free
    # for that receipt. Count only screens paid BEFORE the final dispatch of the pair.
    def least(menu, rows):
        return min(ns for width,ns in menu.menu.items() if width>=rows)
    best = {}
    def extend(a,b,now,receipts,reads,steps):
        for da,db in ((1,0),(0,1),(1,1)):
            if a+da>4 or b+db>4:
                continue
            width = da+db
            bare_ns, paid_ns = least(bare,width),least(screened,width)
            stamp = now+bare_ns
            times = (stamp if a+da==4 and da else receipts[0],stamp if b+db==4 and db else receipts[1])
            if a+da==4 and b+db==4:
                lateness = max(t-d for t,(d,_) in zip(times,limits,strict=True))
                item = (lateness,times,steps+[(da,db,"final")])
                if reads not in best or item<best[reads]:
                    best[reads] = item
                continue
            for name,price in (("bare",bare_ns),("screen",paid_ns)):
                extend(a+da,b+db,now+price,times,reads+int(name=="screen"),steps+[(da,db,name)])
    extend(0,0,0,(None,None),0,[])
    return {k:dict(best_max_lateness_ns=item[0], receipts_ns=item[1], steps=item[2])
            for k,item in sorted(best.items())}


def process_run(path, manifest, ids, deadline_rows, core_prices):
    records = read_log(path)
    setup = records[0]
    refs = [r for r in records if r["kind"]=="reference"]
    if (records[-1]["kind"]!="complete" or setup["token_sha256"]!=manifest["token_cache_sha256"]
            or [r["row"] for r in refs]!=setup["group"] or len(refs)!=2):
        raise ValueError("unrelated or incomplete two-client trace")
    metadata = {r["row"]:r for r in manifest["requests"]}
    prompts = [ids[str(r["row"])]["ouro"] for r in refs]
    limits, budgets = [], []
    for prompt, ref in zip(prompts,refs,strict=True):
        info = metadata[ref["row"]]
        digest = hashlib.sha256(struct.pack(f"<{len(prompt)}I",*prompt)).hexdigest()
        if info["models"]["ouro"]["sha256"]!=digest or (len(prompt),info["mode"])!=(ref["length"],ref["mode"]):
            raise ValueError("unexpected request prompt or sampling mode")
        choice = min((r for r in deadline_rows if r["depth"]==4 and r["slo"]==info["slo"] and r["upper"]>=len(prompt)),
                     key=lambda r:r["upper"])
        limits.append((choice["itl_ns"],choice["ttft_ns"]))
        budgets.append(min(setup["limit"],info["output_budget"]))
    predictions = [[[set() for _ in range(4)] for _ in ref["words"][1:]] for ref in refs]
    actual, fixed, screened_prices, dev_solo, ordinary = [], [], [], [], []
    for offset, arm in enumerate(records):
        if arm["kind"]!="service":
            continue
        audit_service(records,offset,refs)
        width = arm["shallow_width"]
        base = dict(depth=4,limit=setup["limit"],max_shallow_width=width,max_deep_width=8)
        controls = [t["eoq"] for t in arm["ticks"]] if arm["policy"]!="cdb" else None
        journal = replay(arm,refs,prompts,base,controls=controls)
        if arm["policy"]=="cdb":
            worst = [max(b-a for a,b in zip([0]+c["deliveries_ns"],c["deliveries_ns"])) for c in arm["clients"]]
            ordinary.append(dict(order=arm["order"],worst_gap_ns=worst,
                                 passing=sum(g<=d for g,(d,_) in zip(worst,limits,strict=True))))
            continue
        run = entry_replay(arm,refs,prompts,budgets)
        if sum(run["issued"].values())!=journal["paid_by_visit"][0]:
            raise ValueError("first-visit work was lost")
        for s, observations in enumerate(run["seen"]):
            for i, row in enumerate(observations):
                for v, words in enumerate(row):
                    if not words:
                        raise ValueError("missing true-prefix observation")
                    predictions[s][i][v].update(words)
        actual.append((width,run["receipts"]))
        if arm["order"]==1 and arm["layout"]=="width_groups":
            screened_prices.extend((len(t["rows"]),t["pass_ns"]) for t in arm["ticks"])
        if setup["probe"] and arm["layout"]=="width_groups":
            dev_solo.extend(t["pass_ns"] for t in arm["ticks"] if len(t["rows"])==1)
        if arm["policy"]=="pipeline":
            clocks = {k:price_fixed_clock(arm,run["receipts"],cuts,limits,core_prices)
                      for k,cuts in run["cuts"].items()}
            fixed.append(dict(order=arm["order"], width=width, issued=run["issued"],
                              removed_same_pass=run["removed_same_pass"], surviving_to_commit=run["surviving_to_commit"],
                              cuts=run["cuts"], clocks=clocks))
    modes = [("native",1),("nocopy",1),("recent",3),("recent",8),("any",8),("given",1)]
    paths = {}
    for source,width in modes:
        name = source+str(width) if source in ("recent","any") else source
        pair = []
        for s,ref in enumerate(refs):
            runs = runs_from_history(prompts[s],ref,width,source)
            lane = earliest_cells(ref,predictions[s],runs,source)
            if source=="recent":
                for k,ticks in actual:
                    if k==width and any(p>t+1 for p,t in zip(lane["verified"],ticks[s],strict=True)):
                        raise ValueError("ideal schedule missed a measured commitment")
            pair.append(lane)
        paths[name] = pair
    state = dict(panel=setup["panel"], model=setup["model_revision"], input_rows=setup["group"], limits=limits,
                 distinct_readouts=[[[len(words) for words in row] for row in client] for client in predictions],
                 min_observed_matching_depth=[[next(v+1 for v,ws in enumerate(row) if ref["words"][i+1] in ws)
                                               for i,row in enumerate(lane)] for ref,lane in zip(refs,predictions,strict=True)],
                 audited_screening_runs=len(actual), fixed_dispatch=fixed, ordinary=ordinary, paths=paths)
    return state, screened_prices, dev_solo


def main(args):
    manifest = json.loads(args.manifest.read_bytes())
    deadlines = json.loads(args.deadlines.read_bytes())
    if sha(args.tokens)!=manifest["token_cache_sha256"] or deadlines["manifest_sha256"]!=sha(args.manifest):
        raise ValueError("changed input tokens or deadline calibration")
    ids = json.loads(args.tokens.read_bytes())
    table = next(p["deadline_table"] for p in deadlines["panels"] if p["model"]=="ouro")
    core = json.loads(args.core.read_bytes())
    bare = WidthPrices((r["positions"],r["ns"]) for p in core["panels"] for r in p["menu"])
    panels, observed, dev_solo = [], [], []
    for path in args.runs:
        if read_log(path)[0]["manifest_sha256"]!=sha(args.manifest):
            raise ValueError("service used a different manifest")
        panel, prices, singleton = process_run(path,manifest,ids,table,bare)
        panels.append(panel)
        observed.extend(prices)
        dev_solo.extend(singleton)
    widths = dict(bare_core=bare, screened_pass=WidthPrices(observed),
                  screened_plus_dev_one=WidthPrices([*observed,(1,min(dev_solo))]),
                  screened_plus_bare_one=WidthPrices([*observed,(1,bare.menu[1])]))
    for panel in panels:
        panel["price_bounds"] = {}
        for price_name, prices in widths.items():
            results = {}
            for source, lanes in panel["paths"].items():
                limits = panel["limits"]
                results[source] = dict(immediate=deadline_bound(lanes,limits,prices,False),
                                       full_ttft=deadline_bound(lanes,limits,prices,True),
                                       immediate_free_last=deadline_bound(lanes,limits,prices,False,True),
                                       full_ttft_free_last=deadline_bound(lanes,limits,prices,True,True),
                                       schedules=constructive_clocks(lanes,limits,prices))
            panel["price_bounds"][price_name] = results
        panel["first_pair"] = {name:first_receipt_pair(prices,bare,panel["limits"])
                               for name,prices in widths.items()}
        panel["mixed_first_pair"] = mixed_first_receipts(widths["screened_plus_dev_one"],bare,panel["limits"])
    sources = {str(p):sha(p) for p in [*args.runs,args.core,args.manifest,args.deadlines]}
    result = dict(sources=sources,token_sha256=sha(args.tokens),panels=panels,
                  price_menus_ns={name:price.menu for name,price in widths.items()},
                  scope="Recorded reads on true prefixes, first token already delivered. Fixed-clock pruning "
                        "holds surviving reads and other pass times fixed. Width-only price tables are "
                        "conditional and do not price an unmeasured kernel or an actual open arrival. "
                        "Free candidate-fate knowledge and buffering are not serving policies.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--core",type=Path,default=Path("evidence/207/slot-prices.json"))
    parser.add_argument("--tokens",type=Path,default=Path("scratch/207-inputs/request-token-ids.json"))
    parser.add_argument("--manifest",type=Path,default=Path("evidence/207/trace-prompts.json"))
    parser.add_argument("--deadlines",type=Path,default=Path("evidence/207/ouro-prefill-deadline-bound.json"))
    main(parser.parse_args())
