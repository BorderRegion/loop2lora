"""Rebuild the EOQ decisions, paid histories and deadline outcomes from device records."""

import argparse
from collections import Counter
import hashlib
import json
from math import inf, isclose, sqrt
from pathlib import Path
from statistics import median

from elastic_block_report import percentile_ns, read_log, sha
from elastic_eoq import Admission
from elastic_pack_report import replay


def price(table, count, width, length):
    points = table["profiles"].get(f"{count}x{width}")
    if not points or not points[0]["length"] <= length <= points[1]["length"]:
        return None
    low, high = points
    dl, dh = length-low["length"], high["length"]-length
    return tuple((low[key]*dh+high[key]*dl)/(dl+dh) for key in ("narrow_ns", "wide_ns"))


def verify_prices(table):
    for key, points in table["profiles"].items():
        n, width = map(int, key.split("x"))
        for p in points:
            def measured(w, visit):
                entry = table["samples"][f"{n}/{w}/{visit}/{p['length']}"]
                raw = entry["event_ns"]
                if len(raw) != 20 or min(raw) <= 0 or entry["median_ns"] != median(raw):
                    raise ValueError("invalid twenty-sample attention cost")
                return median(raw)
            fn = max(0, measured(width, "0-3")-measured(width, "0-0"))
            if (p["narrow_ns"], p["wide_ns"]) != (fn, measured(8, "1-3")):
                raise ValueError("endpoint differs from the measured operator")


def audit_control(service, frontiers, table):
    policy, width = service["policy"], service["shallow_width"]
    tau, rate, age = None, 1., 0
    counts, rejects = [30.]*4, [3.]*4
    reasons, shares = Counter(), []
    first_scale, witness = inf, None
    missing = meaningful = 0
    for index, (t, f) in enumerate(zip(service["ticks"], frontiers, strict=True)):
        actual = t["eoq"]
        n, length = len(f["active"]), f["length"]
        eligible = [row[1] for row in f["ready"]]
        mean = sum(eligible)/n
        hazard = sum(k/c for k, c in zip(rejects[1:], counts[1:], strict=True))
        measured = price(table, n, width, length) if table else None
        if policy == "force_blocks":
            fn, fw = tau or 1, 8*(tau or 1)
        elif policy == "eoq":
            fn, fw = measured or (0, 0)
            missing += int(measured is None)
        else:
            fn, fw = 0, 0
        share = fn/tau if tau is not None else None
        bstar = sqrt(2*rate*fw/(hazard*tau)) if tau is not None else None
        block = share is not None and share >= .4
        if not any(eligible):
            reason = "empty"
        elif not block:
            reason = "pipeline"
        elif not any(f["starts"]):
            reason = "drain"
        elif age > 2*max(bstar, 1)/rate:
            reason = "age"
        elif mean >= bstar:
            reason = "batch"
        else:
            reason = "wait"
        age = age+1 if reason == "wait" else 0
        checks = {"rate":rate, "hazard":hazard, "prior_pass_ns":tau, "threshold":bstar,
                  "deep_attention_share":share, "wide_ns":fw, "narrow_ns":fn}
        for key, expected in checks.items():
            if expected is None:
                if actual[key] is not None:
                    raise ValueError(key)
            elif not isclose(actual[key], expected, rel_tol=1e-10, abs_tol=1e-8):
                raise ValueError(f"changed controller field {key}")
        if (actual["reason"], actual["current_length"], actual["waited_after"], actual["backlog"],
                actual["deep_width"], actual["admit"]) != (
                reason, length, age, eligible, 8 if block else width, reason not in ("empty", "wait")):
            raise ValueError("dispatched admission differs from the paper rule")
        if policy == "eoq" and actual["priced"] != (measured is not None):
            raise ValueError("unpriced state incorrectly counted")
        reasons[reason] += 1
        if mean and any(f["starts"]):
            meaningful += 1
            if share is not None:
                shares.append(share)
        # On an immediate pipeline prefix, the wait age is zero. With unchanged historical
        # pass clocks the first different dispatch must occur at one of these two boundaries.
        if policy == "pipeline" and tau and measured and measured[0]>0:
            regime = .4*tau/measured[0]
            boundary = inf
            if width < 8 and any(max(row[1:]) > width for row in f["ready"]):
                boundary = regime
            if mean and any(f["starts"]) and measured[1]>0:
                wait = mean**2*hazard*tau/(2*rate*measured[1])
                boundary = min(boundary, max(regime, wait))
            if boundary < first_scale:
                first_scale = boundary
                witness = dict(tick=index, ready=f["ready"], starts=f["starts"], pass_ns=tau,
                               narrow_ns=measured[0], wide_ns=measured[1])
        visits = Counter(row[1] for row in t["rows"])
        discard = Counter(row[1] for row in t["readouts"] if row[-1])
        counts = [.998*x+visits[d] for d,x in enumerate(counts)]
        rejects = [.998*x+discard[d] for d,x in enumerate(rejects)]
        rate += .03*(visits[1]/n-rate)
        tau = t["pass_ns"] if tau is None else tau+.05*(t["pass_ns"]-tau)
    return dict(reasons=dict(reasons), contested_passes=meaningful, unpriced_passes=missing,
                maximum_share_when_wait_possible=max(shares, default=None),
                first_dispatch_change_price_scale=first_scale if first_scale < inf else None,
                first_change_witness=witness)


def shadow(service, frontiers, table, scale=1):
    rule = Admission(4)
    first_unknown, exposed = None, 0
    for i,(tick, f) in enumerate(zip(service["ticks"], frontiers, strict=True)):
        width = service["shallow_width"]
        budgets = price(table, len(f["active"]), width, f["length"])
        first_deep = [row[1] for row in f["ready"]]
        if budgets is None:
            exposed += 1
            can_change = (any(first_deep) and any(f["starts"]) or
                          width<8 and any(max(row[1:])>width for row in f["ready"]))
            if can_change and first_unknown is None:
                first_unknown = i
        fn, fw = budgets or (0, 0)
        choice = rule.choose(first_deep, f["starts"], scale*fn, scale*fw)
        cap = 8 if (choice["deep_attention_share"] or 0)>=.4 else width
        expected = {}
        for s, ready in zip(f["active"], f["ready"], strict=True):
            for v,count in enumerate(ready):
                jobs = min(count, cap if v else width) if v!=1 or choice["admit"] else 0
                if jobs:
                    expected[s,v] = jobs
        if expected != Counter((s,v) for s,v,pos in tick["rows"]):
            return dict(first_different_dispatch=i, first_unpriced_possible_change=first_unknown,
                        unpriced_passes_seen=exposed)
        rule.observe(tick, len(f["active"]), tick["pass_ns"])
    return dict(first_different_dispatch=None, first_unpriced_possible_change=first_unknown, unpriced_passes_seen=exposed)


def prefix_at_unknown(service, first, clients):
    if first is None:
        return None
    delivered = Counter(s for tick in service["ticks"][:first] for s,v,_,_,_ in tick["readouts"] if v==3)
    prefix = [[0]+c["deliveries_ns"][:delivered[s]] for s,c in enumerate(service["clients"])]
    last = max(t[-1] for t in prefix)
    failed = []
    for s,(clock,c) in enumerate(zip(prefix,clients,strict=True)):
        if delivered[s]<c["intervals"]:
            clock = clock+[last]
        failed.append(any(b-a>c["deadline_ns"] for a,b in zip(clock,clock[1:])))
    return dict(earliest_unknown_tick=first, completed=[delivered[s] for s in range(len(clients))],
                lower_elapsed_ns=last, already_failed=failed, upper_clients=len(clients)-sum(failed))


def check_boundary(service, frontiers, table, control):
    boundary = control["first_dispatch_change_price_scale"]
    if boundary is None:
        return None
    below = shadow(service, frontiers, table, boundary*(1-1e-7))
    above = shadow(service, frontiers, table, boundary*(1+1e-7))
    if below["first_different_dispatch"] is not None or above["first_different_dispatch"] is None:
        raise ValueError("two-sided threshold witness failed")
    return above["first_different_dispatch"]


def summarize(paths, manifest, tokens, bounds, tables, complete_table):
    data = json.loads(manifest.read_bytes())
    if sha(tokens) != data["token_cache_sha256"]:
        raise ValueError("different prompts")
    ids = json.loads(tokens.read_bytes())
    metadata = {r["row"]:r for r in data["requests"]}
    deadlines = next(r["deadline_table"] for r in json.loads(bounds.read_bytes())["panels"] if r["model"]=="ouro")
    result = []
    for p in paths:
        records = read_log(p)
        header = records[0]
        if records[-1]["kind"] != "complete" or header["manifest_sha256"] != sha(manifest):
            raise ValueError("incomplete or unexpected trial")
        table = None if header["probe"] else tables[next(r["sha256"] for r in records if r["kind"]=="controller_prices")]
        refs = [r for r in records if r["kind"]=="reference"]
        prompts = [ids[str(r["row"])]["ouro"] for r in refs]
        arms = []
        for offset, s in enumerate(records):
            if s["kind"] != "service":
                continue
            width = s["shallow_width"]
            failures = []
            for ref, a in zip(refs, records[offset+1:offset+1+len(refs)], strict=True):
                if a["kind"]!="audit" or (a["policy"], a["row"]) != (s["policy"], ref["row"]):
                    raise ValueError("audit does not belong to this service")
                changed = [c for c in a["checks"] if "error" in c]
                if not a["matched"]:
                    failures.append(dict(row=a["row"], first=changed[:1]))
                    continue
                if len(a["checks"])!=len(ref["words"])-1:
                    raise ValueError("native witness truncated")
                for j,c in enumerate(a["checks"]):
                    if (c["word"],c["kv_sha"],c["logits_sha"]) != (ref["words"][j+1],ref["kv"][j],ref["logits"][j]):
                        raise ValueError("native hash mismatch")
            identity = dict(policy=s["policy"], width=width, layout=s["layout"], order=s["order"])
            if failures:
                arms.append(dict(**identity, failures=failures))
                continue
            controls = [t["eoq"] for t in s["ticks"]] if s["policy"]!="cdb" else None
            frontiers = []
            work = replay(s, refs, prompts, dict(depth=4, limit=header["limit"], max_shallow_width=width, max_deep_width=8),
                          controls=controls, frontiers=frontiers)
            control = audit_control(s, frontiers, table) if controls else {}
            if s["policy"] == "pipeline":
                control["first_changed_tick_just_above"] = check_boundary(s, frontiers, table, control)
                extended = audit_control(s, frontiers, complete_table)
                control["extended_price_sensitivity"] = dict(scale=extended["first_dispatch_change_price_scale"],
                    witness=extended["first_change_witness"], tick=check_boundary(s, frontiers, complete_table, extended))
            client_times = []
            for c, ref in zip(s["clients"], refs, strict=True):
                deadline = min((v for v in deadlines if v["depth"]==4 and v["slo"]==metadata[c["row"]]["slo"]
                                and v["upper"]>=ref["length"]), key=lambda v:v["upper"])["itl_ns"]
                gaps = [b-a for a,b in zip([0]+c["deliveries_ns"], c["deliveries_ns"])]
                client_times.append(dict(row=c["row"], deadline_ns=deadline, intervals=len(gaps), first_gap_ns=gaps[0],
                                         p95_ns=percentile_ns(gaps, .95), max_ns=max(gaps),
                                         late=sum(x>deadline for x in gaps)))
            signature = [[t["rows"],t["readouts"]] for t in s["ticks"]]
            extra = {}
            if s["policy"]=="eoq":
                original = shadow(s, frontiers, table)
                if original["first_different_dispatch"] is not None:
                    raise ValueError("replaying the installed prices changed a dispatch")
                extra = dict(installed_price_prefix=prefix_at_unknown(s, original["first_unpriced_possible_change"], client_times),
                             repriced=shadow(s, frontiers, complete_table))
            arms.append(dict(**identity, clients=client_times, all_gaps_passing=sum(c["late"]==0 for c in client_times),
                             control=control, **extra, trace_sha256=hashlib.sha256(json.dumps(signature).encode()).hexdigest(),
                             **{k:v for k,v in work.items() if k not in ("policy","layout","charges")}))
        for arm in arms:
            if header["probe"] or "failures" in arm:
                continue
            base = next(v for v in arms if v["policy"]=="cdb" and v["order"]==arm["order"])
            if "failures" not in base:
                arm["throughput_over_cdb"] = base["elapsed_ns"]/arm["elapsed_ns"]
            if arm["policy"]=="eoq":
                fixed = next((v for v in arms if (v["policy"],v["order"],v["width"])==("pipeline",arm["order"],arm["width"])),None)
                if fixed is not None and "failures" not in fixed:
                    arm["same_dispatches_and_screening_as_pipeline"] = fixed["trace_sha256"]==arm["trace_sha256"]
        result.append(dict(file=p.name, sha256=sha(p), panel=header["panel"], probe=header["probe"],
                           peak_reserved=records[-1]["peak_reserved_bytes"], arms=arms))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("tokens","prices","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--extra-prices", type=Path)
    args=parser.parse_args()
    price_files=[args.prices]+([args.extra_prices] if args.extra_prices else [])
    tables={sha(p):json.loads(p.read_bytes()) for p in price_files}
    for table in tables.values():
        verify_prices(table)
    complete_table = tables[sha(price_files[-1])]
    root=Path("evidence/207")
    result=summarize(args.runs,root/"trace-prompts.json",args.tokens,root/"ouro-prefill-deadline-bound.json",tables,complete_table)
    args.output.write_text(json.dumps(dict(prices_sha256=list(tables),runs=result),indent=2,allow_nan=False)+"\n")
