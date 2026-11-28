"""Check the Floodgates price witnesses directly against the public proposals and native streams."""

import argparse
from fractions import Fraction
from functools import cache
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import CORE, digest
from elastic_arrival_schedule import costs, load_refs, prefill_prices
from elastic_entry_sources import LOGS


ROOT = Path("evidence/219")
PACKET = 13
CAP = 64
NS = 10**9


def public_inputs(refs):
    hits, context, controls = {}, {}, {}
    for path in (ROOT / "public-drafts.jsonl", ROOT / "public-remaining.jsonl"):
        data = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert data[-1]["kind"] == "complete"
        for row in data:
            kind = row["kind"]
            if kind == "setup":
                for source, sha in row["sources"].items():
                    if Path(source).is_file():
                        assert digest(Path(source)) == sha
                continue
            if "row" not in row:
                continue
            rid = row["row"]
            gold = refs[rid]["words"]
            if kind == "context":
                assert rid not in hits and row["words"] == len(gold) and refs[rid]["complete"]
                hits[rid], context[rid] = [], row
            elif kind == "proposals":
                assert len(hits[rid]) == row["first"]
                for words, probs in zip(row["ids"], row["probabilities"], strict=True):
                    assert len(words) == len(probs) == PACKET-1 and all(0 <= p <= 1 for p in probs)
                    index = len(hits[rid])+1
                    count = 0
                    for predicted, target in zip(words, gold[index:]):
                        if predicted != target:
                            break
                        count += 1
                    hits[rid].append(count)
            elif kind == "row_complete":
                assert row["anchors"] == len(hits[rid]) == len(gold)-1
            elif kind == "native_prefix_control":
                assert row["paid_snapshot"] == row["paid_author_single"]
                controls.setdefault(rid, {})["paid_vs_cpu_top1"] = sum(
                    a == b for a,b in zip(row["paid_snapshot"], row["cpu_context"], strict=True))
            elif kind == "future_control":
                assert row["equal_ids_and_confidences"] and row["equal_prefix_kv_tensors"] == 48
                controls.setdefault(rid, {})["masked_suffix_positions"] = row["altered_positions"]
    stats = {rid: dict(depth=context[rid]["depth"], mode=context[rid]["mode"], anchors=len(h),
                       first_correct=sum(x > 0 for x in h), matching_prefix_total=sum(h))
             for rid,h in sorted(hits.items())}
    for rid, ref in refs.items():
        if not ref["complete"]:
            hits[rid] = [min(PACKET-1, len(ref["words"])-i-1) for i in range(len(ref["words"])-1)]
    assert set(refs) == set(hits)
    return hits, stats, controls


def tariffs():
    raw = {int(w): t for w,t in json.loads(CORE.read_bytes())["price_menus_ns"]["bare_core"].items()}
    # Unbounded minimum cost to cover two demands. Each physical graph buys an
    # allocation of whole draft packets and regular positions within its width.
    buys = [(k, w-PACKET*k, t) for w,t in raw.items() for k in range(w//PACKET+1)]
    table = {}
    for drafts in range(CAP//PACKET+1):
        for positions in range(CAP+1):
            if drafts == positions == 0:
                table[drafts, positions] = 0
                continue
            table[drafts, positions] = min(
                t + table[max(0,drafts-k), max(0,positions-p)]
                for k,p,t in buys if (drafts and k) or (positions and p))
    return table


def check_work(report, tariff):
    maxima = {}
    for label, depths in report["panels"].items():
        active = int(label)
        for label_r, panel in depths.items():
            depth = int(label_r)
            ratio = Fraction(panel["plain_allowed_bound"])
            potential = Fraction(panel["plain_allowed_potential_ns"])
            assert potential <= 0
            count = 0
            for d in range(min(active,CAP//PACKET)+1):
                for v in range(active-d+1):
                    for w in range(v, min(v*PACKET, CAP-d*PACKET)+1):
                        if not d and not w:
                            continue
                        split = tariff[d,0] + tariff[0,w]
                        assert split <= ratio*tariff[d,w] + potential*(v-depth*d)
                        count += 1
            assert count == panel["enumerated"]
            maxima[f"{active}/{depth}"] = float(ratio)
    return maxima


def solo_reach(o, end, prefill, h, head, price, terminal_only):
    n = len(h)
    start = o.release+prefill
    ready = [start if start <= min(end,o.first_due) else None]
    for j in range(1,n+1):
        best = None
        for i in range(max(0,j-PACKET),j):
            size = j-i
            if ready[i] is None or size > h[i]+1:
                continue
            duration = o.depth*price[0,size]+head[size]
            if size > 1:
                duration += price[1,0]+head[PACKET]
            t = ready[i]+duration
            deadline = min(end,o.first_due+(n if terminal_only else i+1)*o.gap)
            if t <= deadline and (best is None or t < best):
                best = t
        ready.append(best)
    return max((j+1 for j,t in enumerate(ready) if t is not None), default=0)


def minimum_credit(h, depth, weights, floor):
    work, visit, draft, scalar = weights
    # Shortest path backwards across matching prefixes. This does not consume
    # the solver's stored frontier or assume acceptance at an unreached anchor.
    values = [0] * (len(h)+1)
    for i in reversed(range(len(h))):
        choices = []
        for k in range(1,min(h[i]+1,len(h)-i)+1):
            reads = k + (PACKET if k > 1 else 0)
            cost = (work*k*depth + visit*depth + draft*(k > 1))*NS + scalar*floor*reads
            choices.append(values[i+k]+cost)
        values[i] = min(choices)
    return Fraction(values[0],NS)


def check_proof(group, proof, hits, prices, floor):
    work,visit,draft,scalar = proof["weights"]
    assert all(x >= 0 for row in proof["weights"] for x in row)
    demand = sum(minimum_credit(hits[r["row"]], r["depth"], w, floor) + Fraction(w[3]*r["prefill"],NS)
                 for r,w in zip(group, zip(work,visit,draft,scalar,strict=True),strict=True))

    @cache
    def core_rate(active):
        # Knapsack over requests; independently enumerate every permitted per-lane width.
        credits = {(0,0):0}
        for i in active:
            choices = [(1,0,draft[i])] + [(0,k,visit[i]+k*work[i]) for k in range(1,PACKET+1)]
            updated = credits.copy()
            for (d,w),value in credits.items():
                for dd,dw,score in choices:
                    key = d+dd,w+dw
                    if PACKET*key[0]+key[1] <= CAP:
                        updated[key] = max(updated.get(key,0),value+score)
            credits = updated
        return max((Fraction(v,prices[k]) for k,v in credits.items() if k != (0,0)), default=Fraction(0))

    cuts = sorted({r[k] for r in group for k in ("release","first_due","begin","end")})
    supply = Fraction(0)
    for begin,finish in zip(cuts,cuts[1:]):
        active = tuple(i for i,r in enumerate(group) if r["begin"] <= begin and finish <= r["end"])
        overhead = [scalar[i] for i,r in enumerate(group) if i in active or
                    (r["release"] <= begin and finish <= r["first_due"])]
        supply += (finish-begin)*max(core_rate(active),Fraction(max(overhead,default=0),NS))
    assert demand == Fraction(proof["demand"]) and supply == Fraction(proof["supply"]) and demand > supply


def check_panel(label, panel, offers, end, estimates, head, hits, prices):
    terminal_only = label.endswith("_terminal_only")
    pref = prefill_prices("paid_guest" if label.startswith("paid_guest") else "dev", estimates)
    local_head = [0]*len(head) if terminal_only else head
    floor = min(t//w for w,t in enumerate(local_head) if w)
    assert floor == panel["head_floor_ns"]
    rows = {r["row"]:r for r in panel["rows"]}
    singles = {x["row"]:x["reachable_words"] for x in panel["single_lane_excluded"]}
    for o in offers:
        r = o.row
        reach = solo_reach(o,end,pref[r],hits[r],local_head,prices,terminal_only)
        if r in singles:
            assert reach == singles[r] and reach < len(hits[r])+1
        else:
            assert reach == len(hits[r])+1 and rows[r]["successors"] == len(hits[r])
            assert (rows[r]["depth"],rows[r]["prefill"],rows[r]["release"],rows[r]["first_due"],
                    rows[r]["begin"],rows[r]["end"]) == (o.depth,pref[r],o.release,o.first_due,
                    o.release+pref[r],min(end,o.first_due+len(hits[r])*o.gap))
    forbidden = [frozenset([r]) for r in singles]
    for x in panel["exclusions"]:
        check_proof([rows[r] for r in x["rows"]], x["proof"], hits, prices, floor)
        forbidden.append(frozenset(x["rows"]))
    possible = []
    tested = 0
    for count in range(1,len(offers)+1):
        current = []
        for rest in combinations([o.row for o in offers[1:]],count-1):
            group = (offers[0].row,*rest)
            tested += 1
            if all(not f.issubset(group) for f in forbidden):
                current.append(list(group))
        if current:
            possible = current
    assert possible == panel["largest_unexcluded"] and len(possible[0]) == panel["upper"]
    return dict(upper=panel["upper"], solo_exclusions=len(singles), group_certificates=len(panel["exclusions"]),
                cohorts_checked=tested, possible_at_upper=possible)


def check_service(label, panel, offers, end, estimates, head, hits, prices):
    pref = prefill_prices(label,estimates)
    by_id = {o.row:o for o in offers}
    checked = {}
    for run in panel["online"]:
        if "actions" not in run:
            continue
        pending,paid,visits,ready = {},{},{},{}
        last,commits = 0,0
        for action in run["actions"]:
            t,u = action["begin"],action["end"]
            assert last <= t < u
            last = u
            if action["kind"] == "prefill":
                r = action["row"]
                assert r not in ready and t >= by_id[r].release and u-t == pref[r]
                ready[r],visits[r] = [u],0
                continue
            drafts,valid = action["drafts"],action["verifies"]
            verifying = [r for r,v,w in valid]
            assert not set(drafts).intersection(verifying) and len(set(verifying)) == len(valid)
            assert len(set(drafts)) == len(drafts)
            if run["policy"] == "separate_edf":
                assert not (drafts and valid)
            heads = len(drafts)*PACKET + sum(w for r,v,w in valid if v == by_id[r].depth)
            assert heads == action["head_rows"] and u-t == prices[len(drafts),sum(w for r,v,w in valid)] + head[heads]
            for r in drafts:
                assert visits[r] == 0 and r not in paid
                paid[r] = len(ready[r])-1
            expected = []
            for r,v,w in valid:
                assert visits[r]+1 == v <= by_id[r].depth
                if v == 1:
                    pending[r] = w
                assert pending[r] == w
                visits[r] = v
                if w > 1:
                    assert paid[r] == len(ready[r])-1
                if v == by_id[r].depth:
                    i = len(ready[r])-1
                    matched = min(w-1,hits[r][i])
                    take = min(matched+1,len(hits[r])-i)
                    expected.append([r,i+1,matched,take])
                    ready[r].extend([u]*take)
                    visits[r] = 0
                    paid.pop(r,None)
                    commits += take
            assert action["committed"] == expected
        assert max(last,offers[-1].release) == run["end_ns"]
        for client in run["clients"]:
            r = client["row"]
            o = by_id[r]
            due,delivered,last_count,peak = o.first_due,[],0,0
            for index,t in enumerate(ready[r]):
                while last_count < index and due <= t:
                    delivered.append(due)
                    last_count += 1
                    due += o.gap
                queued = index+1-last_count
                peak = max(peak,queued)
                if t >= due or queued == 32:
                    delivered.append(t)
                    due,last_count = t+o.gap,last_count+1
            delivered.extend([ready[r][-1]]*(len(ready[r])-last_count))
            largest = max((b-a for a,b in zip(delivered,delivered[1:])),default=0)
            assert len(delivered) == len(hits[r])+1 == client["words"]
            assert (delivered[0],delivered[-1],largest,peak) == (
                client["first"],client["last"],client["max_gap_ns"],client["buffer"])
            assert client["passed"] == (delivered[0] <= o.first_due and largest <= o.gap and delivered[-1] <= end)
        assert sorted(run["passed"]) == sorted(c["row"] for c in run["clients"] if c["passed"])
        checked[run["policy"]] = dict(paid_actions=len(run["actions"]), native_successors=commits)
    return checked


def main(output):
    offers,end,estimates,_,head = costs()
    hits,stats,controls = public_inputs(load_refs(LOGS))
    prices = tariffs()
    work,service,cohorts = [json.loads((ROOT/name).read_bytes()) for name in
                            ("split-bound.json","public-service.json","block-envelope.json")]
    for report in (service,cohorts):
        assert all(digest(Path(k)) == v for k,v in report["sources"].items())
    assert work["sha256"] == digest(Path(work["source"])) and service["handback_ns"] == end
    bounds = {k:check_panel(k,v,offers,end,estimates,head,hits,prices) for k,v in cohorts["panels"].items()}
    clocks = {k:check_service(k,v,offers,end,estimates,head,hits,prices) for k,v in service["panels"].items()}
    # One verified block, exactly k useful outputs, at 1.15 times native single-token speed.
    allowed = {depth:{k:str(Fraction(20*k,23)*(depth*prices[0,1]+head[1])-depth*prices[0,k]-head[k])
                      for k in range(1,PACKET+1)} for depth in (4,8)}
    with output.open("x") as f:
        json.dump(dict(public_inputs=stats,observed_proposal_anchors=sum(v["anchors"] for v in stats.values()),
                       causal_controls=controls, closed_work_upper=check_work(work,prices),
                       standalone_draft_plus_head_ns=prices[1,0]+head[PACKET],
                       isolated_115_draft_plus_head_ceiling_ns=allowed,
                       cohort_upper=bounds, repriced_online_clocks=clocks), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
