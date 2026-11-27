"""Necessary work and serial depth for finishing native requests by a real device handback."""

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


ROOT = Path("evidence")
MANIFEST = ROOT / "207/trace-prompts.json"
CLOCK = ROOT / "207/ouro-edf-stretch2.jsonl"
INCUMBENT = ROOT / "216/open.jsonl"
CORE = ROOT / "214/entry-clocks.json"
HEAD = ROOT / "215/schedule-budget.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@dataclass(frozen=True)
class Offer:
    row: int
    depth: int
    cap: int
    arrival: int
    release: int
    first_due: int
    gap: int


def window():
    clock = records(CLOCK)
    manifest = {r["row"]: r for r in json.loads(MANIFEST.read_bytes())["requests"]}
    served = {r["row"]: r["start_ns"] for r in clock if r["kind"] == "served"}
    arrivals = [r for r in clock if r["kind"] == "arrival" and 14119 <= r["row"] <= 14130]
    origin = arrivals[0]["external_ns"]
    offers = []
    for r in arrivals:
        row = manifest[r["row"]]
        offers.append(Offer(r["row"], row["ouro_depth"], row["output_budget"], r["external_ns"]-origin,
                            max(r["external_ns"], served[14119])-origin, r["ttft_due_ns"]-origin,
                            r["itl_limit_ns"]))
    assert [o.row for o in offers] == list(range(14119, 14131))
    return offers, served[14131]-origin


def price_table(menu, maximum=64):
    # A useful width may buy a wider batch or serially purchase multiple narrower batches.
    menu = [(int(k), v) for k, v in menu.items()]
    price = [0]
    for n in range(1, maximum+1):
        price.append(min(t + price[max(0, n-w)] for w, t in menu))
    return price


@cache
def dual(prices):
    """Integer vertices (a,b,d) of the nonnegative work/pass price polygon."""
    width = len(prices)-1
    candidates = [(0, min(prices[1:]), 1)]
    # Include all horizontal-axis intersections and every pair of price lines.
    candidates.extend((prices[w], 0, w) for w in range(1, width+1))
    for v,w in combinations(range(1, width+1), 2):
        a, den = prices[w]-prices[v], w-v
        candidates.append((a, prices[v]*den-a*v, den))
    return tuple((a,b,d) for a,b,d in candidates if a >= 0 and b >= 0
                 and all(a*w+b <= d*prices[w] for w in range(1, width+1)))


def gold(paths):
    known = {r["row"]: {"words": r["words"], "complete": True, "reads": []}
             for r in records(INCUMBENT) if r["kind"] == "served"}
    for path in paths:
        for r in records(path):
            if r["kind"] not in ("native", "prefix"):
                continue
            rid = r["row"]
            if rid in known:
                prev = known[rid]
                overlap = min(len(prev["words"]), len(r["words"]))
                if prev["words"][:overlap] != r["words"][:overlap]:
                    raise ValueError(f"native prefix disagrees for {rid}")
                if len(prev["words"]) > len(r["words"]) or (r["kind"] == "prefix" and prev["complete"]):
                    continue
            known[rid] = dict(words=r["words"], complete=r.get("complete", False), reads=r.get("reads", []))
    return known


def lane(offer, end, entry, unknown, source):
    words, reads = entry.get("words", []), entry.get("reads", [])
    count = len(words) if entry.get("complete") else (offer.cap if unknown == "cap" else max(1,len(words)))
    if not 1 <= count <= offer.cap or len(reads) > max(0,len(words)-1):
        raise ValueError("invalid observed native length or suffix read alignment")
    m = count-1
    dues = [min(end, offer.first_due+i*offer.gap) for i in range(1,m+1)]
    heights = [0] if not m else [0, offer.depth]
    for i in range(m-1):
        if source == "native":
            step = offer.depth
        elif source == "given":
            step = 0
        else:
            step = 1
            if i < len(reads):
                step = 1+reads[i].index(words[i+1])
        heights.append(heights[-1]+step)
    return dues, heights


def analyze(offers, end, known, price, source, k, unknown):
    lanes = [lane(o, end, known.get(o.row, {}), unknown, source) for o in offers]
    ends = sorted({end} | {due for dues,_ in lanes for due in dues}, reverse=True)
    # At a cutoff count only output successors already due. They may have been buffered.
    demand = []
    for dues, heights in lanes:
        demand.append([(bisect_right(dues,t), heights[bisect_right(dues,t)]) for t in ends])
    active = [i for i,(dates,_) in enumerate(lanes) if dates]
    forbidden = {}
    for size in range(1,len(active)+1):
        vertices = dual(tuple(price[:min(64, size*k)+1]))
        for subset in combinations(active,size):
            mask = sum(1<<i for i in subset)
            if any(mask & bad == bad for bad in forbidden):
                continue
            start = min(offers[i].release for i in subset)
            for col,t in enumerate(ends):
                if t <= start:
                    break
                cells = sum(offers[i].depth*demand[i][col][0] for i in subset)
                passes = max(demand[i][col][1] for i in subset)
                witness = next(((a,b,d) for a,b,d in vertices if a*cells+b*passes>(t-start)*d),None)
                if witness:
                    forbidden[mask] = dict(rows=[offers[i].row for i in subset], start_ns=start, due_ns=t,
                                           cells=cells,passes=passes,work_pass_price=witness)
                    break
    allowed = [m for m in range(1,1<<len(offers),2) if not any(m&bad==bad for bad in forbidden)]
    best = max((m.bit_count() for m in allowed), default=0)
    sets = [[o.row for i,o in enumerate(offers) if m & (1<<i)] for m in allowed if m.bit_count()==best]
    return dict(max_requests=best, maximum_candidate_sets=sets, minimal_exclusions=list(forbidden.values()))


def build(paths):
    offers,end = window()
    known = gold(paths)
    prices = price_table(json.loads(CORE.read_bytes())["price_menus_ns"]["bare_core"])
    panels = {}
    for unknown in ("early", "cap"):
        panels[unknown] = {}
        for source,k in [("native",1),("shallow",2),("given",2),("shallow",4),("given",4),
                         ("shallow",8),("given",8),("shallow",64),("given",64)]:
            panels[unknown][f"{source}_{k}"] = analyze(offers,end,known,prices,source,k,unknown)
    return dict(sources={str(p):digest(p) for p in [MANIFEST,CLOCK,INCUMBENT,CORE,HEAD,*paths]},
                device_handoff_ns=end, offers=[vars(o) for o in offers],
                observed={r:dict(words=len(v["words"]),complete=v["complete"],suffix_decisions=len(v["reads"]))
                          for r,v in known.items()}, panels=panels,
                scope="Price-model necessary conditions only. All 12 count, 14119 required, free prompt and heads. "
                      "Unobserved suffix draws are favorable. Cap is a sensitivity when EOS is unknown.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("gold",type=Path,nargs="*")
    args = parser.parse_args()
    result=build(args.gold)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    for case,panels in result["panels"].items():
        print(case,{k:(v["max_requests"],len(v["maximum_candidate_sets"])) for k,v in panels.items()})
