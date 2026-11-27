"""Build the deployable Ouro row-price menu and estimate shallow acceptance on separate development inputs."""

import argparse
from functools import cache
import hashlib
import json
from pathlib import Path
from statistics import median


def band(margin):
    if margin <= .5:
        return 0
    return 2 if margin > 2 else 1


def build(args):
    cells = {}
    sources = []
    for path in args.curves:
        raw=path.read_bytes()
        records=[json.loads(line) for line in raw.splitlines()]
        header=records[0]
        if header["model"]!="ouro" or header["depth"] not in (4,8):
            raise ValueError("expected the shared Ouro core")
        if records[-1]["kind"]!="complete" and path.name!="ouro4-nine-longer.jsonl":
            raise ValueError("unregistered partial timing file")
        sources.append(dict(file=path.name,sha256=hashlib.sha256(raw).hexdigest()))
        for r in records:
            if r["kind"]!="price" or r["stage"]!="core":
                continue
            for mode,samples in r["event_host_ms"].items():
                if len(samples)<20 or len(samples)!=header["repeats"]:
                    raise ValueError("incomplete price cell")
                if r[mode+"_output_diff"] or r[mode+"_kv_diff"]:
                    continue
                w=r["logical_w"]
                m=w//r["positions_per_kv"]
                ns=round(1e6*median(sample[1] for sample in samples))
                key=(r["length"],m,w)
                if key not in cells or ns<cells[key]["ns"]:
                    cells[key]=dict(histories=m,positions=w,ns=ns,physical=r["physical_w"],
                                    mode=mode,policy=r["policy"],source=path.name)
    counts={mode:[[0,0] for _ in range(3)] for mode in ("greedy","sampling")}
    raw=args.calibration.read_bytes()
    refs=[json.loads(line) for line in raw.splitlines()]
    used=[]
    for r in refs:
        if r["kind"]!="request" or r["depth"]!=4 or r["row"] in args.exclude:
            continue
        if r["cache"]["changed_tensors"]:
            raise ValueError("calibration request did not reproduce native KV")
        for event in r["events"]:
            read=next(x for x in event["reads"] if x["depth"]==1)
            cell=counts[r["mode"]][band(read["margin"])]
            cell[0]+=int(read["proposal"]==event["actual"])
            cell[1]+=1
        used.append(r["row"])
    if any(not sum(n for _,n in bins) for bins in counts.values()):
        raise ValueError("missing calibration mode")
    lengths=sorted({l for l,_,_ in cells})
    return dict(scope="Eligible measured stage-price menu; round actual maximum history up to a measured "
                      "length. Ouro's two target depths share the physical Core. Missing natural widths "
                      "and differences from the serving implementation may inflate predicted slack.",
                sources=sources,panels=[dict(length=l,menu=[row for (length,_,_),row in sorted(cells.items())
                                                          if length==l]) for l in lengths],
                shallow=dict(source=args.calibration.name,sha256=hashlib.sha256(raw).hexdigest(),
                             used_rows=used,excluded=args.exclude,successes_and_totals=counts,
                             rule="One pseudo-success and one pseudo-failure per bin. Unknown parent scores "
                                  "use a neutral 0.5 for scheduling only."))


class SlotPrices:
    def __init__(self, data):
        self.panels={p["length"]:p["menu"] for p in data["panels"]}
        bins=data["shallow"]["successes_and_totals"]
        self.prob={mode:[(n+1)/(total+2) for n,total in cells] for mode,cells in bins.items()}

    def length(self, history):
        return next((l for l in sorted(self.panels) if l>=history),None)

    @cache
    def cost(self, length, histories, positions):
        if histories==positions==0:
            return 0
        return min(row["ns"]+self.cost(length,max(0,histories-row["histories"]),
                                      max(0,positions-row["positions"])) for row in self.panels[length])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--curves",nargs="+",required=True,type=Path)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--exclude",nargs="+",type=int,required=True)
    args=p.parse_args()
    with args.output.open("x") as out:
        json.dump(build(args),out,separators=(",",":"),allow_nan=False)
        out.write("\n")
