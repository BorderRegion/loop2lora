"""Give every readout zero price on the verified PackLoop dispatches, retaining Core work."""

import argparse
import json
from pathlib import Path

from elastic_block_report import read_log, sha
from elastic_copy_entry import audit_service
from elastic_entry_clock import WidthPrices


def main(output, paths):
    entry = Path("evidence/214/entry-clocks.json")
    old = json.loads(entry.read_bytes())
    menu = WidthPrices((int(w),ns) for w,ns in old["price_menus_ns"]["bare_core"].items())
    result = []
    for path in paths:
        data = read_log(path)
        if old["sources"][str(path)] != sha(path):
            raise ValueError("different measured dispatch")
        refs = [r for r in data if r["kind"]=="reference"]
        panel = next(p for p in old["panels"] if p["panel"]==data[0]["panel"])
        if panel["input_rows"] != [r["row"] for r in refs]:
            raise ValueError("unrelated deadlines")
        for offset, arm in enumerate(data):
            if arm["kind"]!="service" or arm["policy"]!="pipeline":
                continue
            audit_service(data,offset,refs)
            bare = [menu.cost(len(t["rows"]),1)[0] for t in arm["ticks"]]
            cdb = next(r for r in data if r["kind"]=="service" and r["order"]==arm["order"] and r["policy"]=="cdb")
            clients = []
            for s,(ref,(itl,ttft)) in enumerate(zip(refs,panel["limits"],strict=True)):
                ticks = [i for i,t in enumerate(arm["ticks"]) for slot,v,*_ in t["readouts"] if slot==s and v==3]
                if len(ticks)!=len(ref["words"])-1:
                    raise ValueError("missing measured receipt")
                gaps, free_last = [], []
                for p,q in zip([-1]+ticks,ticks):
                    gaps.append(sum(bare[p+1:q+1]))
                    free_last.append(sum(bare[p+1:q]))
                clocks = [sum(bare[:q+1]) for q in ticks]
                clients.append(dict(row=ref["row"],itl_ns=itl,ttft_ns=ttft,first_gap_ns=gaps[0],
                                    worst_gap_ns=max(gaps),violations=sum(g>itl for g in gaps),
                                    first_gap_last_pass_free_ns=free_last[0],free_last_worst_ns=max(free_last),
                                    violations_with_last_pass_free=sum(g>itl for g in free_last),
                                    head_start_needed_ns=max([0]+[c-i*itl for i,c in enumerate(clocks,1)])))
            result.append(dict(panel=panel["panel"],width=arm["shallow_width"],order=arm["order"],clients=clients,
                               passes=len(bare),actual_ns=arm["elapsed_ns"],cdb_ns=cdb["elapsed_ns"],
                               all_core_only_ns=sum(bare),cdb_to_core_only_ratio=cdb["elapsed_ns"]/sum(bare),
                               required_removal_ns_for_115=arm["elapsed_ns"]-(100*cdb["elapsed_ns"]//115)))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(entry_sha256=sha(entry),sources={str(p):sha(p) for p in paths},results=result,
                                     scope="Fixed dispatch, measured width-only bare-Core price model. "
                                           "Every vocabulary read, sampler, host dispatch and rejected read is free. "
                                           "Last-pass gift also allows intra-dispatch delivery."),indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("runs",nargs="+",type=Path)
    args = parser.parse_args()
    main(args.output,args.runs)
