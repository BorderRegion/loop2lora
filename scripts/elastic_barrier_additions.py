"""Try adding a real arrival to a six-client ordinary reservation by interleaving two native cohorts."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from elastic_insertion_clock import inputs
from elastic_insertion_cohorts import Groups
from elastic_insertion_reorder import prefill_orders
from elastic_whole_inputs import CAPACITY, event_writer, full_window, outcome, prices


def main(library, ordinary, quarter, output):
    refs, _, core, head, _, _, observed, _=inputs()
    offers=full_window(quarter,1)
    panel=SimpleNamespace(by={o.row:o for o in offers},pref=prices(offers,observed,"paid"),core=core,
                          head=head,capacity=json.loads(CAPACITY.read_bytes()),admitted=set(),protected=set(),
                          rec={"clients":[]})
    cohorts=Groups(panel,library,False)
    lengths={o.row:outcome(o,refs,"cap") for o in offers}
    previous=json.loads(ordinary.read_bytes())["panels"]
    groups={tuple(sorted(v["order"])) for key,v in previous.items() if key.startswith(f"q{quarter}/")
            and len(v["order"])==6}
    if quarter==3:
        groups.add((16110,16114,16125,16134,16145,16153))
    attempted=[]
    winners=[]
    with event_writer(output.with_name(output.stem+"-actions.jsonl.gz")) as log:
        pool=sorted(offers,key=lambda o:(panel.pref[o.row]+(lengths[o.row]-1)*(o.depth*core[1]+head[1]),
                                         o.row not in observed,o.row))
        for original in sorted(groups):
            for o in pool:
                if o.row in original:
                    continue
                wanted=set(original)|{o.row}
                if not next(prefill_orders(wanted,panel.by,panel.pref),None):
                    continue
                trial,counts=cohorts.find(wanted,lengths)
                attempted.append(dict(original=original,extra=o.row,counts=dict(counts),possible=trial is not None))
                if trial:
                    report,actions=trial
                    winners.append(dict(rows=sorted(wanted),size=len(wanted),
                                        same_request_prefill=sorted(wanted&set(observed)),
                                        completion={r:lengths[r] for r in wanted},clock=report))
                    for action in actions:
                        log.write(json.dumps([len(winners)-1,*action],separators=(",",":"))+"\n")
                    break
            if winners:
                break
    if not winners:
        output.with_name(output.stem+"-actions.jsonl.gz").unlink()
    with output.open("x") as f:
        json.dump(dict(quarter=quarter,trials=attempted,winners=winners,
                       scope="Hindsight cohort and order, fully priced native execution. Unobserved endings "
                             "are charged to the public cap. Unsearched candidates may also be feasible."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("library",type=Path)
    p.add_argument("ordinary",type=Path)
    p.add_argument("quarter",type=int,choices=(2,3))
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.library,args.ordinary,args.quarter,args.output)
