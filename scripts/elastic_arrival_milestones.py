"""Test the last surviving four- and five-request sets against intermediate client deadlines."""

import argparse
import json
from pathlib import Path

from elastic_arrival_dual import check,epochs,frontier_spans,separator
from elastic_arrival_envelope import digest,gold,lane
from elastic_arrival_schedule import costs,prefill_prices


def obligations(cohort,end,known,pref,k,stride):
    rows=[]
    for o in cohort:
        dues,_=lane(o,end,known[o.row],"early","shallow")
        heights=frontier_spans(o,known[o.row],len(dues),k,"shallow",None)
        # Charge a prompt once. For coincident suffix deadlines only the largest prefix is needed.
        latest={due:m for m,due in enumerate(dues,1) if m==1 or m%stride==0 or m==len(dues)}
        for i,(t,m) in enumerate(latest.items()):
            rows.append(dict(row=o.row,release=o.release,first=o.first_due,due=t,work=o.depth*m,
                             span=heights[m],prefill=pref[o.row] if i==0 else 0))
    return rows


def main(args):
    offers,end,es,price,_=costs()
    known=gold(args.logs)
    dual=json.loads(args.base.read_bytes())["panels"]
    result=[]
    for label,k in (("paid_guest",2),("dev",3),("dev",4)):
        pref=prefill_prices(label,es)
        base=dual[label][f"live_shallow_{k}"]
        outcomes=[]
        for ids in base["maximum_candidate_sets"]:
            group=[o for o in offers if o.row in ids]
            cert=None
            for stride in (24,8):
                rows=obligations(group,end,known,pref,k,stride)
                cert=separator(rows,k,price)
                if cert:
                    left,right=check(rows,epochs(rows),k,price,cert["weights"])
                    assert left>right
                    break
            outcomes.append(dict(rows=ids,stride=stride,obligations=len(rows),certificate=cert))
        left=sum(o["certificate"] is None for o in outcomes)
        result.append(dict(label=label,live=k,parent_upper=base["max_requests"],still_possible=left,
                           resulting_upper=base["max_requests"]-int(left==0),groups=outcomes))
        print(label,k,len(outcomes),left,flush=True)
    args.output.write_text(json.dumps(dict(sources={str(p):digest(p) for p in [args.base,*args.logs]},
                           panels=result,scope="Each earlier output deadline adds a work and span requirement. "
                           "A pass can earn all applicable prefix credits on one slot of that request. "
                           "Unseparated sets remain unresolved."),separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    main(p.parse_args())
