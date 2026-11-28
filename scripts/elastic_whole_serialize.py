"""Charge two separate role calls while following the causal mixed dispatcher on its virtual clock."""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_entry_wave import buffered_delivery
from elastic_source_program import fee
from elastic_whole_inputs import data, full_window


def replay(log, offers, gold, core, head, profiles, order, keep=None):
    done=extra=joint=0
    queue, aligned, graph={}, {}, set()
    beginnings=[]
    for e in log:
        if e[0]=="prefill":
            _,r,virtual,terminal=e
            if keep is not None and r not in keep:
                continue
            start=max(done, virtual if keep is None else offers[r].release)
            done=start+terminal-virtual
            queue[r]=[done]
            aligned[r]=[done]
            beginnings.append([r,virtual,start])
            continue
        _,virtual,terminal,all_ops=e
        ops=[v for v in all_ops if keep is None or v[0] in keep]
        if not ops:
            continue
        draft=[v for v in ops if v[1]=="draft"]
        target=[v for v in ops if v[1]!="draft"]
        d=fee(profiles,[v[4] for v in draft],"2048_tail")
        width=sum(v[2] for v in target)
        h_d=sum(v[3] for v in draft)
        h_t=sum(v[3] for v in target)
        assert all(v[-1]==0 for v in draft)
        f=d+head[h_d]
        p=core[width]+head[h_t]
        ideal=max(d,core[width])+head[h_d+h_t]
        assert f+p>=ideal
        if keep is None:
            assert terminal-virtual==ideal
        if d and width:
            joint+=1
            graph.update(tuple(sorted((a[0],b[0]))) for a in draft for b in target)
        start=max(done,virtual) if keep is None else done
        finish=start+(ideal if order=="ideal" else f+p)
        arrived=finish if order!="target_first" else start+p
        if keep is None:
            assert finish>=terminal
        for v in target:
            r=v[0]
            assert len(queue[r])-1==v[5]
            queue[r].extend([arrived]*v[-1])
            aligned[r].extend([max(terminal,arrived) if keep is None else arrived]*v[-1])
        extra+=f+p-ideal
        done=finish
    def clients(ready):
        result={}
        for r,when in ready.items():
            sent,peak=buffered_delivery(when,offers[r],32)
            gap=max((b-a for a,b in zip(sent,sent[1:])),default=0)
            passed=len(sent)==len(gold[r]["words"]) and sent[0]<=offers[r].first_due and gap<=offers[r].gap
            result[r]=dict(first=sent[0],max_gap=gap,last=sent[-1],peak=peak,words=len(sent),passed=passed)
        return result
    return dict(clients=clients(queue),aligned=clients(aligned),drain_ns=done,joint=joint,
                additional_role_time_ns=extra,edges=sorted(graph),prefill_start=beginnings)


def independent(rows,edges):
    for n in reversed(range(len(rows)+1)):
        for group in combinations(sorted(rows),n):
            if all(not (a in group and b in group) for a,b in edges):
                return list(group)


def main(folder,output):
    refs,tapes,core,head,profiles,_,_=data()
    archive=folder/"blocks-actions.jsonl.gz"
    service=folder/"blocks.json"
    policies=json.loads(service.read_bytes())["online"]
    result={}
    with gzip.open(archive,"rt") as f:
        for line in f:
            key,arm,log=json.loads(line)
            if not arm.endswith("/mix"):
                continue
            q,scale=key.split("/")[:2]
            offers={o.row:o for o in full_window(int(q[1:]),int(scale[1:])) if o.row in tapes}
            methods={order:replay(log,offers,refs,core,head,profiles,order)
                     for order in ("ideal","target_first","draft_first")}
            actual=policies[key][arm]["passed"]
            approved={r for r,c in methods["ideal"]["clients"].items() if c["passed"]}
            assert sorted(approved)==sorted(actual)
            edges=[(a,b) for a,b in methods["ideal"]["edges"] if a in approved and b in approved]
            guaranteed=independent(approved,edges)
            survivors={order:replay(log,offers,refs,core,head,profiles,order,approved)
                       for order in ("target_first","draft_first")}
            # For an independent set, induce the same original client-ready times by idling.
            for event in log:
                if event[0]=="tick":
                    types={v[1]=="draft" for v in event[3] if v[0] in guaranteed}
                    assert len(types)<=1
            result[key+"/"+arm]=dict(ordinary_virtual_clock=methods,survivors_only=survivors,
                                      native_passed=sorted(approved),surviving_mixed_edges=edges,
                                      independent_subset=guaranteed)
    with output.open("x") as f:
        json.dump(dict(panels=result,inputs={str(archive.name):digest(archive),service.name:digest(service)},
                       scope="All-client ordinary follows the same causal decisions at an emulated clock "
                             "that cannot run ahead of actual completed operations. Each role pays its own output "
                             "head. Survivors-only witnesses select the cohort in hindsight. Original arrivals are "
                             "retained; virtual-clock controls have identical information to the measured-price mixed replay."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.folder,args.output)
