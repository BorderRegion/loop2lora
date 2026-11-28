"""Price how soon and how cheaply rejected suffixes must be identified on the four-client clocks."""

import argparse
from collections import Counter
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_role_audit import certificate
from elastic_role_clock import Edge, PPM, feasible, first_overlap, largest_tax
from elastic_source_information import GROUP, setup
from elastic_source_program import data, fee


def build(record,os,end,pref,plans,core,head,profiles,band,backend,delay,retained=None):
    edges=[]
    established={r:[] for r in GROUP}
    cursor=[-1]*len(GROUP)
    rows=[plans(r,m.partition("/")[0]) for r,m in zip(GROUP,record["modes"],strict=True)]
    ends=[{a.index:a.emitted for a in trace if a.kind=="block" and a.emitted} for trace in rows]
    counts={r:Counter() for r in GROUP}
    order=record["actions"]
    for j,(_,_,selected) in enumerate(order,1):
        d=[]
        plain=trim=h0=h1=pre=0
        for i in selected:
            r=GROUP[i]
            if cursor[i]==-1:
                pre=pref[r]
                edges.append(Edge(0,j,os[i].release+pre))
                established[r].append(j)
            else:
                a=rows[i][cursor[i]]
                if a.kind=="draft":
                    d.append(a.history)
                    counts[r]["paid_packets"]+=1
                    h0+=a.heads
                    h1+=a.heads
                else:
                    oldwidth=a.width
                    newwidth=oldwidth
                    if a.kind=="block" and a.level>delay:
                        newwidth=retained[r][a.index] if retained is not None else ends[i][a.index]
                        assert newwidth>=ends[i][a.index]
                    assert 1<=newwidth<=oldwidth
                    plain+=oldwidth
                    trim+=newwidth
                    h0+=a.heads
                    h1+=newwidth if a.kind=="block" and a.heads else a.heads
                    counts[r]["removed_target_cells"]+=oldwidth-newwidth
                    if a.kind=="block" and a.emitted:
                        counts[r]["emitted_by_blocks"]+=a.emitted
                        counts[r]["rejected_suffix_inputs"]+=oldwidth-a.emitted
                        counts[r]["removed_heads"]+=a.heads-(newwidth if a.heads else 0)
                    established[r].extend([j]*a.emitted)
            cursor[i]+=1
        f=fee(profiles,d,band)
        joint=bool(d and plain)
        assert backend!="split" or not joint
        baseline=pre+max(f,core[plain])+head[h0]
        cut=pre+max(f,core[trim])+head[h1]
        assert cut<=baseline
        edges.append(Edge(j-1,j,baseline,baseline-cut,len(d),int(joint)))
    n=len(order)+1
    upper={n-1:end}
    for o in os:
        outputs=established[o.row]
        first=n
        upper[first]=o.first_due
        for k,ready in enumerate(outputs):
            edges.append(Edge(ready,n,0))
            if k:
                edges.append(Edge(n-1,n,0))
                edges.append(Edge(n,n-1,-o.gap))
            if k>=31:
                edges.append(Edge(n-31,ready,0))
            n+=1
        upper[n-1]=end
    return (n,edges,upper),counts


def main(output,source):
    refs,tapes,shallow,panels,core,head,profiles,_=data()
    _,offers,end,_,pref=panels[0]
    os=[o for o in offers if o.row in GROUP]
    raw=json.loads(source.read_bytes())
    result={}
    for band,panel in raw["panels"].items():
        arms={}
        plans=setup(os,end,pref,refs,tapes,shallow,core,head,profiles,band)
        for backend in ("split","mix"):
            r=panel["same_choices_cut_at_start"][backend]
            if "actions" not in r:
                continue
            net,counts=build(r,os,end,pref,plans,core,head,profiles,band,backend,0)
            share,times,rejection=first_overlap(net)
            certificate(net,share,0,"packets",times)
            if share:
                certificate(net,share-1,0,"packets",reject=rejection)
            extra=largest_tax(net,PPM,"packets")
            certificate(net,PPM,extra["ns"],"packets",extra["feasible_clock_scaled_ns"])
            certificate(net,PPM,extra["ns"]+1,"packets",reject=extra["next_ns_rejection"])
            delays={}
            for stage in range(5):
                local,_=build(r,os,end,pref,plans,core,head,profiles,band,backend,stage)
                ok,proof=feasible(local,PPM)
                certificate(local,PPM,0,"packets",clock=proof if ok else None,reject=None if ok else proof)
                delays[stage]=dict(feasible=ok,witness=proof)
            arms[backend]=dict(rows=GROUP,counts=counts,dispatches=len(r["actions"]),
                               savings_ns=sum(e.saving for e in net[1]),minimum_savings_ppm=share,
                               feasible_clock_scaled_ns=times,one_ppm_below=rejection,
                               extra_per_paid_packet=extra,stage=delays)
        result[band]=arms
    with output.open("x") as f:
        json.dump(dict(source=digest(source),panels=result,
                       scope="Fixed causal source choices and dispatch order with an oracle rejected suffix. "
                       "Savings fractions refer to time eliminated by removing those particular rows at each tick."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("source",type=Path)
    a=p.parse_args()
    main(a.output,a.source)
