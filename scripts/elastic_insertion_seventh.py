"""Find how much prefill a seventh customer can obtain on each certified six-customer ordinary calendar."""
import argparse
from collections import Counter
from copy import copy
import gzip
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_align import Aligner, Op, deadline, pack, pay, single_program
from elastic_insertion_clock import Beat, Panel, inputs
from elastic_insertion_clock_audit import check_quotes
from elastic_insertion_donor import GUEST
from elastic_insertion_notice import old_prefix
from elastic_insertion_relax import fluid
from elastic_whole_audit import public_clock
from elastic_whole_inputs import event_writer


def archives(base):
    with gzip.open(base/"donor-actions.jsonl.gz","rt") as f:
        _, choices, ends=next(x for x in map(json.loads,f) if x[0]=="q3/history/cap/fair/native/1")
    yield "ordinary_six",0,choices,ends
    with gzip.open(base/"notice-actions.jsonl.gz","rt") as f:
        cut,choices,ends=json.loads(next(f))
        assert next(f,None) is None
    yield "observed_arrival",cut,choices,ends


def six_panel(p,cut,choices,ends):
    seq,ctr,sizes,old,counts,_,_=old_prefix(p)
    cursor=[*counts[cut],0]
    beats=list(old[:cut])
    for mask,end in zip(choices,ends,strict=True):
        ops=[]
        for i,ss in enumerate(seq):
            if mask&(1<<i):
                ops.append(ss[cursor[i]])
                cursor[i]+=1
        rows=tuple(r for o in ops for r in o.members)
        output=tuple(r for o in ops for r in o.output)
        assert len(set(rows))==len(rows)
        first=ops[0].kind==0
        if first:
            assert len(ops)==1
        price=p.pref[rows[0]] if first else p.core[len(rows)]+p.head[len(output)]
        release=max(o.release for o in ops)
        assert end-price>=max(release,beats[-1].end if beats else 0)
        beats.append(Beat("prefill" if first else "core",rows,output,release,end-price,end))
    assert cursor==list(map(len,seq))
    out=copy(p)
    out.by=p.by|ctr
    out.admitted=set(sizes)
    out.protected=p.protected|{GUEST}
    out.beats=beats
    out.words={r:[i for i,b in enumerate(beats) if r in b.emitted] for r in sizes}
    clients=[]
    for r,slots in out.words.items():
        assert len(slots)==sizes[r]
        _,c=public_clock(out.by[r],[beats[i].end for i in slots])
        assert c["passed"]  # Includes the prior, explicitly weaker ceilings for the already-late client.
        clients.append(dict(row=r,**c))
    out.rec=dict(clients=clients)
    return out,sizes,ctr


def main(base,lib,output):
    p=Panel("q3/history",inputs())
    panels={}
    with event_writer(output.with_name("seventh-actions.jsonl.gz")) as log:
        for label,cut,choices,ends in archives(base):
            six,sizes,ctr=six_panel(p,cut,choices,ends)
            quotes=fluid(six,False)
            checked={str(r):q for r,q in quotes.items()}
            n,_=check_quotes(six,False,checked)
            assert n==len(p.offers)-len(sizes)
            old=[]
            seen=Counter()
            for b in six.beats:
                first=b.kind=="prefill"
                body=six.pref[b.rows[0]] if first else six.core[len(b.rows)]
                old.append(Op(0 if first else 1,0 if first else len(b.rows),0 if first else len(b.emitted),
                              body,b.release,deadline(b.emitted,seen,ctr),b.emitted,b.rows))
            candidates={}
            dp=Aligner(lib,six)
            for r,q in quotes.items():
                if not q["contiguous_cuts"]:
                    continue
                o=p.by[r]
                ints=ctr|{r:o}
                length=len(p.refs[r]["words"]) if r in p.refs and p.refs[r]["complete"] else o.cap
                for src,mode in [("native",1),("given2",1)]+([("mask",1),("mask",2)] if r in p.tapes else []):
                    child=single_program(p,o,length,src,ints,1)
                    path=dp.path(pack(old),pack(child),1,mode)
                    tag=f"{r}/{src}/{mode}"
                    if path is None:
                        candidates[tag]="excluded_with_absolute_deadlines"
                        continue
                    solution=pay(path,old,child,six,1,mode,ints,sizes|{r:length})
                    if solution is None:
                        candidates[tag]="absolute_only"
                    else:
                        rec,clock=solution
                        candidates[tag]=rec
                        log.write(json.dumps([label,tag,path,clock],separators=(",",":"))+"\n")
            panels[label]=dict(incumbents=sorted(sizes),real_six=sorted(six.protected),cuts=len(old)+1,
                               quotes=quotes,complete=candidates)
    with output.open("x") as f:
        json.dump(dict(source=digest(base/"notice.json"),panels=panels,
                       scope="Freeze the order of six ordinary successes and the already late seventh stream. "
                             "All 41 other arrivals are eligible. Give a prospective seventh success arbitrary prefill "
                             "splits and zero new decode. All incumbents can retime publication under the stored ceilings."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("base","lib","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.base,args.lib,args.output)
