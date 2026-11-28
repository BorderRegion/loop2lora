"""Search for ordinary CDB witnesses by freely interleaving two booked native cohorts."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_align import Aligner, native_program, pack, pay
from elastic_insertion_clock import PANELS, Panel, inputs
from elastic_insertion_reorder import booked_order, client_clock, contracts, drain_failed, prefill_orders
from elastic_whole_inputs import event_writer


def unpack(path, clock, a, b, panel):
    result=[]
    i=j=0
    for bit,end in zip(path,clock,strict=True):
        ops=[]
        if bit&1:
            ops.append(a[i])
            i+=1
        if bit&2:
            ops.append(b[j])
            j+=1
        if ops[0].kind==0:
            assert len(ops)==1
            r,=ops[0].members
            result.append(["prefill",end-panel.pref[r],end,r])
        else:
            rows=[r for op in ops for r in op.members]
            duration=4*panel.core[len(rows)]+panel.head[sum(op.heads for op in ops)]
            result.append(["core",end-duration,end,rows])
    assert i==len(a) and j==len(b)
    return result


class Groups:
    def __init__(self,panel,lib,fair):
        self.p=panel
        self.dp=Aligner(lib,panel)
        self.failed=set(panel.admitted-panel.protected)
        self.soft=contracts(panel,fair)
        self.fair=fair
        self.programs=lru_cache(maxsize=320)(self.make_programs)

    def make_programs(self,key):
        p=self.p
        lengths=dict(key)
        programs={}
        for order in prefill_orders(set(lengths),self.soft,p.pref):
            for late in (False,True):
                actions=booked_order(p,order,self.soft,lengths,late)
                if actions is None:
                    continue
                pattern=tuple((op[0],tuple(op[3]) if op[0]=="core" else op[3]) for op in actions)
                if pattern in programs:
                    continue
                ops=native_program(actions,p,self.soft,4)
                programs[pattern]=(ops,pack(ops))
                if len(programs)>=3:
                    return list(programs.values())
        return list(programs.values())

    def find(self,wanted,lengths):
        p=self.p
        compt=set(wanted)|(self.failed if self.fair else set())
        ctr={r:self.soft[r] for r in compt}
        inside={r:lengths[r] for r in compt}
        tries=Counter()
        for first in combinations(sorted(compt),len(compt)//2):
            second=tuple(sorted(compt-set(first)))
            if len(first)==len(second) and first>second:
                continue
            l=self.programs(tuple((r,lengths[r]) for r in first))
            rhs=self.programs(tuple((r,lengths[r]) for r in second))
            for (a,aa) in l:
                for (b,bb) in rhs:
                    tries["alignments"]+=1
                    path=self.dp.path(aa,bb,4,1)
                    if path is None:
                        continue
                    tries["absolute_paths"]+=1
                    ret=pay(path,a,b,p,4,1,ctr,inside)
                    if ret is None:
                        continue
                    _,clock=ret
                    actions=unpack(path,clock,a,b,p)
                    if not self.fair:
                        drain_failed(actions,self.failed,p,lengths)
                    rec=client_clock(actions,p,lengths,self.soft)
                    assert all(rec["clients"][r]["passed"] for r in wanted)
                    assert not self.fair or all(rec["clients"][r]["first"]<=self.soft[r].first_due and
                            rec["clients"][r]["max_gap"]<=self.soft[r].gap for r in self.failed)
                    rec.update(first=first,second=second)
                    return (rec,actions),tries
        return None,tries


def main(lib,old,output):
    shared=inputs()
    previous=json.loads(old.read_bytes())["panels"]
    panels={}
    with event_writer(output.with_name("cohorts-actions.jsonl.gz")) as log:
        for name in PANELS:
            p=Panel(name,shared)
            for fair in (True,False):
                mode="protect_prior_late" if fair else "background_tail"
                if not fair and not (p.admitted-p.protected):
                    panels[name+"/"+mode]={"same_as":name+"/protect_prior_late"}
                    continue
                groups=Groups(p,lib,fair)
                records={}
                for o in p.offers:
                    r=o.row
                    if r in p.admitted or str(r) in previous[name][mode]:
                        continue
                    wanted=p.protected|{r}
                    sizes={i:p.by[i].cap for i in (p.admitted|{r})}
                    actual={i:len(p.refs[i]["words"]) if i in p.refs and p.refs[i]["complete"] else n for i,n in sizes.items()}
                    trials=[("public",sizes)]
                    if actual!=sizes:
                        trials.append(("native_complete",actual))
                    tallies=Counter()
                    records[r]={"attempts":tallies}
                    for world,lengths in trials:
                        ret,count=groups.find(wanted,lengths)
                        tallies.update(count)
                        if ret:
                            rec,act=ret
                            records[r].update(world=world,**rec)
                            log.write(json.dumps([name,mode,[r],world,act],separators=(",",":"))+"\n")
                            break
                panels[name+"/"+mode]=records
    with output.open("x") as f:
        json.dump(dict(source=digest(old),panels=panels,scope="Discrete lower witnesses with hindsight cohorts "
                       "and tariffs. A missing witness is inconclusive. In each successful trace the ordinary "
                       "device pays every prefill, native Core and head, including previously failed work."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ("lib","old","output"):
        cli.add_argument(f,type=Path)
    args=cli.parse_args()
    main(args.lib,args.old,args.output)
