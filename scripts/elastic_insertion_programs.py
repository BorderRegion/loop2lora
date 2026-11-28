"""Price the full additional client using matching ordinary and mixed action sets."""
import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_align import Aligner, native_program, pack, pay, single_program
from elastic_insertion_clock import PANELS, Panel, inputs
from elastic_insertion_reorder import contracts
from elastic_whole_inputs import event_writer


def sources(panel,row):
    o=panel.by[row]
    n=len(panel.refs[row]["words"]) if row in panel.refs and panel.refs[row]["complete"] else o.cap
    for src in ("native","given2"):
        yield src,"public",o.cap
        if n!=o.cap:
            yield src,"native_complete",n
    if row in panel.tapes:
        yield "mask","native_complete",n


def main(lib,relax,output):
    shared=inputs()
    prior=json.loads(relax.read_bytes())["panels"]
    panels={}
    with event_writer(output.with_name("programs-actions.jsonl.gz")) as log:
        for name in PANELS:
            p=Panel(name,shared)
            dp=Aligner(lib,p)
            for fair in (False,True):
                keep="protect_prior_late" if fair else "contract"
                ctr={r:o for r,o in contracts(p,fair).items() if r in p.protected or (fair and r in p.admitted)}
                base=native_program(p.rec["actions"],p,ctr,1)
                left=pack(base)
                key=name+"/"+keep
                report={}
                for rstr,q in prior[name][keep]["loop"].items():
                    if not q["contiguous_cuts"]:
                        continue
                    r=int(rstr)
                    contract=ctr|{r:p.by[r]}
                    for src,world,n in sources(p,r):
                        child=single_program(p,p.by[r],n,src,contract,1)
                        right=pack(child)
                        lengths={i:p.by[i].cap for i in p.admitted}|{r:n}
                        for mode in ((0,1,2) if src=="mask" else (0,1)):
                            tag=f"{r}/{src}/{world}/{mode}"
                            path=dp.path(left,right,1,mode)
                            if path is None:
                                report[tag]={"status":"excluded_even_with_absolute_deadlines"}
                                continue
                            result=pay(path,base,child,p,1,mode,contract,lengths)
                            if result is None:
                                report[tag]={"status":"absolute_path_only"}
                                continue
                            summary,clock=result
                            report[tag]=dict(status="paid_calendar",**summary)
                            log.write(json.dumps([key,tag,path,clock],separators=(",",":"))+"\n")
                panels[key]=report
    with output.open("x") as f:
        json.dump(dict(source=digest(relax),panels=panels, scope="Modes 0/1/2 separate all work, share ordinary "
                       "verifier rows, or also ideally overlap a paid draft with target rows. Fixed incumbent "
                       "order. A two-word given block has privileged input. Mask proposals are archived model outputs. "
                       "Impossible first-token placements are excluded before this comparison."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("lib","relax","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    main(args.lib,args.relax,args.output)
