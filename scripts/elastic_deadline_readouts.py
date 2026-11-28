"""Allow independent paid vocabulary-head dispatches and measure how much Core overlap remains necessary."""
import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_deadline_graph import FlexibleCalendars, graph
from elastic_deadline_physics import Prices
from elastic_deadline_programs import DRIVERS, evidence


def main(library,fixed,output):
    p,order,_,offers=evidence()
    graphs=[graph(p.by[r],offers[r],offers[r]["horizon"],detached=True) for r in DRIVERS]
    solver=FlexibleCalendars(p,library,fixed)
    checks={}
    def test(percent):
        solver.tariffs=Prices(p,percent,"pooled")
        rec=solver.solve(graphs,DRIVERS,order,True)
        checks[percent]=dict(possible=rec["possible"],visited=rec["visited"])
        return rec
    low,high=0,100
    zero=test(low)
    full=test(high)
    assert full["possible"]
    if zero["possible"]:
        high=0
        witness=zero
    else:
        witness=full
        while high-low>1:
            mid=(high+low)//2
            tried=test(mid)
            if tried["possible"]:
                high,witness=mid,tried
            else:
                low=mid
    with output.open("x") as f:
        json.dump(dict(source=digest(Path("evidence/226/physics.json")),minimum_integer_percent=high,
                       checks=checks,boundary=witness,ideal=full,scope="The two Core roles can be serialized. "
                       "Ready paid heads of either role can be issued later and pooled across requests, including "
                       "in dispatches containing unrelated Core work. Other four decode streams remain free."),
                  f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("library","fixed","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    main(args.library,args.fixed,args.output)
