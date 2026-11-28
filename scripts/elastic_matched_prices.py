"""Hold the seven paid clients fixed while replacing every prefill with a same-request observation."""
import argparse
from copy import copy
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_audit import audit_orders
from elastic_insertion_clock import Panel, inputs
from elastic_insertion_donor import GUEST
from elastic_insertion_order_bounds import order_cut
from elastic_insertion_reorder import prefill_orders
from elastic_whole_inputs import outcome


PREVIOUS=Path("evidence/224")
LATE=16122


def matched():
    shared=inputs()
    old=Panel("q3/history",shared)
    fresh=Panel("q3/fresh",shared)
    cohort=old.admitted|{GUEST}
    assert cohort=={16110,16114,16122,16125,16134,16145,16153}
    assert cohort<=shared[-2].keys()
    p=copy(old)
    p.pref=fresh.pref
    return old,p,cohort,shared


def main(output):
    old,p,cohort,shared=matched()
    booked={r:dict(depth=p.by[r].depth,prompt=p.by[r].prompt,public_cap=p.by[r].cap,
                   release=p.by[r].release,due=p.by[r].first_due,gap=p.by[r].gap,
                   historical_prefill_ns=old.pref[r],historical_observed=r in shared[-3],
                   measured_prefill_ns=p.pref[r],measured_source=shared[-2][r][0][0],
                   earliest=outcome(p.by[r],p.refs,"earliest"),longest=outcome(p.by[r],p.refs,"cap"))
            for r in sorted(cohort)}
    orders=list(prefill_orders(cohort,p.by,p.pref))
    worlds={}
    for world in ("earliest","cap"):
        sizes={r:outcome(p.by[r],p.refs,world) for r in cohort}
        worlds[world]={str(w):[order_cut(p,order,sizes,w) for order in orders] for w in (1,13)}
    study=dict(orders=orders,worlds=worlds)
    audit=copy(p)
    audit.protected=cohort-{GUEST}
    check=audit_orders({str(GUEST):study},audit)
    with output.open("x") as f:
        json.dump(dict(parent=digest(PREVIOUS/"boundary-audit.json"),clients=booked,study=study,
                       independent_order_check=check,historical_late_excess_ns=old.by[LATE].release+old.pref[LATE]-old.by[LATE].first_due,
                       measured_wait_budget_ns=p.by[LATE].first_due-p.by[LATE].release-p.pref[LATE],
                       scope="Same seven request IDs and all 48 external arrival timestamps. Other 41 are refused. "
                             "All seven fresh first-token prices were directly observed at least once. "
                             "Null cuts are unresolved, arbitrary other request cohorts are outside this test."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
