"""Erase all optional incumbent work before ruling out a sixth client from a booked order."""
import argparse
from copy import copy
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_insertion_clock import Beat, PANELS, Panel, inputs
from elastic_insertion_relax import fluid, one_loop
from elastic_whole_audit import public_clock
from elastic_whole_inputs import outcome


def trim(panel,lengths):
    contracted=copy(panel)
    contracted.beats=[]
    contracted.words={r:[] for r in panel.admitted}
    for op in panel.beats:
        rows=tuple(r for r in op.rows if len(contracted.words[r])<lengths[r])
        if not rows:
            continue
        emitted=tuple(r for r in op.emitted if r in rows)
        cost=(panel.pref[rows[0]] if op.kind=="prefill" else 4*panel.core[len(rows)]+panel.head[len(emitted)])
        assert cost<=op.end-op.begin
        for r in emitted:
            contracted.words[r].append(len(contracted.beats))
        contracted.beats.append(Beat(op.kind,rows,emitted,op.release,op.end-cost,op.end))
    clients=[]
    contracted.prior_limits={c["row"]:(c["first"],c["max_gap"]) for c in panel.rec["clients"]}
    for r,indices in contracted.words.items():
        assert len(indices)==lengths[r]
        ready=[contracted.beats[i].end for i in indices]
        _,client=public_clock(panel.by[r],ready)
        assert client["passed"]==(r in panel.protected)
        clients.append(dict(row=r,**client))
    contracted.rec=panel.rec|dict(clients=clients)
    return contracted


def main(relax,output):
    prior=json.loads(relax.read_bytes())["panels"]
    shared=inputs()
    panels={}
    for name in PANELS:
        p=Panel(name,shared)
        lengths={r:outcome(p.by[r],p.refs,"earliest") for r in p.admitted}
        contracted=trim(p,lengths)
        record=dict(minimum_lengths=lengths,original_beats=len(p.beats),minimum_beats=len(contracted.beats),modes={})
        for keep,fair in (("contract",False),("protect_prior_late",True)):
            short=fluid(one_loop(contracted),fair)
            long=prior[name][keep]["loop"]
            for r,quote in short.items():
                cap=long[str(r)]["max_fluid_ns"]
                assert cap is None or quote["max_fluid_ns"]>=cap
            record["modes"][keep]=short
        panels[name]=record
    with output.open("x") as f:
        json.dump(dict(source=digest(relax),panels=panels,scope="Remove every incumbent action after its earliest "
                       "EOS consistent with the real native tokens. Reprice all reduced widths and paid heads. "
                       "The retained relative work order is a projection of every allowed longer calendar. "
                       "Arbitrary idle, free splits and free new decode are allowed. For previously late clients "
                       "the optional fairness ceilings are the original public-cap times."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("relax",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.relax,args.output)
