"""Compare prompt-specific and other-document fits on temporally held-out positions."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(path):
    rows=read(path)
    setup=rows[0]
    arms=setup["arms"]
    books={}
    for fit in (r for r in rows if r["kind"]=="fit"):
        i=fit["i"]
        a,b=fit["train_positions"],fit["test_positions"]
        if (len(set(a))!=setup["train"] or len(set(b))!=setup["test"] or
                max(a)>=24576 or min(b)<28608 or max(b)>=32704):
            raise ValueError("invalid causal partition")
        outcomes=[r for r in rows if r["kind"]=="validation" and r["i"]==i]
        ref=next(r for r in outcomes if r["arm"]=="identity")
        book={"fit_seconds":fit["fit_seconds"],"load_seconds":fit["load_seconds"]}
        for who,idx in (("own",i),("other",1-i)):
            summary={}
            for r in (v for v in outcomes if v["fit_book"]==idx):
                if (len(r["squared_errors"])!=len(b) or len(r["readout_kl"])!=setup["readout"]
                        or len(r["top_matches"])!=setup["readout"]):
                    raise ValueError("missing held-out positions")
                summary[r["arm"]]=dict(relative_sse=sum(r["squared_errors"])/sum(ref["squared_errors"]),
                                       intermediate_kl=mean(r["readout_kl"]),top=mean(r["top_matches"]))
            if set(summary)!=set(arms)|({"identity"} if who=="own" else set()):
                raise ValueError("missing control")
            book[who]=summary
        books[fit["name"]]=book
    if len(books)!=2:
        raise ValueError("need both hypothesized domains")
    own=[b["own"] for b in books.values()]
    eligible=[a for a in arms if all(b[a]["relative_sse"]<=.75 and
                b[a]["intermediate_kl"]<b["identity"]["intermediate_kl"] for b in own)]
    distinct=[a for a in ("phase","phase_product") if all(b[a]["relative_sse"]<=.9*min(
                b[c]["relative_sse"] for c in ("endpoint","state_product")) for b in own)]
    return dict(revision=setup["revision"],seconds=rows[-1]["seconds"],
                inversion_synthetic_sse=setup["synthetic_relative_sse"],books=books,
                eligible=eligible,distinct=distinct)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2))
