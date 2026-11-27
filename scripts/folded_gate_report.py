"""Price frozen temporal readouts, including the validation-selected zero action."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest,read
from quantized_membership_report import at_budget,summarize
from source_additivity import min_cost


def main(args):
    cap,fit=read(args.capture),read(args.fit)
    if (cap[-1]["kind"]!="complete" or fit[-1]["kind"]!="complete"
            or fit[-1]["rows_sha256"]!=digest(args.rows) or fit[0]["hashes"].get(str(args.capture))!=digest(args.capture)):
        raise ValueError("incomplete capture or readout")
    r=np.load(args.rows,allow_pickle=False)
    ref=np.load(args.quant_rows,allow_pickle=False)
    old=json.loads(args.quant_report.read_text())
    if (old["hashes"].get(str(args.quant_rows))!=digest(args.quant_rows)
            or cap[0]["hashes"].get(str(args.protocol))!=digest(args.protocol)):
        raise ValueError("quantized reference or protocol changed")
    dims=cap[0]
    hidden,sketch,width,pad=(dims[k] for k in ("hidden","sketch_width","gate_width","padded"))
    # Compact int32 indices, BF16 signs, separate BF16 gate reads and FP32 accumulator updates.
    hashing=4*(pad*6+width*2+sketch*8)
    base=old["prices"]["merged_q4_phase"]
    extra=2*hidden*sketch+8*sketch+4*hidden+hashing
    nominal={"base":base,"lens":base,"last":base+extra,"temporal":base+extra,"shifted":base+extra}
    chosen={x["arm"]:x for x in fit if x["kind"]=="fit"}
    physical={a:base if a=="base" or chosen["temporal" if a=="shifted" else a]["chosen_step"]==0
              else nominal[a] for a in nominal}
    lookup={(d,int(i),int(t)):j for j,(d,i,t) in enumerate(zip(r["domain"],r["document"],r["position"],strict=True))}
    idx=np.array([lookup[d,int(i),int(t)] for d,i,t in zip(ref["domain"],ref["document"],ref["position"],strict=True)])
    selected={k:r[k][idx] for k in r.files}
    if not np.array_equal(selected["teacher_top"],ref["teacher_top"]):
        raise ValueError("eight-loop teacher mismatch")
    domains={}
    for d in ("wiki_test","pg19"):
        full=summarize(r,d,r["teacher_top"])
        panel=summarize(selected,d,selected["teacher_top"])
        prior=old["domains"][d]["metrics"]
        names=[n for n in prior if n in old["prices"] and "oracle" not in n and not n.startswith("ideal")]
        stats=prior|panel
        costs=old["prices"]|physical
        controls=names+["lens","last"]
        frontier=sorted((costs[n],stats[n]["kl"]) for n in controls)
        kl,nll=at_budget(physical["temporal"],controls,costs,stats)
        equivalent=min_cost(panel["temporal"]["kl"],frontier)
        domains[d]=dict(all_held=full,matched_panel=panel,positions=int((selected["domain"]==d).sum()),
             equivalent_bytes=equivalent,same_kl_ratio=equivalent/physical["temporal"],
             equal_budget_control_kl=kl,equal_budget_control_nll=nll,
             extra_bytes_for_1_15=equivalent/1.15-physical["temporal"])
    print(json.dumps(dict(revision=cap[0]["revision"],wiki_revision=cap[0]["wiki_revision"],
        hashes={str(p):digest(p) for p in (args.capture,args.fit,args.rows,args.quant_rows,args.quant_report,args.protocol,Path(__file__))},
        domains=domains,active_price=nominal,selected_price=physical,
        bytes=dict(dense_temporal=2*hidden*sketch,normalization=8*sketch+4*hidden,sketch=hashing),
        fits=chosen),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","fit","rows","quant_rows","quant_report","protocol"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
