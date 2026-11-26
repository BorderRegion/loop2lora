"""Count unique causal input prefixes and price matrix operations for the original ARC choices."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from logit_direction import digest, read


def extract(args):
    from arc_depth import prepare, SHA256
    import tokenizers
    from transformers import AutoTokenizer

    start = perf_counter()
    raw = read(args.arc)
    if digest(args.parquet)!=SHA256 or raw[0]["sha256"]!=SHA256 or raw[-1]["kind"]!="complete":
        raise ValueError("different ARC source")
    expected={r["id"]:r for r in raw if r["kind"]=="question"}
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,trust_remote_code=True,local_files_only=True)
    questions=prepare(tokenizer,args.parquet)
    with args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup",dataset_sha256=SHA256,data_revision=raw[0]["data_revision"],arc_sha256=digest(args.arc),
             tokenizer_sha256=digest(args.tokenizer/"tokenizer.json"),tokenizers=tokenizers.__version__)
        for q in sorted(questions,key=lambda v:v["id"]):
            prior=expected[q["id"]]
            if q["gold"]!=prior["gold"] or q["lengths"]!=prior["char_lengths"]:
                raise ValueError("different option identity")
            stem=q["start"]
            options=q["choices"]
            nodes={tuple(seq[stem:end]) for seq in options for end in range(stem+1,len(seq))}
            # Audit independently by inserting option tokens into a prefix tree.
            tree={}
            count=0
            for seq in options:
                branch=tree
                for token in seq[stem:-1]:
                    if token not in branch:
                        branch[token]={}
                        count+=1
                    branch=branch[token]
            if count!=len(nodes) or any(seq[:stem]!=options[0][:stem] for seq in options):
                raise ValueError("nonidentical shared prefix")
            identity=hashlib.sha256(json.dumps(options,separators=(",",":")).encode()).hexdigest()
            emit(kind="question",id=q["id"],gold=q["gold"],options=len(options),stem=stem,
                 lengths=[len(v)-stem for v in options],branch=count,full_inputs_sha256=identity)
        emit(kind="complete",questions=len(questions),seconds=perf_counter()-start)


def report(args):
    rows=read(args.rows)
    routes=read(args.routes)
    ledger=json.loads(args.ledger.read_text())["matrix_budget"]
    base=json.loads(args.core.read_text())
    if rows[-1]["kind"]!="complete" or rows[0]["arc_sha256"]!=digest(args.arc):
        raise ValueError("different ARC evidence")
    items={r["id"]:r for r in rows if r["kind"]=="question"}
    if len(items)!=len(routes) or len(items)!=1172 or set(items)!={r["id"] for r in routes}:
        raise ValueError("question count differs")
    four_correct=sum(r["four_correct"] for r in routes)
    net_gain=sum(r["change_in_correct"] for r in routes)
    if net_gain<=0:
        raise ValueError("the deeper target has no net task gain")
    pre=ledger["prelude_bytes"]
    core=base["core_matrix_bytes"]
    head=2*5280*65536
    block=(ledger["coda_and_head_bytes"]-head)//2
    kv=2*2*5280*5280
    if 2*block!=pre or 2*block+head!=ledger["coda_and_head_bytes"]:
        raise ValueError("different model shape")
    def price(r,compact,shared=True):
        if shared:
            u=r["stem"]+r["branch"]
            scored=1+r["branch"]
        else:
            u=r["options"]*(r["stem"]-1)+sum(r["lengths"])
            scored=sum(r["lengths"])
        coda=block*u+block*scored+kv*(u-scored) if compact else 2*block*u
        return pre*u,core*u,coda+head*scored
    counts=dict(stem=sum(q["stem"] for q in items.values()),branch=sum(q["branch"] for q in items.values()),
                scored=sum(1+q["branch"] for q in items.values()),choices=sum(q["options"] for q in items.values()),
                unshared_inputs=sum(q["options"]*(q["stem"]-1)+sum(q["lengths"]) for q in items.values()),
                only_stem_scored=sum(q["branch"]==0 for q in items.values()))
    cases={}
    for coda_mode in ("full","last_kv_only"):
        compact=coda_mode=="last_kv_only"
        costs={}
        for route in routes:
            q=items[route["id"]]
            if q["gold"]!=route["gold"] or q["options"]!=route["options"]:
                raise ValueError("different choices")
            p,k,d=price(q,compact)
            p0,k0,d0=price(q,compact,shared=False)
            costs[q["id"]]=dict(four=p+4*k+d,eight=p+8*k+d,extra_known=4*k,extra_measured=4*k+d,
                                extra_read=d,unshared_eight=p0+8*k0+d0)
        def total(label):
            return sum(p[label] for p in costs.values())
        eight,four=total("eight"),total("four")
        alternatives={}
        for part in ("stem","branch"):
            work=eight-4*core*counts[part]
            alternatives[part]=dict(matrix_flops=work,ratio=eight/work,saved_fraction=1-work/eight)
        policies={}
        for label in ("quarter","half"):
            selected=[r for r in routes if r["continue_"+label]]
            extra=sum(costs[r["id"]]["extra_measured"] for r in selected)
            work=four+extra
            rate=extra/total("extra_measured")
            policies[label]=dict(matrix_flops=work,ratio_eight_over_policy=eight/work,
                matched_random_fraction=rate,matched_random_expected_correct=four_correct+rate*net_gain,
                correct=four_correct+sum(r["change_in_correct"] for r in selected),second_read_flops=sum(costs[r["id"]]["extra_read"] for r in selected))
        oracle={}
        for mode in ("extra_known","extra_measured"):
            helpful=sorted((r for r in routes if r["change_in_correct"]==1),key=lambda r:(costs[r["id"]][mode],r["id"]))
            changed=[r for r in routes if r["changed"]]
            for name,selection in (("total_accuracy",helpful[:net_gain]),("per_question_choice",changed)):
                work=four+sum(costs[r["id"]][mode] for r in selection)
                oracle[name+"_"+mode]=dict(count=len(selection),matrix_flops=work,ratio=eight/work,
                                           selected_ids=[r["id"] for r in selection])
        cases[coda_mode]=dict(four=four,eight=eight,unshared_eight=total("unshared_eight"),regions=alternatives,
                              policies=policies,oracle=oracle)
    return dict(rows=counts,flops_per_input_row=dict(prelude=pre,core=core,last_block=block,last_kv=kv,head=head),
                cases=cases,inputs_sha256={str(p):digest(p) for p in (args.rows,args.routes,args.ledger,args.core,args.arc)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    ex=sub.add_parser("extract")
    for f in ("tokenizer","parquet","arc","output"):
        ex.add_argument(f,type=Path)
    rep=sub.add_parser("report")
    for f in ("rows","routes","ledger","core","arc"):
        rep.add_argument(f,type=Path)
    a=p.parse_args()
    if a.mode=="extract":
        extract(a)
    else:
        print(json.dumps(report(a),indent=2,allow_nan=False))
