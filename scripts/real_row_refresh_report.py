"""Compare a real selected-row third pass against exact-row gifts and full prompt-depth controls."""

import argparse
import json
from pathlib import Path
from statistics import median

from core_depth_report import read
from observable_history_report import audit_control, paired_scores


def report(raw, reference, ranking, execution=None):
    trace=[json.loads(line) for line in raw.read_text().splitlines()] if execution else read(raw)
    ref,oracle=read(reference),read(ranking)
    setup=trace[0]
    if not (setup["revision"]==ref[0]["revision"]==oracle[0]["revision"] and
            setup["prefix"]==ref[0]["prefix"]==oracle[0]["prefix"] and setup["keep"]==8192):
        raise ValueError("different source or budget")
    kernel=trace[1]
    capped=trace[-1]["kind"]!="complete"
    if capped:
        if execution is None:
            raise ValueError("incomplete trace without an execution record")
        audit=json.loads(execution.read_text())
        cutoff=audit["final"]
        charged=audit["initial"]["charged_s"]+audit["first_recovery"]["charged_s"]
        if (cutoff["exit_code"]!=124 or cutoff["raw"]!=raw.name or charged+cutoff["limit_s"]!=245
                or cutoff["missing"]!={"book":"test/6412.txt","arm":"recent"} or
                (trace[-1].get("i"),trace[-1].get("arm"))!=(1,"two")):
            raise ValueError("unrecognized truncation")
        seconds=charged+cutoff["limit_s"]
    else:
        seconds=trace[-1]["seconds"]
    if seconds>245:
        raise ValueError("over budget")
    result=dict(revision=setup["revision"],kernel=kernel,seconds=seconds,hard_cap_reached=capped,books={})
    if capped:
        result["missing"]=cutoff["missing"]
    if kernel["backend"] is None or "reason" in trace[-1]:
        result["stop"]=trace[-1]["reason"]
        return result
    if trace[2]["kind"]!="all_rows" or trace[2]["max_abs"]>.02:
        raise ValueError("missing complete-cache equivalence")
    result["all_rows_max_abs"]=trace[2]["max_abs"]
    docs={r["name"]:r for r in ref if r["kind"]=="document"}
    original={(r["i"],r["arm"]):r for r in ref if r["kind"]=="arm"}
    ideal={(r["i"],r["arm"]):r for r in oracle if r["kind"]=="arm"}
    selected={r["i"]:r["indices"] for r in oracle if r["kind"]=="ranking"}
    schedule=("native","two","three","recent","mass")
    stop=False
    for doc in (r for r in trace if r["kind"]=="document"):
        i,name=doc["i"],doc["name"]
        if any(doc[k]!=docs[name][k] for k in ("labels","token_sha256","char_offset")):
            raise ValueError("different document or labels")
        local=[r for r in trace if r.get("i")==i]
        arms={r["arm"]:r for r in local if r["kind"]=="arm"}
        expected=schedule[:-1] if capped and i==1 else schedule
        if tuple(arms)!=expected or tuple(doc["arms"])!=schedule:
            raise ValueError("wrong schedule")
        target=min(arms["native"]["total_s"]/1.3,arms["three"]["total_s"]/1.1)
        scores={}
        for a,row in arms.items():
            s=paired_scores(row,arms["native"])
            if len(row["ms"])!=63:
                raise ValueError("missing timed token")
            seconds=row["total_s"]
            s.update(total_s=seconds,build_s=row["build_s"],first_s=row["first_s"],directory_s=row["directory_s"],
                     decode_s=row["decode_s"],steady_s=seconds-row["decode_s"]+63*median(row["ms"][7:])/1000,
                     cache_gib=row["cache_bytes"]/2**30,peak_gib=row["peak_bytes"]/2**30,
                     speed_vs_three=arms["three"]["total_s"]/seconds,speed_vs_four=arms["native"]["total_s"]/seconds,
                     meets_latency=seconds<=target)
            if a in ("mass","recent"):
                refresh=row["refresh"]
                indices=selected[i][a]
                runs=sum(j==0 or x!=indices[j-1]+1 for j,x in enumerate(indices))
                if refresh["block_ids"]!=indices or refresh["runs"]!=runs or refresh["active"]!=8192:
                    raise ValueError("real rows differ from exact-row diagnostic")
                s.update(oracle_kl=ideal[i,a]["kl"],kl_change_from_oracle=s["kl"]-ideal[i,a]["kl"],
                         runs=runs,ranking_device_s=refresh["ranking_device_s"],sparse_stage_s=refresh["sparse_stage_s"],
                         extra_vs_two_s=seconds-arms["two"]["total_s"],free_extra_ceiling=seconds/arms["two"]["total_s"])
            else:
                audit_control(s,row,original[i,a])
            scores[a]=s
        elapsed=next((r["seconds"] for r in local if r["kind"]=="document_complete"),None)
        if elapsed is None and not (capped and i==1):
            raise ValueError("missing document completion")
        result["books"][name]=dict(arms=scores,seconds=elapsed,request_deadline_s=target,
                                   extra_s_after_two=target-scores["two"]["total_s"])
        if not i:
            skip=scores["mass"]["kl"]>.04 and not scores["mass"]["meets_latency"]
            schedule=("native","mass","three","two") if skip else ("native","mass","three","two","recent")
            recovered=any(r["kind"]=="recovery" for r in trace)
            stop=(sum(v["total_s"] for v in scores.values()) if recovered else elapsed)>112
            decision=next(r for r in trace if r["kind"]=="decision")
            if tuple(decision["second"])!=schedule or decision["stop"]!=stop:
                raise ValueError("incorrect stop decision")
    if len(result["books"])!=(1 if stop else 2):
        raise ValueError("missing request")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","reference","ranking"):
        p.add_argument(name,type=Path)
    p.add_argument("--execution",type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2))
