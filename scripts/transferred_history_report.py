"""Audit document separation, quality, actual request latencies, and the price of predicted coordinates."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from core_depth_report import read
from observable_history_report import audit_control, paired_scores


SCHEDULE = ("native", "three", "cut6", "ideal", "boundary", "ordinary", "visible")


def report(raw, reference, cut_reference, panel):
    trace, ref, earlier = read(raw), read(reference), read(cut_reference)
    setup = trace[0]
    if (setup["revision"] != ref[0]["revision"] or setup["prefix"] != ref[0]["prefix"]
            or (setup["rank"], setup["cut"], setup["stride"]) != (32, 6, 4)
            or trace[-1]["kind"] != "complete" or trace[-1]["seconds"] > 370):
        raise ValueError("inconsistent checkpoint, model geometry, or resource limit")
    documents = {r["name"]: r for r in ref if r["kind"] == "document"}
    controls = {(r["i"], r["arm"]): r for r in ref if r["kind"] == "arm"}
    source, cal = trace[1:3]
    manifest = {r["name"]: r for r in json.loads(panel.read_text())["books"]}
    if (source["name"] != "test/2544.txt" or source["name"] in documents
            or source["positions"] != len(range(0, setup["prefix"]-1, setup["stride"]))):
        raise ValueError("source overlap or different calibration budget")
    if len({(r["layer"],r["component"],r["mode"]) for r in cal["stats"]}) != 17*2*2:
        raise ValueError("missing source basis diagnostics")
    cut = sorted((r for r in earlier if r["kind"]=="token" and r["i"]==0 and r["arm"]=="cut6"),
                 key=lambda r:r["j"])
    if [r["j"] for r in cut] != list(range(64)):
        raise ValueError("incorrect independent cut6 control")
    schedule = SCHEDULE
    books = {}
    for doc in (r for r in trace if r["kind"] == "document"):
        i, name = doc["i"],doc["name"]
        prior = documents[name]
        if any(doc[k] != prior[k] for k in ("labels","token_sha256","char_offset")):
            raise ValueError("evaluation text or targets differ")
        local = [r for r in trace if r.get("i") == i]
        arms = {r["arm"]:r for r in local if r["kind"] == "arm"}
        if tuple(arms) != tuple(schedule) or tuple(doc["arms"]) != tuple(schedule):
            raise ValueError("incorrect comparison or second-document decision")
        scores = {}
        for a,row in arms.items():
            s = paired_scores(row, arms["native"])
            if a in ("native","three"):
                audit_control(s,row,controls[i,a])
            if a == "cut6" and i == 0:
                audit_control(s,row,dict(nll=[r["nll"] for r in cut],kl=mean(r["kl"] for r in cut[1:])))
            if len(row["ms"]) != 63:
                raise ValueError("missing timed decoded word")
            seconds = row["total_s"]
            steady = seconds - row["decode_s"] + 63*median(row["ms"][7:])/1000
            s.update(total_s=seconds, build_s=row["build_s"], first_s=row["first_s"], directory_s=row["directory_s"],
                     decode_s=row["decode_s"], steady_s=steady, cache_gib=row["cache_bytes"]/2**30,
                     speed_vs_three=arms["three"]["total_s"]/seconds, speed_vs_four=arms["native"]["total_s"]/seconds,
                     privileged=a=="ideal")
            scores[a] = s
        visible = scores["visible"]
        alternatives = [scores[a]["kl"] for a in ("ordinary","boundary","cut6") if a in scores]
        target = min(scores["three"]["total_s"]/1.1, scores["native"]["total_s"]/1.3)
        elapsed = next(r["seconds"] for r in local if r["kind"] == "document_complete")
        books[name] = dict(arms=scores, seconds=elapsed, maximum_request_s=target,
                           remaining_after_cut_s=target-scores["cut6"]["total_s"],
                           paid_fill_increment_s=visible["total_s"]-scores["cut6"]["total_s"],
                           visible_kl_gain_vs_best_simple=1-visible["kl"]/min(alternatives),
                           meets_latency=visible["total_s"]<=target)
        if not i:
            omit = visible["kl"] >= .035 and visible["kl"] > .8*min(scores[a]["kl"] for a in ("ordinary","boundary"))
            schedule = tuple(a for a in SCHEDULE if a!="ordinary" or not omit) if elapsed<=155 else ()
            if tuple(next(r["second"] for r in trace if r["kind"]=="decision")) != schedule:
                raise ValueError("incorrect stop rule")
    count = (0 if cal["seconds"]>80 else 1 if not schedule else 2)
    if len(books)!=count:
        raise ValueError("panel incomplete")
    return dict(revision=setup["revision"], source=dict(name=source["name"], sha256=manifest[source["name"]]["sha256"],
                prefix_sha256=source["prefix_sha256"], positions=source["positions"]), calibration_s=cal["seconds"],
                books=books, seconds=trace[-1]["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("raw", "reference", "cut_reference", "panel"):
        parser.add_argument(path,type=Path)
    print(json.dumps(report(**vars(parser.parse_args())),indent=2))
