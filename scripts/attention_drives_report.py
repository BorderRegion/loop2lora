"""Recompute per-document next-token comparisons and the prospective replication decision."""

import argparse
import json
from pathlib import Path
from statistics import mean

from core_depth_report import read


def report(path):
    raw = read(path)
    setup = raw[0]
    books = {"wiki":[], "pg19":[]}
    for doc in (r for r in raw if r["kind"] == "document"):
        teacher = doc["scores"]["full4"]
        if len(doc["labels"]) != setup["scored"] or doc["replay"]["max_final_kl"] >= .001:
            raise ValueError("missing positions or failed native reproduction")
        outcome = {}
        for arm,scores in doc["scores"].items():
            if any(len(values) != setup["scored"] for values in scores.values()):
                raise ValueError("missing predictions")
            outcome[arm] = dict(kl=mean(scores["kl"]), nll=mean(scores["nll"]),
                                nll_excess=mean(a-b for a,b in zip(scores["nll"],teacher["nll"],strict=True)),
                                top_agreement=mean(a==b for a,b in zip(scores["top"],teacher["top"],strict=True)))
            if arm in doc["observation_fit"]:
                outcome[arm]["attention_sse_over_mean"] = doc["observation_fit"][arm]["relative_to_mean"]
        books[doc["corpus"]].append(outcome)
    summaries = {}
    for corpus, docs in books.items():
        summaries[corpus] = {a:{k:mean(r[a][k] for r in docs) for k in v} for a,v in docs[0].items()}
    gate = next(r for r in raw if r["kind"] == "decision")
    arms = [*setup["causal"],"projected"]
    weak = all(all(mean(r[a]["kl"] for r in ds[:2]) >= 1.2*mean(r["134"]["kl"] for r in ds[:2])
                   for a in arms) for ds in books.values())
    if gate["four_document_quality_stop"] != weak or any(len(ds) != (2 if weak or gate["resource_stop"] else 4)
                                                        for ds in books.values()):
        raise ValueError("wrong replication decision")
    return dict(revision=setup["revision"], seconds=raw[-1]["seconds"], gate=gate, groups=summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    print(json.dumps(report(p.parse_args().raw),indent=2))
