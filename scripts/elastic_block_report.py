"""Audit native block runs, stream gaps and shallow rejection on correct Ouro prefixes."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import ceil
from pathlib import Path

from elastic_copy_frontier import block_draft


def read_log(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile_ns(values, q):
    return sorted(values)[ceil(q * len(values)) - 1]


def audit_run(path, meta, deadlines, manifest_hash, *, baseline="cdb"):
    data = read_log(path)
    if (data[0]["manifest_sha256"] != manifest_hash or data[-1]["kind"] != "complete"):
        raise ValueError("incomplete run or unrelated prompt source")
    refs = {(r["panel"], r["row"]): r for r in data if r["kind"] == "reference"}
    groups = defaultdict(list)
    for r in data:
        if r["kind"] == "arm":
            groups[r["panel"], r["order"], r["arm"]].append(r)
    panel = []
    for (name, order, arm), trials in groups.items():
        elapsed = outputs = positions = target_blocks = misses = draft_ns = 0
        links, correct_links = 0, 0
        clients = []
        all_gaps = []
        for r in trials:
            if r["failures"]:
                raise ValueError("native mismatch")
            elapsed += r["elapsed_ns"]
            target_blocks += len(r["blocks"])
            for event in r["blocks"]:
                num = sum(1 + len(x["proposed"]) for x in event["lanes"])
                if num != event["positions"]:
                    raise ValueError("inconsistent block width")
                positions += num
                draft_ns += sum(x.get("draft_ns", 0) for x in event["lanes"])
            lane_commits = 0
            slots = sorted({cell["slot"] for block in r["blocks"] for cell in block["lanes"]})
            for slot, lane in zip(slots, r["lanes"], strict=True):
                origin = refs[name, lane["row"]]
                if origin["words"] != lane["words"] or len(lane["words"]) != len(lane["delivery_ns"]):
                    raise ValueError("invalid committed words or clocks")
                row = meta[lane["row"]]
                limit = min((x for x in deadlines if x["depth"] == 4 and x["slo"] == row["slo"]
                             and x["upper"] >= origin["length"]), key=lambda x: x["upper"])["itl_ns"]
                clocks = lane["delivery_ns"]
                gaps = [b-a for a,b in zip(clocks, clocks[1:])]
                if not gaps or min(gaps) < 0:
                    raise ValueError("empty or decreasing clocks")
                # Per-block slot IDs refer to the bank, even in a one-client cohort.
                pointer = 1
                for b in r["blocks"]:
                    for cell in (x for x in b["lanes"] if x["slot"] == slot):
                        n = cell["commits"]
                        draft = cell["proposed"]
                        words = lane["words"][pointer:pointer+n]
                        if not (1 <= n <= len(draft) + 1 and words[:-1] == draft[:n-1]):
                            raise ValueError("incorrect ancestor commit order")
                        if n <= len(draft) and words[-1] == draft[n-1] and words[-1] not in origin["eos"]:
                            raise ValueError("unexpected early termination")
                        links += len(draft)
                        correct_links += n - 1
                        pointer += n
                if pointer != len(clocks):
                    raise ValueError("unaccounted token")
                clients.append(dict(row=lane["row"], itl_limit_ns=limit, first_gap_ns=gaps[0],
                                    p95_gap_ns=percentile_ns(gaps, .95), max_gap_ns=max(gaps),
                                    late_gaps=sum(t>limit for t in gaps), gaps=len(gaps)))
                lane_commits += len(gaps)
                misses += int(max(gaps) > limit)
                all_gaps.extend(gaps)
            if lane_commits != sum(x["commits"] for b in r["blocks"] for x in b["lanes"]):
                raise ValueError("block counts disagree")
            outputs += lane_commits
        panel.append(dict(panel=name, order=order, arm=arm, elapsed_ns=elapsed, outputs=outputs,
                          target_blocks=target_blocks, target_positions=positions, discarded=positions-outputs,
                          proposed_links=links, committed_proposals=correct_links, draft_ns=draft_ns,
                          capture_ms=sum(r["capture_ms"] for r in trials), tok_s=outputs*1e9/elapsed,
                          p50_gap_ns=percentile_ns(all_gaps,.5), p95_gap_ns=percentile_ns(all_gaps,.95),
                          clients_with_all_gaps_on_time=len(clients)-misses, clients=clients))
    for row in panel:
        cdb = next(x for x in panel if (x["panel"],x["order"],x["arm"])==(row["panel"],row["order"],baseline))
        if row["outputs"] != cdb["outputs"]:
            raise ValueError("unequal delivered work")
        row["throughput_over_paired_cdb"] = cdb["elapsed_ns"] / row["elapsed_ns"]
    return dict(file=path.name, sha256=sha(path), batch=data[0]["batch"], layout=data[0]["layout"],
                raw_peak_bytes=data[-1]["peak_reserved_bytes"], rows=panel)


def shallow_events(reference, tokens):
    records = read_log(reference)
    clients = []
    for row in (r for r in records if r["kind"]=="request" and r["depth"]==4):
        if row["cache"]["changed_tensors"] or row["cache"]["effective_tensors_checked"] != 192:
            raise ValueError("partial native reference")
        events = row["events"]
        if any(e["reads"][-1]["proposal"] != e["actual"] for e in events):
            raise ValueError("native output not recovered")
        miss = Counter()
        real = Counter()
        history = tokens[str(row["row"])]["ouro"] + [events[0]["actual"]]
        for i, event in enumerate(events[1:], 1):
            for r in event["reads"]:
                miss[r["depth"]] += r["proposal"] != event["actual"]
            draft = block_draft(history, len(events)-i, 3, {0})
            for j, word in enumerate(draft):
                e = events[i+j]
                correct = word == e["actual"]
                real["correct" if correct else "first_wrong"] += 1
                for r in e["reads"]:
                    if word != r["proposal"]:
                        real[f"depth{r['depth']}_reject_{'correct' if correct else 'wrong'}"] += 1
                if not correct:
                    break
            history.append(event["actual"])
        clients.append(dict(row=row["row"], mode=row["mode"], suffix_outputs=len(events)-1,
                            perfect_proposals_rejected=dict(miss), causal_copy_prefix_checks=dict(real)))
    return dict(reference=reference.name, sha256=sha(reference), clients=clients,
                scope="One prospective copy block at each known true prefix, overlapping origins. "
                      "Requests with complete native validation; first prefill output omitted.")


def main(args):
    src = Path("evidence/207")
    manifest = src/"trace-prompts.json"
    data = json.loads(manifest.read_bytes())
    if sha(args.tokens) != data["token_cache_sha256"]:
        raise ValueError("unexpected prompt token file")
    table = json.loads((src/"ouro-prefill-deadline-bound.json").read_bytes())
    deadline = next(r["deadline_table"] for r in table["panels"] if r["model"]=="ouro")
    meta = {r["row"]:r for r in data["requests"]}
    result = dict(manifest_sha256=sha(manifest), deadline_table_sha256=sha(src/"ouro-prefill-deadline-bound.json"),
                  runs=[audit_run(p,meta,deadline,sha(manifest)) for p in args.runs],
                  shallow=shallow_events(src/"ouro-reference-service-dev.jsonl",json.loads(args.tokens.read_bytes())))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokens", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    main(p.parse_args())
