"""Test the prefix-selected one-cycle cut at equal decode cost and record the actual KV writes."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import torch

from cache_layout import PaddedFull
from complementary_reads import SharedReader
from core_depth_report import read
from current_blocks import BlockMeans
from history_probes import match, score
from layer_history import REV, digest
from natural_decode import prefill, run_arm
from ouro_frontier import load_ouro
from prefill_dependencies import source_ids
from transport_decode import arm_path


def cache_slots(cut):
    return list(range(24)) + list(range(24, 24 + cut)) + list(range(48 + cut, 72)) + list(range(72, 96))


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    core, previous = read(args.reference), read(args.transport)
    geometric = json.loads(args.cuts.read_text())
    if not geometric["advance"] or any(rev != REV for rev in (core[0]["revision"], previous[0]["revision"], geometric["revision"])):
        raise ValueError("different revision or selection gate failed")
    dense = {(r["i"], r["j"]): r for r in core if r["kind"] == "token" and r["arm"] == "full4"}
    old = {(r["i"], r["j"], r["arm"]): r for r in previous if r["kind"] == "token"}
    docs = {r["name"]: r for r in core if r["kind"] == "document"}
    prefix = core[0]["prefix"]
    model, tok, source = load_ouro(args.ouro, args.device)
    replicate = False
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        write(kind="setup", revision=REV, torch=str(torch.__version__), prefix=prefix, warmup=7,
              selector_sha256=hashlib.sha256(args.cuts.read_bytes()).hexdigest())
        for i, (name, offset, cpu) in enumerate(source_ids(args, tok)):
            tick = perf_counter()
            doc = docs[name]
            if digest(cpu) != doc["token_sha256"] or doc["char_offset"] != offset:
                raise ValueError("different document")
            if not (args.snapshots / f"{REV}-{digest(cpu[:prefix])}-{len(cpu)}-4-bf16.pt").is_file():
                raise FileNotFoundError("missing original full prefix")
            selected = geometric["books"][name]["selected"]
            opposite = geometric["books"][name]["opposite"]
            cuts = list(dict.fromkeys((0, 24, selected, 12, opposite))) if i == 0 or replicate else [0]
            ids = cpu.to(args.device)
            bank = prefill(model, source, ids[:prefix], len(ids), args.device, snapshot_dir=args.snapshots)
            bank.fixed_width = True
            teacher, _ = run_arm(model, source, bank, ids, prefix, "full4", args.device, PaddedFull())
            for j,t in enumerate(teacher):
                match(score(t, t, int(cpu[prefix+j+1])), dense[i, j])
            means = BlockMeans(bank, keys_only=True)
            write(kind="document", i=i, name=name, token_sha256=doc["token_sha256"], char_offset=offset,
                  selected=selected, opposite=opposite, cuts=cuts)
            outcomes = {}
            for p in cuts:
                reader = SharedReader("shared4096", means, None, len(ids), model.config.num_attention_heads, args.device)
                observed = []
                update = bank.update
                def record_write(key, value, layer_idx, cache_kwargs):
                    if bank.pos == prefix:
                        observed.append(layer_idx)
                    return update(key, value, layer_idx, cache_kwargs)
                with patch.object(bank, "update", record_write):
                    lp, times = arm_path(model, source, bank, ids, prefix, reader, "124", bridge=None, cols=None,
                                         final=None, true_h3=None, device=args.device, middle_cut=p)
                if observed != cache_slots(p):
                    raise ValueError(f"incorrect logical KV writes at p={p}")
                scores = []
                for j,v in enumerate(lp):
                    label = int(cpu[prefix+j+1])
                    metric = score(v, teacher[j], label)
                    if i == 0 and p in (0, 24):
                        match(metric, old[i, j, "134" if p == 0 else "124"])
                    write(kind="token", i=i, j=j, p=p, label=label, ms=times[j], **metric)
                    scores.append(metric)
                summary = dict(kl=mean(r["kl"] for r in scores), nll=mean(r["nll"] for r in scores),
                               median_ms=median(times[7:]))
                write(kind="arm_complete", i=i, p=p, first_token_kv_slots=observed, **summary)
                outcomes[p] = summary
                print("measured", i, p, round(summary["kl"], 5), round(perf_counter()-tick, 1), flush=True)
            if i == 0:
                chosen, baseline = outcomes[selected], outcomes[0]
                replicate = (chosen["kl"] <= .8 * min(r["kl"] for p,r in outcomes.items() if p != selected)
                             and chosen["nll"] <= baseline["nll"] + .03
                             and chosen["median_ms"] <= 1.05 * baseline["median_ms"])
                write(kind="decision", replicate_selected=replicate)
            elapsed = perf_counter()-tick
            write(kind="document_complete", i=i, seconds=elapsed)
            del bank, means, reader, update, record_write
            if args.device == "musa":
                torch.musa.empty_cache()
            if i == 0 and elapsed > 80:
                write(kind="gate", reason="first book exceeded 80 seconds")
                break
        write(kind="complete", seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "texts", "panel", "reference", "transport", "cuts", "snapshots", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="musa")
    main(parser.parse_args())
