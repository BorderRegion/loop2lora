"""Record causal CPU proposals and solve the clairvoyant block partition on a fixed proposal table."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def optimal_partition(options):
    n = len(options)
    passes, choice = [0] * (n + 1), [0] * n
    for i in reversed(range(n)):
        if not 1 <= options[i] <= min(4, n-i):
            raise ValueError("invalid legal block at this prefix")
        passes[i], choice[i] = min((1 + passes[i+w], w) for w in range(1, options[i]+1))
    blocks = []
    i = 0
    while i < n:
        width = choice[i]
        blocks.append(width)
        i += width
    if len(blocks) != passes[0] or sum(blocks) != n:
        raise ValueError("incorrect optimal block witness")
    return dict(min_blocks=passes[0], blocks=blocks)


def collect(args):
    import torch
    import transformers
    from elastic_block_trial import TinyDraft
    from elastic_trace_prompts import token_sha
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    sha = file_sha(args.tiny/"model.safetensors")
    if sha != "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c":
        raise ValueError("assistant weights changed")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.tiny, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cpu().eval()
    manifest = json.loads(args.manifest.read_bytes())
    metadata = {r["row"]:r for r in manifest["requests"]}
    if file_sha(args.tokens) != manifest["token_cache_sha256"]:
        raise ValueError("prompt token cache changed")
    ids = json.loads(args.tokens.read_bytes())
    refs = []
    for path in args.runs:
        raw = [json.loads(l) for l in path.read_bytes().splitlines()]
        if raw[-1]["kind"] != "complete" or raw[0]["manifest_sha256"] != file_sha(args.manifest):
            raise ValueError("incomplete or unrelated native continuation")
        refs.extend(r for r in raw if r["kind"] == "reference")
    if len({r["row"] for r in refs}) != len(refs):
        raise ValueError("target request duplicated")
    clients = []
    with torch.inference_mode():
        for r in refs:
            history = ids[str(r["row"])]["ouro"] + r["words"][:1]
            if token_sha(history[:-1]) != metadata[r["row"]]["models"]["ouro"]["sha256"]:
                raise ValueError("unexpected prompt")
            assistant = TinyDraft(model)
            table, options = [], []
            start = perf_counter_ns()
            for i in range(1, len(r["words"])):
                draft = assistant.propose(history, r["limit"]-i, set(r["eos"]))
                correct = 0
                for token, actual in zip(draft, r["words"][i:]):
                    if token != actual:
                        break
                    correct += 1
                table.append(draft)
                options.append(min(len(r["words"])-i, correct+1))
                history.append(r["words"][i])
            clients.append(dict(row=r["row"], panel=r["panel"], mode=r["mode"], suffix=len(options),
                                proposals=table, max_commits=options, elapsed_ns=perf_counter_ns()-start,
                                **optimal_partition(options)))
    result = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                  device=str(model.device), dtype=str(model.dtype), cpu_threads=torch.get_num_threads(),
                  model_sha256=sha, manifest_sha256=file_sha(args.manifest),
                  inputs={p.name:file_sha(p) for p in args.runs}, clients=clients)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


def price(args):
    data = json.loads(args.table.read_bytes())["clients"]
    by_id = {r["row"]:r for r in data}
    matches = []
    for r in map(json.loads, args.online.read_bytes().splitlines()):
        if r["kind"] != "arm" or r["arm"] != "tiny4":
            continue
        for slot, lane in enumerate(r["lanes"]):
            pointer, different = 0, []
            client = by_id[lane["row"]]
            blocks = 0
            for tick in r["blocks"]:
                for cell in (c for c in tick["lanes"] if c["slot"] == slot):
                    if cell["proposed"] != client["proposals"][pointer]:
                        different.append(pointer)
                    blocks += 1
                    pointer += cell["commits"]
            if pointer != client["suffix"]:
                raise ValueError("incomplete online replay")
            matches.append(dict(row=lane["row"], order=r["order"], checked=blocks, different=different))
    prices = []
    for run in json.loads(args.summary.read_bytes())["runs"]:
        for cdb in (r for r in run["rows"] if r["arm"]=="cdb"):
            arms = {r["arm"]:r for r in run["rows"] if (r["panel"],r["order"])==(cdb["panel"],cdb["order"])}
            true4 = arms["oracle4"]
            clients = [by_id[c["row"]] for c in cdb["clients"]]
            combine = sum if run["batch"] == 1 else max
            single = combine(c["suffix"] for c in clients)
            all4 = combine((c["suffix"] + 3)//4 for c in clients)
            best = combine(c["min_blocks"] for c in clients)
            if cdb["target_blocks"] != single or true4["target_blocks"] != all4:
                raise ValueError("scheduling clocks differ from registered partition")
            fixed = (1-true4["elapsed_ns"]/cdb["elapsed_ns"])/(1-all4/single)
            removed = 1-best/single
            predicted = lambda blocks: 1/(1-fixed*(1-blocks/single))
            control2 = arms.get("oracle2")
            prices.append(dict(panel=cdb["panel"], batch=run["batch"], order=cdb["order"], source=run["file"],
                               cdb_blocks=single, perfect4_blocks=all4, best_selector_blocks=best,
                               pass_count_ratio=single/best, fitted_fixed_fraction=fixed,
                               fixed_fraction_needed_for_1_15=(1-1/1.15)/removed if removed else None,
                               ideal_rate_ratio=predicted(best),
                               ideal_draft_budget_for_1_15_ms=cdb["elapsed_ns"]*(1/1.15-1/predicted(best))/1e6,
                               oracle2_predicted=predicted(control2["target_blocks"]) if control2 else None,
                               oracle2_measured=control2["throughput_over_paired_cdb"] if control2 else None))
    result = dict(table_sha256=file_sha(args.table), summary_sha256=file_sha(args.summary),
                  online_sha256=file_sha(args.online), online_prefix_comparison=matches, prices=prices,
                  scope="Exact minimum block count for the recorded proposals. Time estimates assume fixed "
                        "cost per pass plus linear cost per verified position, free oracle selection and drafting.")
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("collect")
    for arg in ("tiny","manifest","tokens","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("runs",nargs="+",type=Path)
    p=sub.add_parser("price")
    for arg in ("table","summary","online","output"):
        p.add_argument(arg,type=Path)
    args=parser.parse_args()
    (collect if args.cmd=="collect" else price)(args)
