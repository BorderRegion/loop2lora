"""Freeze the complete native Ouro continuations already available in both E207 holdout windows."""

import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest, records
from elastic_entry_sources import LOGS


OUT = Path("evidence/220")


def assemble():
    requests = {r["row"]:r for r in json.loads(MANIFEST.read_bytes())["requests"] if r["quarter"] >= 2}
    entries, sources = {}, {str(MANIFEST):digest(MANIFEST)}

    def save(row, words, depth, complete, path):
        r = requests[row]
        assert r["ouro_depth"] == depth and len(words) <= r["output_budget"]
        if complete:
            assert len(words) == r["output_budget"] or words[-1] == 0
        if row in entries:
            old = entries[row]
            n = min(len(words),len(old["words"]))
            assert words[:n] == old["words"][:n]
            if old["complete"] and complete:
                assert words == old["words"]
        else:
            entries[row] = dict(words=[],complete=False,sources=[])
        e = entries[row]
        if len(words) >= len(e["words"]):
            e.update(words=words,complete=e["complete"] or complete,depth=depth,mode=r["mode"],
                     seed=r["seed"],quarter=r["quarter"],cap=r["output_budget"],
                     prompt_length=r["models"]["ouro"]["tokens"])
        e["sources"].append(str(path))
        sources[str(path)] = digest(path)

    for p in LOGS:
        for r in records(p):
            if r["kind"] == "native":
                save(r["row"],r["words"],r["depth"],r["complete"],p)
    for p in sorted(MANIFEST.parent.glob("ouro-*.jsonl")):
        data = records(p)
        if not data or data[-1]["kind"] != "complete" or data[0].get("smoke"):
            continue
        audit = {r["row"]:r for r in data if r["kind"] == "audit" and "row" in r}
        for r in data:
            if r["kind"] != "served" or r["row"] not in requests:
                continue
            assert data[0]["manifest_sha256"] == sources[str(MANIFEST)]
            rid,words = r["row"],r["words"]
            if len(words) != requests[rid]["output_budget"] and words[-1] != 0:
                continue
            if "service_ttft_ns" not in r:
                assert audit[rid]["matched"]
            save(rid,words,r["depth"],True,p)
    return dict(sources=sources,rows={k:entries[k] for k in sorted(entries)},
                missing={q:[r for r,v in requests.items() if v["quarter"] == q and
                            not entries.get(r,{}).get("complete")] for q in (2,3)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    with parser.parse_args().output.open("x") as f:
        json.dump(assemble(),f,separators=(",",":"))
        f.write("\n")
