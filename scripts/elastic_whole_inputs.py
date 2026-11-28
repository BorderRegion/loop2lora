"""Original Ouro arrivals, public contracts, and native termination information available after E221."""
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import io
import json
from pathlib import Path

from elastic_admission import cost
from elastic_arrival_envelope import CORE, HEAD, MANIFEST, digest, records
from elastic_arrival_schedule import PAID, PREFILL, RULE, costs
from elastic_role_prices import INDEX, MERGED, SLOTS, fast_prices, read_inputs


MONOLITHIC = tuple(MANIFEST.parent / name for name in (
    "ouro-edf-stretch2.jsonl", "ouro-raw-native-open.jsonl", "ouro-admission-hold3.jsonl",
    "ouro-cdb-hold2.jsonl", "ouro-cdb-hold3.jsonl"))
CAPACITY = MANIFEST.parent / "capacity.json"
PREFIXES = (Path("evidence/210/hold-b2.jsonl"), Path("evidence/211/two-clients.jsonl"))


@contextmanager
def event_writer(path):
    with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8") as stream:
            yield stream


@dataclass(frozen=True)
class Client:
    row: int
    release: int
    first_due: int
    gap: int
    cap: int
    depth: int
    prompt: int
    estimate: int
    announced_work: int


def full_window(quarter, scale):
    calibration = next(p for p in json.loads(PREFILL.read_bytes())["panels"] if p["model"] == "ouro")
    table = {(r["depth"], r["upper"], r["slo"]): r for r in calibration["deadline_table"]}
    rows = [r for r in json.loads(MANIFEST.read_bytes())["requests"] if r["quarter"] == quarter]
    offers = []
    for r in rows:
        released = (r["arrival_100ns"] - rows[0]["arrival_100ns"]) * 100 * scale
        prefill, work, cell = cost(r, "ouro", table)
        offers.append(Client(r["row"], released, released+cell["ttft_ns"], cell["itl_ns"],
                             r["output_budget"], r["ouro_depth"], r["models"]["ouro"]["tokens"], prefill, work))
    assert len(offers) == 48 and offers == sorted(offers, key=lambda o: o.release)
    return offers


def observations():
    priced = {}
    for path in MONOLITHIC:
        log = records(path)
        assert log[-1]["kind"] == "complete" and log[0]["manifest_sha256"] == digest(MANIFEST)
        starts = {r["row"]: r["start_ns"] for r in log if r["kind"] == "admitted"}
        for r in log:
            if r["kind"] == "served":
                t = r["deliveries_ns"][0] - (r["start_ns"] if "start_ns" in r else starts[r["row"]])
                assert t > 0
                priced.setdefault(r["row"], []).append((str(path), t))
    actual = json.loads(PAID.read_bytes())
    for row, field in ((14119, "original_anchor_service_to_first_ns"), (14123, "guest_compute_to_first_ns")):
        priced.setdefault(row, []).insert(0, (str(PAID), actual[field]))
    return priced


def recover_prefixes(refs, observed):
    manifest=json.loads(MANIFEST.read_bytes())
    row_by={r["row"]:r for r in manifest["requests"]}
    for path in PREFIXES:
        log=records(path)
        meta=log[0]
        assert log[-1]["kind"]=="complete" and meta["manifest_sha256"]==digest(MANIFEST)
        assert meta["token_cache_sha256"]==manifest["token_cache_sha256"]
        assert meta["model_revision"]=="574fa66cb8bf5abdc979642d01cf2b79b16bfab1" and meta["depth"]==4
        for r in log:
            if r["kind"]!="reference":
                continue
            rid=r["row"]
            spec=row_by[rid]
            words=r["words"]
            assert spec["ouro_depth"]==4 and r["length"]==spec["models"]["ouro"]["tokens"]
            assert (r["mode"],r["seed"])==(spec["mode"],spec["seed"]) and r["eos"]==[0]
            assert len(r["logits"])==len(r["kv"])==len(words)-1 and 0 not in words[:-1]
            if rid in refs:
                old=refs[rid]["words"]
                common=min(len(old),len(words))
                assert old[:common]==words[:common]
            if rid not in refs or len(refs[rid]["words"])<len(words):
                refs[rid]=dict(words=words,complete=words[-1]==0 or len(words)==spec["output_budget"],
                               cap=spec["output_budget"],depth=4,prompt_length=r["length"])
            observed.setdefault(rid,[]).append((str(path),round(r["actual_prefill_ms"]*10**6)))


def outcome(o, refs, world):
    ref = refs.get(o.row)
    if ref is not None:
        assert ref["cap"] == o.cap and ref["depth"] == o.depth
        if ref["complete"]:
            return len(ref["words"])
        assert len(ref["words"]) < o.cap and 0 not in ref["words"]
    # Every already paid non-EOS extends the minimal possible trace by one more output.
    return (1 + (len(ref["words"]) if ref else 0)) if world == "earliest" else o.cap


def data():
    refs, tapes, _ = read_inputs()
    _, _, _, core, head = costs()
    profiles, _, _ = fast_prices()
    observed=observations()
    recover_prefixes(refs,observed)
    source = {str(p): digest(p) for p in (MANIFEST, PREFILL, PAID, RULE, INDEX, MERGED, CAPACITY,
                                          CORE, HEAD, SLOTS, *MONOLITHIC, *PREFIXES)}
    return refs, tapes, core, head, profiles, observed, source


def prices(offers, observed, panel):
    return {o.row: observed[o.row][0][1] if panel == "paid" and o.row in observed else o.estimate for o in offers}
