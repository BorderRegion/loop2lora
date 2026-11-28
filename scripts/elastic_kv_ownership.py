"""Match physical recurrent rows to the permanent output that first made their input a historical position."""
import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ROOT = Path("evidence/207")
OPEN = ("ouro-cdb-hold2", "ouro-cdb-hold3", "ouro-layered-cdb-hold2",
        "ouro-uniform-open-hold2", "ouro-margin-open-hold2")
PACK = "ouro4-pack-screen"
CONTROL_COMMIT = "3e187c855c07c7101981d62ba397b695ebb0ebff"


def records(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def save(path, data):
    with path.open("x") as stream:
        json.dump(data,stream,ensure_ascii=False,separators=(",",":"))
        stream.write("\n")


@dataclass
class Owner:
    row: int
    depth: int
    words: list
    prompt: int
    committed: int = 0
    inherited: Counter = field(default_factory=Counter)
    publication_ticks: list = field(default_factory=list)
    credit: list = field(default_factory=list)

    def __post_init__(self):
        # Stores the physical tick and whether another client's known input shared its dispatch.
        self.live = [[] for _ in range(self.depth)]

    def publish(self, index, word, tick, counts, missing):
        assert index == self.committed and word == self.words[index+1]
        for visit, live in enumerate(self.live):
            if len(live) <= index:
                missing.append([self.row,index,visit,tick,"at_publication"])
        self.committed += 1
        self.publication_ticks.append(tick)
        counts["permanent_successors"] += 1
        if self.committed < len(self.words)-1:
            carry = [v[self.committed] for v in self.live if len(v)>self.committed]
            self.inherited[len(carry)] += 1
            counts["inherited_visits"] += len(carry)
            counts["inherited_with_other_root"] += sum(other for _,other in carry)
            for d,v in enumerate(self.live):
                if len(v)>self.committed:
                    started,other=v[self.committed]
                    self.credit.append([self.row,self.committed,d,started,tick,other])


def replay(lanes, ticks, absolute):
    counts = Counter()
    missing = []
    for tick,event in enumerate(ticks):
        raw = event["work"] if absolute else event["rows"]
        work = [(s,v,i-lanes[s].prompt if absolute else i) for s,v,i in raw]
        widths = event.get("physical_widths",[len(work)])
        assert sum(widths) == len(work)
        start = 0
        for width in widths:
            group = work[start:start+width]
            roots = {s for s,_,i in group if i == lanes[s].committed}
            for s,v,i in group:
                owner = lanes[s]
                role = "historical" if i<owner.committed else "frontier" if i==owner.committed else "tentative"
                counts[role+"_rows"] += 1
                live = owner.live[v]
                if i==owner.committed and len(live)<i:
                    missing.append([owner.row,i,v,tick,"at_native_read"])
                assert len(live)==i, (owner.row,tick,v,i,len(live))
                live.append((tick,bool(roots-{s})))
            start += width
        losses = Counter()
        if "readouts" in event:
            decisions = event["readouts"]
        else:
            # The native fast path projects only final-depth roots and emits each immediately.
            decisions = [(s,v,i,lanes[s].words[i+1],False) for s,v,i in work if v+1==lanes[s].depth]
        for s,v,i,word,rejected in decisions:
            owner = lanes[s]
            if rejected:
                counts["rejections"] += 1
                for d,live in enumerate(owner.live):
                    losses[d] += max(0,len(live)-(i+1))
                    del live[i+1:]
            if v+1 == owner.depth:
                owner.publish(i,word,tick,counts,missing)
        expected = event.get("discarded_visits", [])
        if expected:
            assert [losses[v] for v in range(len(expected))] == expected
        counts["discarded_rows"] += sum(losses.values())
    h = Counter()
    for owner in lanes.values():
        assert owner.committed == len(owner.words)-1
        assert all(len(v)>=owner.committed for v in owner.live)
        h.update(owner.inherited)
    for name in ("historical_rows","frontier_rows","tentative_rows","inherited_visits","inherited_with_other_root"):
        counts.setdefault(name,0)
    counts["missing_at_publication"] = sum(m[-1]=="at_publication" for m in missing)
    counts["missing_at_native_read"] = sum(m[-1]=="at_native_read" for m in missing)
    counts["remaining_uncertain_rows"] = sum(len(v)-o.committed for o in lanes.values() for v in o.live)
    assert counts["frontier_rows"]+counts["inherited_visits"] == sum(o.depth*o.committed for o in lanes.values())
    assert counts["tentative_rows"] == counts["inherited_visits"]+counts["discarded_rows"]+counts["remaining_uncertain_rows"]
    return dict(ticks=len(ticks),clients={o.row:dict(depth=o.depth,words=len(o.words)) for o in lanes.values()},
                counts=dict(counts),inherited_visits_per_new_root=dict(sorted(h.items())),missing=missing)


def fixed_traces(directory):
    manifest = json.loads((ROOT/"trace-prompts.json").read_bytes())
    by = {r["row"]:r for r in manifest["requests"]}
    results = {}
    sources = {}
    paired = {}
    for name in (*OPEN,PACK):
        path = ROOT/(name+".jsonl")
        rows = records(path)
        sources[str(path)] = sha256(path.read_bytes()).hexdigest()
        assert rows[-1]["kind"]=="complete"
        if name in OPEN:
            clients = {r["row"]:r for r in rows if r["kind"]=="served"}
            slots = {r["slot"]:r["row"] for r in rows if r["kind"]=="admitted"}
            assert len(slots)==sum(r["kind"]=="admitted" for r in rows)==len(clients)
            checks = [r for r in rows if r["kind"]=="audit"]
            assert {r["row"] for r in checks} == set(clients)
            for r in checks:
                assert r["matched"] and r["words_match"] and r["kv_sha"]==r["native_kv_sha"]
                assert r["logits_sha"]==r["native_logits_sha"]
            lanes = {s:Owner(r,clients[r]["depth"],clients[r]["words"],by[r]["models"]["ouro"]["tokens"])
                     for s,r in slots.items()}
            ticks = [e for e in rows if e["kind"]=="tick"]
            answer = replay(lanes,ticks,True)
            # Independently count published words by the host clock, joining to the batch return.
            returned = [t["host_return_ns"] for t in ticks]
            assert returned == sorted(returned)
            for owner in lanes.values():
                c = clients[owner.row]
                times = c["deliveries_ns"]
                assert len(times)==len(c["words"]) and times==sorted(times)
                assert [bisect_left(returned,ts) for ts in times[1:]] == owner.publication_ticks
            answer["arrivals"] = sum(r["kind"]=="arrival" for r in rows)
            results[name] = answer
            if name in ("ouro-uniform-open-hold2","ouro-margin-open-hold2"):
                paired[name.split("-")[1]] = (
                    {o.row:o.words for o in lanes.values()}, [v for o in lanes.values() for v in o.credit])
        else:
            for run in (r for r in rows if r["kind"]=="service"):
                lanes = {i:Owner(c["row"],rows[0]["depth"],c["words"],0)
                         for i,c in enumerate(run["clients"])}
                checks = [r for r in rows if r["kind"]=="audit" and r["policy"]==run["policy"]]
                assert all(r["matched"] for r in checks) and len(checks)==len(lanes)
                results[name+"/"+run["policy"]] = replay(lanes,run["ticks"],False)
    save(directory/"fixed.json",dict(sources=sources,panels=results))
    assert paired["uniform"][0] == paired["margin"][0]
    sets = {key:{tuple(row[:3]) for row in vals} for key,(_,vals) in paired.items()}
    assert all(len(sets[k])==len(paired[k][1]) for k in sets)
    u,m=sets["uniform"],sets["margin"]
    comparison=dict(shared=len(u&m),uniform_only=len(u-m),margin_only=len(m-u),union=len(u|m))
    per_client={r:dict(shared=sum(t[0]==r for t in u&m),uniform_only=sum(t[0]==r for t in u-m),
                       margin_only=sum(t[0]==r for t in m-u)) for r in sorted(paired["uniform"][0])}
    save(directory/"paired.json",dict(counts=comparison,clients=per_client,
         fields=["row","input_index","visit","observed_work_tick","ancestor_published_tick","with_other_known_input"],
         retained={k:v[1] for k,v in paired.items()}))


def from_peer(peer, path):
    def blob(name):
        return subprocess.check_output(["git","-C",str(peer),"show",f"{CONTROL_COMMIT}:evidence/131/{name}"])
    raw, summary = blob("native.jsonl"), blob("report.json")
    records = list(map(json.loads,raw.splitlines()))
    data = dict(commit=CONTROL_COMMIT,native_sha256=sha256(raw).hexdigest(),report_sha256=sha256(summary).hexdigest(),
                cap=4,requests=[dict(id=r["id"],exit=[s["exit"] for s in r["steps"][1:]]) for r in records],
                upstream={k:json.loads(summary)[k] for k in ("passes_after_word","later_visible_read","full_cache_only")})
    save(path,data)


def check_positive(path, output):
    data = json.loads(path.read_bytes())
    missing = []
    for r in data["requests"]:
        depths = r["exit"]
        for i,d in enumerate(depths):
            for visit in range(d+1,data["cap"]+1):
                first = next((j for j in range(i+1,len(depths)) if depths[j]>=visit),None)
                missing.append([r["id"],i,visit,first])
    consumers = sum(m[-1] is not None for m in missing)
    bill = dict(passes_after_word=len(missing),later_visible_read=consumers,full_cache_only=len(missing)-consumers)
    assert bill==data["upstream"] and consumers>0
    save(output, dict(input_sha256=sha256(path.read_bytes()).hexdigest(),counts=bill,witnesses=missing))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--peer",type=Path,help="Import the pinned independent native-exit positive control")
    args=parser.parse_args()
    fixed_traces(args.directory)
    source=args.directory/"peer-exits.json"
    if args.peer:
        from_peer(args.peer,source)
    check_positive(source,args.directory/"positive.json")
