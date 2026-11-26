"""Measure the opportunity for transferring states from literal prompt spans on natural text."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from struct import pack
from time import perf_counter


LENGTHS = (1, 2, 3, 4, 6, 8, 12)
PREFIX, FUTURE = 32704, 512
PANELS = ("076", "084", "085", "089")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(ids):
    return sha(pack(f"<{len(ids)}q", *ids))


def indexed(ids, prefix, k):
    targets = [tuple(ids[t-k:t]) for t in range(prefix, len(ids))]
    sources = {x: [] for x in targets}
    for successor in range(k, prefix):
        cue = tuple(ids[successor-k:successor])
        if cue in sources:
            sources[cue].append(ids[successor])
    info = {}
    for key, words in sources.items():
        if words:
            counts = Counter(words)
            highest = max(counts.values())
            modal = next(w for w in reversed(words) if counts[w]==highest)
            info[key] = (len(words),counts,words[-1],modal)
    rows = []
    for key, label in zip(targets, ids[prefix:], strict=True):
        if key not in info:
            rows.append([0,0,0])
            continue
        number, counts, latest, modal = info[key]
        flags = int(label==latest) + 2*int(label==modal) + 4*int(label in counts)
        rows.append([number, len(counts), flags])
    return rows


def check():
    ids = [1,2,3,1,2,4,1,2,3,1,2,4,1,2,1,2,3,1,2,4,9,1,2,4,9]
    n = 14
    for k in LENGTHS:
        expected = []
        for t in range(n, len(ids)):
            candidates = [ids[s+k] for s in range(n-k) if ids[s:s+k]==ids[t-k:t]]
            values = set(candidates)
            flags = 0
            if candidates:
                best = max(range(len(candidates)),key=lambda j:(candidates.count(candidates[j]),j))
                flags = (ids[t]==candidates[-1]) + 2*(ids[t]==candidates[best]) + 4*(ids[t] in values)
            expected.append([len(candidates),len(values),flags])
        if indexed(ids,n,k)!=expected:
            raise ValueError("incorrect lexical source or copied answer")


def run(root, output):
    from tokenizers import Tokenizer, __version__
    started = perf_counter()
    tokenizer_path = root/"assets/ouro/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_path))
    frozen = json.loads((root/"evidence/089/questions.json").read_text())
    manifest = json.loads((root/"evidence/028/model.json").read_text())
    if frozen["revision"]!=manifest["revision"] or frozen["prefix"]!=PREFIX:
        raise ValueError("unexpected data or model version")
    controls = {b["name"]:b["variants"][0] for b in frozen["books"]}
    seen = set()
    check()
    with output.open("x",buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, separators=(",",":"),allow_nan=False)+"\n")
        emit(kind="setup", revision=manifest["revision"], tokenizer_sha256=sha(tokenizer_path.read_bytes()),
             tokenizers=__version__, panels=PANELS, prefix=PREFIX, future=FUTURE, lengths=LENGTHS,
             observation_fields=["n_source","n_followers","flags:latest=1,modal=2,any=4"])
        for panel in PANELS:
            path = root/"evidence"/panel/"books.json"
            for row in json.loads(path.read_text())["books"]:
                name = row["name"]
                data = (root/f"scratch/pg19-{panel}"/Path(name).name).read_bytes()
                if sha(data)!=row["sha256"] or name in seen:
                    raise ValueError("changed or duplicated book")
                seen.add(name)
                text = data.decode()
                start = text.index(" ",len(text)//5)+1
                ids = tok.encode(text[start:start+400000],add_special_tokens=False).ids[:PREFIX+FUTURE]
                prefix_hash = digest(ids[:PREFIX])
                if len(ids)!=PREFIX+FUTURE or (name in controls and controls[name]!=prefix_hash):
                    raise ValueError("different token window")
                emit(kind="book", panel=panel, name=name, char_offset=start, object_generation=row["generation"],
                     source_sha256=row["sha256"], panel_sha256=sha(path.read_bytes()), prefix_sha256=prefix_hash,
                     continuation_sha256=digest(ids[PREFIX:]))
                for k in LENGTHS:
                    emit(kind="observations", name=name, k=k, rows=indexed(ids,PREFIX,k))
        if len(seen)!=9 or not set(controls)<=seen:
            raise ValueError("incomplete panel")
        emit(kind="complete", seconds=perf_counter()-started)


def statistics(rows):
    n = len(rows)
    hits = [x for x in rows if x[0]]
    matched = len(hits)
    p = matched/n
    return dict(positions=n, matched=matched, fraction=p, donors_median=median(x[0] for x in hits) if hits else None,
                unique_position=sum(x[0]==1 for x in hits), unique_follower=sum(x[1]==1 for x in hits),
                latest=sum(bool(x[2]&1) for x in hits), modal=sum(bool(x[2]&2) for x in hits),
                any_correct=sum(bool(x[2]&4) for x in hits),
                free_speed=1/(1-p) if p<1 else None, half_speed=1/(1-p/2))


def report(raw):
    records = [json.loads(s) for s in raw.read_text().splitlines()]
    if records[-1]["kind"]!="complete":
        raise ValueError("incomplete trace")
    books = {}
    pooled = {k:[] for k in LENGTHS}
    for r in records:
        if r["kind"]=="observations":
            if len(r["rows"])!=FUTURE:
                raise ValueError("incomplete natural continuation")
            pooled[r["k"]].extend(r["rows"])
            books.setdefault(r["name"],{})[r["k"]] = statistics(r["rows"])
    if len(books)!=9 or any(set(b)!=set(LENGTHS) for b in books.values()):
        raise ValueError("incomplete lengths or books")
    passes = sum(b[4]["free_speed"] is None or b[4]["free_speed"]>=1.3 for b in books.values())
    return dict(revision=records[0]["revision"], raw_sha256=sha(raw.read_bytes()), books=books,
                pooled={k:statistics(rows) for k,rows in pooled.items()}, four_word_free_pass=passes,
                advance=passes>=5, complete=records[-1])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command",required=True)
    collect = subs.add_parser("run")
    collect.add_argument("root",type=Path)
    collect.add_argument("output",type=Path)
    summary = subs.add_parser("report")
    summary.add_argument("raw",type=Path)
    args=p.parse_args()
    if args.command=="run":
        run(args.root,args.output)
    else:
        print(json.dumps(report(args.raw),indent=2,allow_nan=False))
