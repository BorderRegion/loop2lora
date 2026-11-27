"""Independently replay frontier allocation, rollback, native outputs and first receipts."""

import argparse
import json
from pathlib import Path

from elastic_block_report import read_log, sha


def audit(arm, references, checks, mode):
    refs = references
    lanes = [dict(cells=[],head=0, receipts=c["delivery_ns"],gold=r["words"],last=0)
             for c,r in zip(arm["clients"],refs,strict=True)]
    rule = arm["policy"]
    did_read, next_after = 0, -1
    paid = [0]*4
    discarded = [0]*4
    first = mode=="paid" or rule in ("one_read","one_launch")
    budget = [r["limit"] for r in refs]
    # The input and the depth of every version are computed from earlier selected reads.
    launches, commits, reads = [0,0], [0,0], [0,0]
    choices = []
    for t,tick in enumerate(arm["ticks"]):
        due,eligible,expected,starts,active = {},[],[],[],[]
        for s,lane in enumerate(lanes):
            h, c = lane["head"],lane["cells"]
            if h>=budget[s]-1 or lane["gold"][h] in refs[s]["eos"] or (first and h):
                continue
            active.append(s)
            n = len(c)-h
            seed = lane["gold"][h] if not n else c[-1]["forecast"]
            start = (n==0 or (n==1 and rule not in ("cdb","one_read"))) and len(c)<budget[s]-1 and seed is not None
            # A stop in a draft inhibits its launch while the last live input continues to advance.
            start = bool(start and seed not in refs[s]["eos"])
            starts.append(int(start))
            if start:
                c.append(dict(word=seed,forecast=None,depth=0,draft=bool(n)))
                launches[s] += int(n>0)
            due[s] = lane["last"]+refs[s]["itl_ns"]
            root_finishes = c[h]["depth"]==3
            for v in range(4):
                for i in range(h,len(c)):
                    cell = c[i]
                    if cell["depth"]!=v:
                        continue
                    expected.append([s,v,i])
                    if (v<3 and i==len(c)-1 and cell["forecast"] is None and len(c)<budget[s]-1
                            and len(c)-h-int(root_finishes)<2 and (rule!="fixed" or v==0)):
                        eligible.append([s,v,i])
        if rule=="cdb" or (rule in ("one_read","one_launch") and did_read):
            selected = []
        elif rule=="fixed":
            selected = eligible
        elif rule=="uniform":
            selected = sorted(eligible,key=lambda z:(z[0]<=next_after,z[0]))[:1]
        else:
            selected = sorted(eligible,key=lambda z:(due[z[0]]<tick["now_ns"],due[z[0]],z[0]))[:1]
        if (starts,eligible,selected,expected,due)!=(tick["starts"],tick["eligible"],tick["selected"],tick["rows"],
                                                     {int(k):v for k,v in tick["deadlines"].items()}):
            raise ValueError("selected frontier differs from causally available inputs")
        if selected:
            did_read += len(selected)
            next_after = selected[-1][0]
        if len(eligible)>1 and len(selected)==1:
            choices.append([t,*selected[0]])
        for s,v,i in expected:
            c = lanes[s]["cells"]
            if any(cell["depth"]<=v for cell in c[:i]):
                raise ValueError("missing previous KV")
            c[i]["depth"]+=1
            paid[v]+=1
        observed = iter(tick["readouts"])
        lost = [0]*4
        for s,v,i in sorted(expected,key=lambda e:(e[0],e[2])):
            lane = lanes[s]
            c = lane["cells"]
            if i>=len(c) or (v<3 and [s,v,i] not in selected):
                continue
            rs,rv,ri,word,reject = next(observed)
            if [rs,rv,ri]!=[s,v,i] or reject!=(i+1<len(c) and c[i+1]["word"]!=word):
                raise ValueError("optional read applied to the wrong version")
            if reject:
                for dead in c[i+1:]:
                    for d in range(dead["depth"]):
                        lost[d]+=1
                del c[i+1:]
            c[i]["forecast"]=word
            if v==3:
                if i!=lane["head"] or word!=lane["gold"][i+1] or c[i]["word"]!=lane["gold"][i]:
                    raise ValueError("non-native or out-of-order commitment")
                lane["last"]=lane["receipts"][i]
                lane["head"]+=1
                commits[s]+=int(c[i]["draft"])
            else:
                reads[s]+=1
        if next(observed,None) is not None or lost!=tick["discarded_visits"]:
            raise ValueError("unexplained readout or rollback")
        discarded = [x+y for x,y in zip(discarded,lost,strict=True)]
    for s,(ref,rec,c) in enumerate(zip(refs,checks,arm["clients"],strict=True)):
        verified = lanes[s]["head"]
        if (rec["kind"],rec["row"],rec["order"],rec["policy"],rec["matched"])!=(
                "audit",ref["row"],arm["order"],rule,True):
            raise ValueError("missing independent numerical audit")
        actual = [(x["word"],x["logits_sha"],x["kv_sha"]) for x in rec["checks"]]
        gold = list(zip(ref["words"][1:],ref["logits"],ref["kv"],strict=True))[:verified]
        expected = min(1,len(ref["words"])-1) if first else len(ref["words"])-1
        if actual!=gold or c["words"]!=ref["words"][:verified+1] or verified!=expected:
            raise ValueError("incomplete native continuation")
    row = dict(policy=rule,order=arm["order"],commits=[l["head"] for l in lanes],
               issued_drafts=launches,verified_drafts=commits,optional_reads=reads,contested=choices,
               paid_by_visit=paid,rolled_back_by_visit=discarded)
    if mode=="paid":
        arrivals = [l["receipts"][0] for l in lanes]
        row.update(first_receipts_ns=arrivals,elapsed_ns=arm["elapsed_ns"],capture_ms=arm["capture_ms"],
                   all_first_on_time=all(a<=r["itl_ns"] for a,r in zip(arrivals,refs,strict=True)),
                   pass_widths=[sum(t["physical_widths"]) for t in arm["ticks"]])
    return row


def main(args):
    runs = []
    manifest = Path("evidence/207/trace-prompts.json")
    source = {r["row"]:r for r in json.loads(manifest.read_bytes())["requests"]}
    for path in args.logs:
        data = read_log(path)
        refs = [r for r in data if r["kind"]=="reference"]
        if not data or data[0]["manifest_sha256"]!=sha(manifest):
            raise ValueError("unrelated request source")
        panel = data[0]["panel"]
        prior = Path("evidence/213")/("dev-native.jsonl" if panel=="dev" else f"{panel}-service.jsonl")
        prior_setup,*prior_data = read_log(prior)
        if prior_setup["model_revision"]!=data[0]["revision"] or prior_setup["group"]!=data[0]["group"]:
            raise ValueError("unrelated native stop configuration")
        by_id = {r["row"]:r for r in prior_data if r["kind"]=="reference"}
        for ref in refs:
            ref["eos"] = by_id[ref["row"]]["eos"]
            ref["limit"] = min(source[ref["row"]]["output_budget"], data[0]["limit"])
        rows, incomplete = [], []
        for i,r in enumerate(data):
            if r["kind"]=="service":
                checks = data[i+1:i+1+len(refs)]
                if len(checks)!=len(refs) or any(a["kind"]!="audit" for a in checks):
                    incomplete.append(r["policy"])
                    continue
                rows.append(audit(r,refs,checks,data[0]["mode"]))
        runs.append(dict(file=str(path),sha256=sha(path),stop_source_sha256=sha(prior),mode=data[0]["mode"],panel=panel,
                         complete=data[-1]["kind"]=="complete",arms=rows,unaudited=incomplete))
    args.output.write_text(json.dumps(dict(runs=runs),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("logs",nargs="+",type=Path)
    main(p.parse_args())
