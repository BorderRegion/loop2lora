"""Localize the unavoidable repeated target positions and trace real context-copy proposals on their prefixes."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct

import numpy as np

from elastic_arrival_envelope import MANIFEST,digest
from elastic_copy_frontier import copied
from elastic_insertion_order_bounds import prefill_windows
from elastic_matched_prices import matched


def identifiers(path, rows, manifest):
    assert digest(path)==manifest["token_cache_sha256"]
    raw=json.loads(path.read_bytes())
    tokens={r:raw[str(r)]["ouro"] for r in rows}
    meta={r["row"]:r["models"]["ouro"] for r in manifest["requests"]}
    for r,ids in tokens.items():
        assert len(ids)==meta[r]["tokens"]
        assert sha256(struct.pack(f"<{len(ids)}I",*ids)).hexdigest()==meta[r]["sha256"]
    return tokens


def independent_copy(prefix,width):
    # Index all earlier occurrences by their complete key, keeping the last valid successor.
    for n in range(min(4,len(prefix)),0,-1):
        matches=[j for j in range(len(prefix)-n) if prefix[j:j+n]==prefix[-n:]]
        if matches:
            i=matches[-1]+n
            return prefix[i:i+width]
    return []


def copy_menu(prompt,words,offers,horizon,width):
    actual=[]
    for i in range(horizon):
        context=prompt+words[:i+1]
        proposal=copied(context,min(width-1,offers.cap-i-2))
        assert proposal==independent_copy(context,min(width-1,offers.cap-i-2))
        if 0 in proposal:
            proposal=proposal[:proposal.index(0)]
        matches=0
        for a,b in zip(proposal,words[i+1:]):
            if a!=b:
                break
            matches+=1
        actual.append(dict(anchor=i,proposal=proposal,matched=matches))
    return actual


def min_blocks(candidates,horizon):
    least=[0]+[10**6]*horizon
    previous=[0]*(horizon+1)
    for i in range(horizon):
        for j in range(i+1,min(horizon,i+1+candidates[i]["matched"])+1):
            if least[i]+1<least[j]:
                least[j],previous[j]=least[i]+1,i
    path=[]
    i=horizon
    while i:
        path.append(i-previous[i])
        i=previous[i]
    assert sum(path)==horizon and len(path)==least[-1]
    return least,path[::-1]


def relaxed_cut(p,order,rows,blocks):
    # Grant every non-root useful position for free; after the archive ends grant all later work for free.
    # All decode work for the four unpinned streams is also free in this test.
    early,late=prefill_windows(order,p.by,p.pref)
    points={0}
    for r in order:
        points.update((*early[r],*late[r],p.by[r].first_due,p.by[r].release))
    ends=points|{p.by[r].first_due+j*p.by[r].gap for r in rows for j in range(len(blocks[r]))}
    a,b=np.array([(x,y) for x in sorted(points) for y in sorted(ends) if x<y],dtype=np.int64).T
    pre=np.zeros_like(a)
    for r in order:
        overlap=lambda interval:np.maximum(0,np.minimum(b,interval[1])-np.maximum(a,interval[0]))
        pre+=np.minimum(overlap(early[r]),overlap(late[r]))
    need={}
    for r in rows:
        o=p.by[r]
        v=np.zeros_like(a)
        for j,n in enumerate(blocks[r]):
            v=np.maximum(v,n*o.depth*p.core[1]-np.maximum(0,o.first_due+j*o.gap-b))
        need[r]=np.maximum(0,v-np.maximum(0,a-early[r][1]))
    best=None
    for m in range(1,len(rows)+1):
        rate=max((k*p.core[1]*10**6+p.core[k]-1)//p.core[k] for k in range(1,m+1))
        for g in combinations(sorted(rows),m):
            d=sum(need[r] for r in g)
            deficit=d*10**6-(b-a-pre)*rate
            j=int(deficit.argmax())
            if deficit[j]>0 and (best is None or deficit[j]>best["excess_scaled"]):
                best=dict(rows=g,start=int(a[j]),end=int(b[j]),prefill_ns=int(pre[j]),demand_ns=int(d[j]),
                          rate_ppm=rate,excess_scaled=int(deficit[j]))
    return best


def main(source,cache,output):
    _,p,cohort,_=matched()
    data=json.loads(source.read_bytes())
    study=data["study"]
    assert len(study["orders"])==2
    viable=[i for i,c in enumerate(study["worlds"]["earliest"]["13"]) if c is None]
    index,=viable
    order=study["orders"][index]
    cut=study["worlds"]["earliest"]["1"][index]
    a,b=cut["interval"]
    rows=cut["pinned"]
    early,_=prefill_windows(order,p.by,p.pref)
    manifest=json.loads(MANIFEST.read_bytes())
    prompts=identifiers(cache,rows,manifest)
    needed,official={},{}
    for r in rows:
        o=p.by[r]
        n=data["clients"][str(r)]["earliest"]
        need,j=max((max(0,j*o.depth*p.core[1]-max(0,o.first_due+j*o.gap-b)-max(0,a-early[r][1])),j)
                   for j in range(n))
        assert len(p.refs[r]["words"])>=j+1
        needed[r]=dict(successors=j,deadline_ns=o.first_due+j*o.gap,demand_ns=need)
        official[r]=p.refs[r]["words"]
    assert sum(v["demand_ns"] for v in needed.values())==cut["demand_ns"]
    cells=(cut["excess_scaled"]+p.core[1]*10**6-1)//(p.core[1]*10**6)
    depths={p.by[r].depth for r in rows}
    depth,=depths
    studies={}
    for width in (2,13):
        curves={}
        per_row={}
        for r in rows:
            words=official[r]
            horizon=len(words)-1
            menu=copy_menu(prompts[r],words,p.by[r],horizon,width)
            curves[r],_=min_blocks(menu,horizon)
            j=needed[r]["successors"]
            _,blocks=min_blocks(menu,j)
            # An actual full-width verifier pays for proposed positions through the first mismatch.
            i=0
            direct=[]
            while i<j:
                w=min(1+len(menu[i]["proposal"]),j-i)
                got=min(menu[i]["matched"]+1,w)
                direct.append([w,got])
                i+=got
            per_row[r]=dict(known_words=len(words),critical_successors=j,ideal_blocks=blocks,
                            potential_extra_visits=depth*(j-len(blocks)),direct_width_and_commits=direct,
                            direct_core_and_head_ns=sum(depth*p.core[w]+p.head[w] for w,_ in direct),
                            native_solo_ns=j*(depth*p.core[1]+p.head[1]),candidates=menu)
        studies[width]=dict(rows=per_row,free_copy_interval_exclusion=relaxed_cut(p,order,rows,curves))
    with output.open("x") as f:
        json.dump(dict(parent=digest(source),manifest=digest(MANIFEST),order=order,pinned=needed,
                       no_speculative_neighbours=cut,minimum_extra_useful_target_cells=int(cells),
                       minimum_distinct_nonroot_positions=int((cells+depth-1)//depth),
                       cutoff_deadline_ns=max(v["deadline_ns"] for v in needed.values()),copy=studies,
                       scope="The 1–4 token longest suffix reads only each observed input prefix. All verified "
                             "non-root positions are granted for free in the interval upper bound. The direct "
                             "local comparator pays proposed wrong positions. Unknown continuations cannot tighten "
                             "these exclusions. No device service or full-window speed is inferred."),f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("source","cache","output"):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    main(args.source,args.cache,args.output)
