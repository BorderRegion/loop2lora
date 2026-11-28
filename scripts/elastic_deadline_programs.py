"""Build comparable target, charged draft and context-copy jobs for the E226 deadline test."""
import ctypes
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np

from elastic_arrival_envelope import digest
from elastic_flood_service import matched as prefix_matches
from elastic_matched_prices import matched
from elastic_source_program import fee


BASE = Path("evidence/225")
RAW = Path("evidence/226/drafts.jsonl")
NATIVE = Path("evidence/223/native.jsonl")
DRIVERS = (16122,16125,16134)
INF = 1 << 56


def read(path):
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class Block:
    source: str
    width: int
    delivered: int


@dataclass(frozen=True)
class Step:
    # The tariff key is (target width, total head positions, draft history upper bucket).
    kind: tuple
    due: int
    first: int = 0
    delivered: int = 0


def evidence():
    _,p,_,_=matched()
    critical=read(BASE/"critical.json")
    old=read(BASE/"cutoff.json")
    raw=[json.loads(line) for line in RAW.read_bytes().splitlines()]
    assert raw[-1]["kind"]=="complete"
    assert raw[0]["source_sha256"][str(NATIVE)]==digest(NATIVE)
    offers={}
    for rid in DRIVERS:
        o=p.by[rid]
        words=p.refs[rid]["words"]
        horizon=critical["pinned"][str(rid)]["successors"]
        copy=critical["copy"]["13"]["rows"][str(rid)]["candidates"]
        guesses=[]
        for entry in raw:
            if entry.get("row")==rid and entry["kind"]=="proposals":
                assert entry["first"]==len(guesses) and entry["depth"]==o.depth
                guesses.extend(entry["ids"])
        assert len(guesses)==horizon and len(copy)>=horizon
        offers[rid]={"mask":[prefix_matches(chain,words[i+1:]) for i,chain in enumerate(guesses)],
                     "copy":[item["matched"] for item in copy[:horizon]],"horizon":horizon}
    return p,critical["order"],old,offers


def bucket(length):
    return 128 if length<=128 else 512 if length<=512 else 2048


def choices(offers, i, remaining, sources):
    yield Block("native",1,1)
    for source in sources:
        hits=offers[source][i]
        for width in range(2,min(hits+1,remaining)+1):
            yield Block(source,width,width)


def tilings(offer, horizon, sources):
    def suffix(i):
        if i==horizon:
            yield ()
            return
        for block in choices(offer,i,horizon-i,sources):
            for rest in suffix(i+block.delivered):
                yield (block,)+rest
    return suffix(0)


def fixed(offer, request, horizon, width):
    result=[]
    anchor=0
    while anchor<horizon:
        w=min(width,request.cap-1-anchor)
        got=min(w,1+offer["mask"][anchor])
        result.append(Block("mask" if w>1 else "native",w,got))
        anchor+=got
    return result


def cheapest(p, rid, offer, horizon, sources, start=0):
    # This chooses legal correct lengths with hindsight. Only the isolated stream time is optimized.
    request=p.by[rid]
    best=[(0,()) for _ in range(horizon+1)]
    for i in reversed(range(start,horizon)):
        candidates=[]
        for block in choices(offer,i,horizon-i,sources):
            cost=request.depth*p.core[block.width]+p.head[block.width]
            if block.source=="mask":
                cost+=fee(p.profiles,[request.prompt+i],"2048_tail")+p.head[13]
            later,rest=best[i+block.delivered]
            candidates.append((cost+later,(block,)+rest))
        best[i]=min(candidates,key=lambda item:item[0])
    return best[start][1]


def operations(request, blocks):
    seq=[]
    index=0
    for block in blocks:
        if block.source=="mask":
            seq.append(Step((0,13,bucket(request.prompt+index)),INF))
        for level in range(request.depth):
            terminal=level+1==request.depth
            due=request.first_due+(index+1)*request.gap if terminal else INF
            seq.append(Step((block.width,block.width if terminal else 0,0),due,
                            index+1 if terminal else 0,block.delivered if terminal else 0))
        index+=block.delivered
    return seq


class Calendars:
    def __init__(self, p, library):
        self.p=p
        a64=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
        a32=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
        self.call=ctypes.CDLL(str(library.resolve())).earliest_calendar
        self.call.argtypes=[a64,ctypes.c_int,a32,a64,ctypes.c_int,a64,ctypes.c_int,a64,ctypes.c_int,
                            a64,ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")]
        self.call.restype=ctypes.c_int

    @lru_cache(maxsize=8192)
    def price(self, group, mixed):
        widths,heads,bands=zip(*group)
        w,h=sum(widths),sum(heads)
        lengths=[a for a in bands if a]
        if w+13*len(lengths)>64 or h>64 or (w and lengths and not mixed):
            return -1
        draft=fee(self.p.profiles,lengths,"2048_tail") if lengths else 0
        return max(self.p.core[w],draft)+self.p.head[h]

    @lru_cache(maxsize=64)
    def table(self, kinds, mixed):
        return np.array([self.price(group,mixed) for group in product(kinds,repeat=3)],dtype=np.int64)

    def solve(self, seq, rows, order, mixed):
        empty=(0,0,0)
        kinds=(empty,*sorted({s.kind for stream in seq for s in stream}))
        indices={kind:i for i,kind in enumerate(kinds)}
        steps=[np.array([(indices[s.kind],s.due) for s in stream],dtype=np.int64).reshape(-1,2) for stream in seq]
        gates=np.array([order.index(r) if r in order else len(order) for r in rows],dtype=np.int32)
        pref=np.array([(self.p.by[r].release,self.p.pref[r],self.p.by[r].first_due) for r in order],dtype=np.int64)
        moves=np.empty(len(order)+sum(map(len,seq)),dtype=np.uint8)
        used=self.call(pref,len(order),gates,steps[0],len(steps[0]),steps[1],len(steps[1]),steps[2],len(steps[2]),
                       self.table(kinds,mixed),len(kinds),moves)
        if used<0:
            return None
        now=issued=0
        pos=[0,0,0]
        costs=[]
        delivered={r:[] for r in rows}
        for move in moves[:used].tolist():
            if move==8:
                r=order[issued]
                now=max(now,self.p.by[r].release)+self.p.pref[r]
                assert now<=self.p.by[r].first_due
                issued+=1
            else:
                ops=[]
                for j in range(3):
                    if move&(1<<j):
                        assert issued>gates[j]
                        ops.append((rows[j],seq[j][pos[j]]))
                        pos[j]+=1
                cost=self.price(tuple(s.kind for _,s in ops),mixed)
                assert cost>=0
                now+=cost
                assert all(now<=s.due for _,s in ops)
                for r,s in ops:
                    if s.delivered:
                        delivered[r].extend([now]*s.delivered)
            costs.append(now)
        assert pos==list(map(len,seq)) and issued==len(order)
        return dict(actions=moves[:used].tolist(),ends=costs,ready=delivered,finish_ns=now)
