"""Replay pre-issue removal of doomed first-loop inputs and recover native-prefix readouts."""

from dataclasses import dataclass
from itertools import accumulate

from elastic_copy_frontier import block_draft


@dataclass
class Input:
    word: int
    source: str
    reads: tuple = ()


class Lane:
    def __init__(self, prompt, reference, limit):
        self.prompt = prompt
        self.gold = reference["words"]
        self.stops = set(reference["eos"])
        self.limit = limit
        self.inputs = []
        self.head = 0

    def proposals(self, width):
        tail = len(self.inputs)
        if tail == self.limit-1 or self.gold[self.head] in self.stops:
            return []
        seed = self.gold[self.head] if self.head == tail else self.inputs[-1].reads[-1]
        if seed in self.stops:
            return []
        # The previously committed inputs remain in this CPU journal.
        history = self.prompt + [c.word for c in self.inputs] + [seed]
        following = block_draft(history, self.limit-1-tail, width-1, self.stops)
        return [Input(seed, "seed"), *(Input(word, "copy") for word in following)]

    def advance(self, new, rows, words, *, verify_rejections=False):
        self.inputs.extend(new)
        for v, i in rows:
            if len(self.inputs[i].reads) != v:
                raise ValueError("dispatched an unavailable visit")
        receipts, seen = [], []
        observed_reads = []
        for v, i in sorted(rows, key=lambda row: row[1]):
            if i >= len(self.inputs):
                continue
            word, reported_rejection = words[v,i]
            cell = self.inputs[i]
            if any(len(earlier.reads) < v for earlier in self.inputs[:i]):
                raise ValueError("unavailable previous KV")
            if i < len(self.gold)-1 and all(c.word == answer for c, answer in zip(self.inputs[:i+1], self.gold)):
                seen.append((i, v, word))
            cell.reads += (word,)
            mismatch = i+1 < len(self.inputs) and self.inputs[i+1].word != word
            if verify_rejections and mismatch != reported_rejection:
                raise ValueError("observed rollback changed")
            if mismatch:
                del self.inputs[i+1:]
            if v == 3:
                if i != self.head or (cell.word, word) != tuple(self.gold[i:i+2]):
                    raise ValueError("non-native commitment")
                self.head += 1
                receipts.append(i)
            observed_reads.append((v, i, word))
        return receipts, seen, observed_reads


def audit_service(records, offset, refs):
    arm = records[offset]
    for j, (client, ref) in enumerate(zip(arm["clients"], refs, strict=True), 1):
        audit = records[offset+j]
        if (audit["kind"], audit["row"], audit["policy"], audit["order"], audit["shallow_width"]) != (
                "audit", ref["row"], arm["policy"], arm["order"], arm["shallow_width"]):
            raise ValueError("unrelated numerical audit")
        checks = [(r["word"], r["logits_sha"], r["kv_sha"]) for r in audit["checks"]]
        gold = list(zip(ref["words"][1:], ref["logits"], ref["kv"], strict=True))
        if not audit["matched"] or client["words"] != ref["words"] or checks != gold:
            raise ValueError("native word, full logits or new KV differ")


def entry_replay(arm, refs, prompts, limits):
    sources = list(zip(prompts, refs, limits, strict=True))
    lanes = [Lane(*source) for source in sources]
    branches = {name: [Lane(*source) for source in sources] for name in ("copy", "all")}
    seen = [[[set() for _ in range(4)] for _ in ref["words"][1:]] for ref in refs]
    receipts = [[] for _ in lanes]
    masks = {name: [] for name in branches}
    issued = {kind: 0 for kind in ("seed", "copy")}
    removed = issued.copy()
    depth = 4
    for t, tick in enumerate(arm["ticks"]):
        cuts = {name: 0 for name in branches}
        reads = {(s,v,i): (w,reject) for s,v,i,w,reject in tick["readouts"]}
        if len(reads) != len(tick["readouts"]):
            raise ValueError("duplicate readout")
        consumed = set()
        for s, lane in enumerate(lanes):
            before = len(lane.inputs)
            new = lane.proposals(arm["shallow_width"])
            rows = [(v,i) for slot,v,i in tick["rows"] if slot == s]
            if [i for v,i in rows if v==0] != list(range(before, before+len(new))):
                raise ValueError("newly issued inputs disagree with causal copy source")
            # The original and each counterfactual need separate mutable input versions.
            proposals = {k: branch[s].proposals(arm["shallow_width"]) for k, branch in branches.items()}
            words = {(v,i): value for (slot,v,i),value in reads.items() if slot==s}
            completed, events, used = lane.advance(new, rows, words, verify_rejections=True)
            consumed.update((s,v,i) for v,i,_ in used)
            receipts[s].extend([t]*len(completed))
            for i,v,word in events:
                seen[s][i][v].add(word)
            n_survive = max(0, len(lane.inputs)-before)
            for j, cell in enumerate(new):
                issued[cell.source] += 1
                removed[cell.source] += int(j >= n_survive)
            for name, branch in branches.items():
                keep = max(n_survive, int(name=="copy" and bool(new)))
                cutoff = before+keep
                changed_rows = [(v,i) for v,i in rows if v != 0 or i < cutoff]
                cuts[name] += len(rows)-len(changed_rows)
                paid, _, kept_reads = branch[s].advance(proposals[name][:keep], changed_rows, words)
                if paid != completed or kept_reads != used or lane.inputs != branch[s].inputs or lane.head != branch[s].head:
                    raise ValueError("pre-issue removal changed live words, predictions, depth or verification")
        if consumed != set(reads):
            raise ValueError("unused recorded readout")
        for name in masks:
            masks[name].append(cuts[name])
    committed = {kind: 0 for kind in issued}
    for s, lane in enumerate(lanes):
        if lane.head != len(lane.gold)-1 or len(lane.inputs) != lane.head:
            raise ValueError("unfinished input stream")
        for i, cell in enumerate(lane.inputs):
            if len(cell.reads) != depth or any(word not in seen[s][i][v] for v,word in enumerate(cell.reads)):
                raise ValueError("missing surviving version of a true-prefix readout")
            committed[cell.source] += 1
    return dict(issued=issued, removed_same_pass=removed, surviving_to_commit=committed,
                cuts=masks, receipts=receipts, seen=seen)


def price_fixed_clock(arm, receipts, cuts, limits, core_prices=None):
    durations = [t["pass_ns"] for t in arm["ticks"]]
    start = [0, *accumulate(durations)]
    overhead = arm["elapsed_ns"]-start[-1]
    if overhead < 0:
        raise ValueError("overlapping measured passes")
    clients = []
    for client, ticks, (itl, ttft) in zip(arm["clients"], receipts, limits, strict=True):
        stamps = client["deliveries_ns"]
        offsets = []
        for j, stamp in zip(ticks, stamps, strict=True):
            lo = max(0, stamp-start[j]-overhead)
            hi = min(durations[j], stamp-start[j])
            if lo > hi:
                raise ValueError("delivery lies outside the measured pass")
            offsets.append((lo,hi))

        def relaxed(basis_points, core_scale=None):
            # Savings can be taken anywhere inside each eligible pass. Outside-pass time is free.
            saved = [dur*basis_points//10000 if n else 0 for dur,n in zip(durations,cuts,strict=True)]
            if core_scale is not None:
                for j, cut in enumerate(cuts):
                    if cut:
                        kept = len(arm["ticks"][j]["rows"])-cut
                        core_ns = core_prices.cost(kept,int(kept>0))[0]
                        saved[j] = min(saved[j], max(0,durations[j]-core_ns*core_scale//10000))
            remaining = [t-s for t,s in zip(durations,saved,strict=True)]
            baseline = [0,*accumulate(remaining)]
            gaps, earliest = [], []
            for i, (j, (lo,_)) in enumerate(zip(ticks,offsets,strict=True)):
                partial = max(0, lo-saved[j])
                earliest.append(baseline[j]+partial)
                if i == 0:
                    gap = earliest[-1]
                else:
                    p = ticks[i-1]
                    if j == p:
                        gap = max(0, stamps[i]-stamps[i-1]-saved[j])
                    else:
                        tail = max(0, durations[p]-offsets[i-1][1]-saved[p])
                        gap = tail+baseline[j]-baseline[p+1]+partial
                gaps.append(gap)
            return gaps, max([0]+[t-k*itl for k,t in enumerate(earliest,1)])

        lower_gaps, credit = relaxed(10000)
        late = [j for j,gap in enumerate(lower_gaps,1) if gap>itl]
        threshold = None
        if not late:
            lo, hi = -1, 10000
            while hi-lo>1:
                mid = (lo+hi)//2
                if max(relaxed(mid)[0]) <= itl:
                    hi = mid
                else:
                    lo = mid
            threshold = hi
        original_gaps = [b-a for a,b in zip([0]+stamps,stamps)]
        if any(g>orig for g,orig in zip(lower_gaps,original_gaps,strict=True)):
            raise ValueError("clock relaxation excluded actual receipt")
        worst = max(range(len(lower_gaps)),key=lower_gaps.__getitem__)
        clients.append(dict(row=client["row"], itl_ns=itl, ttft_ns=ttft,
                            actual_worst_gap_ns=max(original_gaps), irreducible_indices=late,
                            gap_floors_ns=lower_gaps,
                            largest_gap_floor_ns=lower_gaps[worst], largest_gap_index=worst+1,
                            source_passes_at_largest_gap=[ticks[worst-1] if worst else -1, ticks[worst]],
                            min_fraction_of_affected_pass_required_bp=threshold,
                            earliest_credit_floor_ns=credit, fits_donated_ttft=credit<=ttft))
        if threshold:
            clients[-1]["last_excluded_indices_below_threshold"] = [
                j for j,gap in enumerate(relaxed(threshold-1)[0],1) if gap>itl]
        if core_prices is not None:
            # Largest relative residual price that can still pass each necessary interval test.
            def could_fit(scale):
                return max(relaxed(10000,scale)[0]) <= itl
            max_scale = None
            if could_fit(0):
                lo, hi = 0, 10001
                while hi-lo>1:
                    mid = (lo+hi)//2
                    if could_fit(mid):
                        lo = mid
                    else:
                        hi = mid
                max_scale = lo
            floors = {str(scale):max(relaxed(10000,scale)[0]) for scale in (7000,10000)}
            clients[-1].update(max_retained_core_price_bp=max_scale,
                               largest_gap_floor_paying_retained_core_ns=floors)
    return dict(outside_pass_ns=overhead, changed_passes=sum(n>0 for n in cuts),
                charged_passes=len(durations), donated_ns=sum(d for d,n in zip(durations,cuts,strict=True) if n),
                immediate_count_upper=sum(not c["irreducible_indices"] for c in clients),
                buffered_count_upper=sum(c["fits_donated_ttft"] for c in clients), clients=clients)
