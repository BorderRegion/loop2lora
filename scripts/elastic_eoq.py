"""PackLoop's first-deep-loop admission rule and its online estimators."""

from math import sqrt


class Admission:
    def __init__(self, depth):
        self.depth = depth
        self.pass_ns = None
        self.arrival_rate = 1.0
        self.denominator = [30.0] * depth
        self.rejects = [3.0] * depth
        self.waited = 0

    def choose(self, backlogs, drafts, narrow_ns, wide_ns):
        count = len(backlogs)
        total = sum(backlogs)
        hazard = sum(self.rejects[t]/self.denominator[t] for t in range(1, self.depth))
        tau = self.pass_ns
        share = narrow_ns/tau if tau else None
        threshold = sqrt(2*self.arrival_rate*wide_ns/(hazard*tau)) if tau else None
        if total == 0:
            reason = "empty"
        elif tau is None or share < .4:
            reason = "pipeline"
        elif not any(drafts):
            reason = "drain"
        elif self.waited > 2*max(threshold, 1)/self.arrival_rate:
            reason = "age"
        elif total/count >= threshold:
            reason = "batch"
        else:
            reason = "wait"
        self.waited = self.waited+1 if reason == "wait" else 0
        return dict(reason=reason, admit=reason not in ("empty", "wait"), narrow_ns=narrow_ns,
                    wide_ns=wide_ns, deep_attention_share=share, threshold=threshold, hazard=hazard,
                    rate=self.arrival_rate, prior_pass_ns=tau, waited_after=self.waited,
                    backlog=list(backlogs))

    def observe(self, tick, requests, elapsed_ns):
        visits = [0]*self.depth
        rejects = [0]*self.depth
        for _, t, _ in tick["rows"]:
            visits[t] += 1
        for _, t, _, _, mismatch in tick["readouts"]:
            rejects[t] += int(mismatch)
        self.arrival_rate = .97*self.arrival_rate + .03*visits[1]/requests
        for t in range(self.depth):
            self.denominator[t] = .998*self.denominator[t]+visits[t]
            self.rejects[t] = .998*self.rejects[t]+rejects[t]
        self.pass_ns = elapsed_ns if self.pass_ns is None else .95*self.pass_ns + .05*elapsed_ns


def interpolate(table, n, width, length):
    profile = table["profiles"][f"{n}x{width}"]
    lo, hi = profile
    if not lo["length"] <= length <= hi["length"]:
        raise ValueError("current context lies outside the measured interval")
    alpha = (length-lo["length"])/(hi["length"]-lo["length"])
    return tuple(lo[k]+alpha*(hi[k]-lo[k]) for k in ("narrow_ns", "wide_ns"))


class PackedPlan:
    def __init__(self, depth, width, policy, table=None):
        self.rule = Admission(depth)
        self.width = width
        self.policy = policy
        self.table = table

    def choose(self, active):
        starts = [lane.extend(self.width) for lane in active]
        backlog = [lane.backlog(1) for lane in active]
        length = max(len(lane.ids) + lane.tail for lane in active)
        priced = True
        if self.policy in ("pipeline", "force_pipeline"):
            narrow, wide = 0, 0
        elif self.policy == "force_blocks":
            # Purely a semantic check on draining/rejection under a deferred first deep visit.
            tau = self.rule.pass_ns or 1
            narrow, wide = tau, 8*tau
        else:
            entries = self.table["profiles"].get(f"{len(active)}x{self.width}", [])
            priced = bool(entries and entries[0]["length"] <= length <= entries[-1]["length"])
            narrow, wide = interpolate(self.table, len(active), self.width, length) if priced else (0, 0)
        choice = self.rule.choose(backlog, starts, narrow, wide)
        width = 8 if choice["deep_attention_share"] is not None and choice["deep_attention_share"] >= .4 else self.width
        choice.update(deep_width=width, current_length=length, priced=priced)
        tasks = []
        for lane in active:
            for visit, begin in enumerate(lane.front):
                if visit == 1 and not choice["admit"]:
                    continue
                count = min(lane.backlog(visit), width if visit else self.width)
                tasks.extend((lane, visit, i, lane.cells[i]) for i in range(begin, begin+count))
        return tasks, starts, choice

    def observe(self, tick, requests, elapsed_ns):
        self.rule.observe(tick, requests, elapsed_ns)
