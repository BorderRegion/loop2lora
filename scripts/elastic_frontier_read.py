"""Choose actual intermediate readouts only at causal Ouro frontiers."""


class FrontierReads:
    def __init__(self, policy):
        self.policy = policy
        self.last_slot = -1
        self.selected = 0

    def plan(self, active, now_ns):
        starts, tasks, eligible, deadlines = [], [], [], {}
        for lane in active:
            outstanding = lane.tail-lane.head
            can_start = outstanding==0 or (outstanding<2 and self.policy not in ("cdb","one_read"))
            starts.append(lane.extend(1) if can_start else 0)
            root_finishes = lane.front[-2]>lane.head and lane.front[-1]==lane.head
            for visit,begin in enumerate(lane.front):
                for i in range(begin,begin+lane.backlog(visit)):
                    cell = lane.cells[i]
                    tasks.append((lane,visit,i,cell))
                    if (visit==len(lane.front)-1 or i!=lane.tail-1 or cell.prediction is not None
                            or lane.tail>=len(lane.cells) or lane.tail-lane.head-int(root_finishes)>=2):
                        continue
                    if self.policy=="fixed" and visit!=0:
                        continue
                    eligible.append((lane.slot,visit,i))
            last = lane.deliveries[-1] if lane.deliveries else 0
            deadlines[lane.slot] = last+lane.info["itl_ns"]
        if self.policy=="cdb" or (self.policy in ("one_read","one_launch") and self.selected):
            chosen = []
        elif self.policy=="fixed":
            chosen = eligible
        elif self.policy=="uniform":
            chosen = sorted(eligible,key=lambda r:(r[0]<=self.last_slot,r[0]))[:1]
        elif self.policy in ("deadline","one_read","one_launch"):
            # Prefer still attainable next deliveries, then the nearest deadline. Tie by slot.
            chosen = sorted(eligible,key=lambda r:(deadlines[r[0]]<now_ns,deadlines[r[0]],r[0]))[:1]
        else:
            raise ValueError("unregistered frontier policy")
        if chosen:
            self.last_slot = chosen[-1][0]
            self.selected += len(chosen)
        return tasks,dict(starts=starts,eligible=eligible,selected=chosen,now_ns=now_ns,deadlines=deadlines)
