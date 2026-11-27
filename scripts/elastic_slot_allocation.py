"""Schedule mandatory roots and causally ready descendants against the same physical row-price menu."""

from collections import Counter
from math import prod

from elastic_copy_frontier import copied
from elastic_slot_prices import band


class SlotAllocator:
    def __init__(self, prices, policy):
        self.prices = prices
        self.policy = policy
        self.cursor = 0

    def choose(self, active, now_ns, cell_type):
        tasks = []
        owners = Counter()
        issued = {}
        for lane in active:
            issued[lane.slot] = lane.extend(int(lane.head == lane.tail))
            i = lane.head
            visit = sum(end > i for end in lane.front)
            tasks.append((lane,visit,i,lane.cells[i]))
            owners[lane.slot,visit] = 1
        roots = len(tasks)
        length = self.prices.length(max(len(l.ids)+l.head+1 for l in active))
        base = self.prices.cost(length,roots,roots) if length is not None else None
        possible = base is not None and 100*self.prices.cost(length,roots,roots+1) <= 105*base
        bill = base
        chosen = {(l.slot,i) for l,_,i,_ in tasks}
        picks = []
        while possible:
            candidates = []
            for lane in active:
                slot = lane.slot
                last = min(lane.tail+1, len(lane.cells), lane.head+5)
                for i in range(lane.head+1,last):
                    if (slot,i) in chosen:
                        continue
                    fresh = i == lane.tail
                    visit = 0 if fresh else sum(end > i for end in lane.front)
                    if i != lane.front[visit]+owners[slot,visit]:
                        continue
                    ancestors = lane.cells[lane.head:i]
                    token = None
                    if fresh:
                        parent = ancestors[-1]
                        token = parent.prediction
                        if token is None:
                            context = lane.ids + lane.words[:-1] + [c.token for c in ancestors]
                            proposal = copied(context,1)
                            token = proposal[0] if proposal else None
                        if token is None or token in lane.stops:
                            continue
                        if lane.info["mode"]=="sampling" and parent.after is None and (slot,i-1) not in chosen:
                            continue
                    distinct = len(owners)+int((slot,visit) not in owners)
                    # A longer candidate can move the entire tick to a different lookup length.
                    next_length = self.prices.length(max(len(l.ids)+j+1 for l,_,j,_ in tasks+[(lane,visit,i,None)]))
                    if next_length is None:
                        continue
                    price = self.prices.cost(next_length,distinct,len(tasks)+1)
                    if 100*price > 105*base:
                        continue
                    if self.policy=="uniform":
                        distance=(slot-self.cursor) % (max(l.slot for l in active)+1)
                        rank=(-distance,-i)
                    else:
                        bands=[band(c.margin) if c.margin is not None else None for c in ancestors]
                        if self.policy=="margin" and 0 in bands:
                            continue
                        probability=prod(.5 if b is None else self.prices.prob[lane.info["mode"]][b] for b in bands)
                        previous=lane.deliveries[-1] if lane.deliveries else 0
                        urgency=1+min(1,max(0,now_ns-previous)/lane.info["itl_ns"])
                        # Padding can give a zero discrete marginal price. Charge at
                        # least a share of the pass to avoid an infinite reward.
                        cost=max(price-bill,price/(len(tasks)+1))
                        rank=(probability*urgency/cost,-i,-slot)
                    candidates.append((rank,lane,visit,i,token,price))
            if not candidates:
                break
            _,lane,visit,i,token,bill=max(candidates,key=lambda item:item[0])
            if token is not None:
                lane.cells[i]=cell_type(token,lane.cells[i-1].after)
                lane.tail+=1
                issued[lane.slot]+=1
            tasks.append((lane,visit,i,lane.cells[i]))
            owners[lane.slot,visit]+=1
            chosen.add((lane.slot,i))
            picks.append([lane.slot,visit,i])
            self.cursor=lane.slot+1
        tasks.sort(key=lambda t:(t[0].slot,t[1],t[2]))
        return tasks,dict(roots=roots,length_ceiling=length,base_ns=base,estimated_ns=bill,
                          price_allows_expansion=possible,optional=picks,
                          starts=[issued[l.slot] for l in active])
