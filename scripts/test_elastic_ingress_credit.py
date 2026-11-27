"""Check ingress bounds, committed-output pacing and online admission on tiny clocks."""

from itertools import combinations_with_replacement
import unittest

from elastic_ingress_credit import available_ns, capacities, choose, split_room
from elastic_ingress_report import earliest_smooth


class IngressTests(unittest.TestCase):
    def test_earliest_release_is_the_coordinatewise_lower_bound(self):
        for ready in combinations_with_replacement(range(6),4):
            for limit in (1,2,4):
                schedules=[s for s in combinations_with_replacement(range(6),4)
                           if all(t>=r for t,r in zip(s,ready)) and all(b-a<=limit for a,b in zip(s,s[1:]))]
                self.assertEqual(earliest_smooth(ready,limit),list(map(min,zip(*schedules))))

    def test_uncut_budget_matches_direct_pause_and_all_native_readiness(self):
        ready=[2,6,9,13,16]
        due,limit,next_start=13,7,21
        offer=dict(arrival=5,due=due,prefill=3)
        caps=capacities(dict(deliveries_ns=ready,itl_limit_ns=limit),offer,next_start)
        feasible={"uncut_immediate_drain":[],"uncut_buffered_drain":[],"uncut_buffered_whole_drain":[]}
        for j,stop in enumerate(ready[:-1]):
            if not offer["arrival"]<=stop<=due:
                continue
            for pause in range(0,20):
                shifted=[r+(pause if i>j else 0) for i,r in enumerate(ready)]
                if shifted[-1]>next_start:
                    continue
                smooth=earliest_smooth(shifted,limit)
                if smooth[0]==ready[0]:
                    if stop+pause<=due:
                        feasible["uncut_buffered_drain"].append(pause)
                    if stop+offer["prefill"]<=due and pause>=offer["prefill"]:
                        feasible["uncut_buffered_whole_drain"].append(pause)
                if stop+pause<=due and max(b-a for a,b in zip(shifted,shifted[1:]))<=limit:
                    feasible["uncut_immediate_drain"].append(pause)
        for name,choices in feasible.items():
            self.assertEqual(caps[name]["ns"],max(choices))

    def test_split_profile_and_no_lookahead(self):
        ready=[0,2,5]
        for due in range(12):
            # Native tokens take the last 2 and 3 slots of successive four-slot cycles.
            occupied={2,3,5,6,7}
            self.assertEqual(split_room(ready,0,due,4),sum(t not in occupied for t in range(due)))
        reserve=available_ns(last_release=10,queued=3,spacing=4,now=12,resume=3)
        offers=[dict(row=i,arrival=a,due=d,prefill=p,whole=w)
                for i,(a,d,p,w) in enumerate(((13,19,2,4),(8,14,3,5),(9,24,2,12),(9,22,2,11)))]
        self.assertEqual(reserve,11)
        self.assertEqual(choose(offers,12,reserve)["row"],3)


if __name__=="__main__":
    unittest.main()
