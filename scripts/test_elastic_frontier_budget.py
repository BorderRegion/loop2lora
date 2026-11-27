"""Cross-check the priced two-stream scheduler against small unpruned schedules."""

from functools import cache
from itertools import combinations
import unittest

from elastic_entry_clock import WidthPrices
from elastic_frontier_budget import Schedule, lane_moves


CORE = (0, 6, 8, 10, 12)
HEAD = (0, 2, 3, 4, 5)


def brute(reveals, limits, extra, immediate):
    horizon = len(reveals[0]) + 1

    @cache
    def visit(state, time, receipts):
        if min(state) == 4:
            return True
        available = []
        for stream in range(2):
            offset = stream * horizon
            first = next((i for i in range(horizon) if state[offset+i] < 4), horizon)
            for i in range(first, min(horizon, first+2)):
                if i == 0 or state[offset+i-1] >= reveals[stream][i-1]:
                    available.append(offset+i)
        for width in range(1, len(available)+1):
            for rows in combinations(available, width):
                next_state = list(state)
                for index in rows:
                    next_state[index] += 1
                if any(next_state[i] > next_state[i-1] for i in rows if i % horizon):
                    continue
                ends = [i for i in rows if next_state[i] == 4]
                finish = time + CORE[width] + HEAD[len(ends)] + extra
                next_receipts = list(receipts)
                for i in ends:
                    next_receipts[i//horizon] = finish
                if immediate:
                    if any(state[(s+1)*horizon-1]<4 and finish-receipts[s]>limits[s] for s in (0,1)):
                        continue
                elif any(finish > (i%horizon+1)*limits[i//horizon] for i in ends):
                    continue
                if visit(tuple(next_state), finish, tuple(next_receipts)):
                    return True
        return False

    return visit((0,)*(2*horizon), 0, (0,0))


class FrontierTests(unittest.TestCase):
    def test_successor_observes_a_read_only_on_the_following_pass(self):
        moves = lane_moves((2, 0), 3)
        self.assertEqual({s[1] for s,_,_ in moves((1,0,0))}, {0})
        self.assertIn(((2,1,0),1,()), moves((2,0,0)))
        self.assertTrue(all(s[2]==0 for s,_,_ in moves((2,1,0))))
        self.assertNotIn(((2,3,0),1,()), moves((2,2,0)))

    def test_age_dominance_and_buffering_against_enumeration(self):
        core = WidthPrices(enumerate(CORE[1:], 1))
        head = WidthPrices(enumerate(HEAD[1:], 1))
        for pair in (((4,), (4,)), ((1,), (3,)), ((0,), (0,))):
            for limits in ((34,34), (52,32), (43,39)):
                schedule = Schedule(pair, limits, core, head)
                for mode in ("immediate","paced"):
                    outcome = schedule.threshold(mode)
                    # Verify both sides of the computed integer cutoff, with no Pareto pruning.
                    cutoff = outcome.get("max_extra_ns", -1)
                    for tax in set((max(cutoff, 0), cutoff+1, 0)):
                        with self.subTest(pair=pair, limits=limits, mode=mode, tax=tax):
                            self.assertEqual(brute(pair,limits,tax,mode=="immediate"), tax<=cutoff)
                    if cutoff >= 0 and mode == "immediate":
                        self.assertTrue(outcome["witness"]["immediate_pass"])


if __name__ == "__main__":
    unittest.main()
