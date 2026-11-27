"""Independent small schedules for the pass-boundary and ancestry rules in E214."""

from itertools import product
import unittest

from elastic_copy_entry import price_fixed_clock
from elastic_entry_clock import WidthPrices, earliest_cells, first_receipt_pair


class EntryClockTest(unittest.TestCase):
    def test_price_with_paid_empty_capacity(self):
        menu = {1:4,3:7}
        prices = WidthPrices(menu.items())
        for cells, passes in product(range(8),range(5)):
            best = min(single*4+triple*7 for single,triple in product(range(9),repeat=2)
                       if single+triple>=passes and single+3*triple>=cells)
            self.assertEqual(prices.witness(cells,passes)["ns"],best)

    def test_earliest_visit_against_synchronous_dispatch(self):
        ref = {"words":[5,6,7,8]}
        for a,b,r0,r1 in product(range(1,9),range(1,9),range(3),range(2)):
            predictions = [[{target} if v==3 or mask>>v&1 else {0} for v in range(4)]
                           for mask,target in zip((a,b,0),ref["words"][1:])]
            runs = [r0,r1,0]
            table = earliest_cells(ref,predictions,runs,"recent")["cells"]
            known = {0}
            done = {}
            for t in range(1,13):
                for i in range(3):
                    if i in known:
                        known.update(range(i+1,i+runs[i]+1))
                dispatched = {}
                for v,i in product(range(4),range(3)):
                    if (i,v) in done:
                        continue
                    if (v==0 and i not in known) or (v>0 and (i,v-1) not in done):
                        continue
                    if i and (i-1,v) not in done and (i-1,v) not in dispatched:
                        continue
                    dispatched[i,v] = t
                for i,v in dispatched:
                    if i<2 and ref["words"][i+1] in predictions[i][v]:
                        known.add(i+1)
                done.update(dispatched)
            self.assertEqual(table,[[done[i,v] for v in range(4)] for i in range(3)])

    def test_midpass_receipts_including_two_in_same_pass(self):
        # Physical timeline: two receipts in pass 0, one in pass 1, one in pass 2.
        durations = [8,5,7]
        for cuts in product((0,1),repeat=3):
            for pre, between in product(range(3),repeat=2):
                original = [pre+2,pre+7,pre+between+10,pre+between+18]
                remaining = [0 if cut else d for cut,d in zip(cuts,durations)]
                kept = [(0 if cuts[0] else 2),(0 if cuts[0] else 7),
                        remaining[0]+(0 if cuts[1] else 2),
                        sum(remaining[:2])+(0 if cuts[2] else 5)]
                gaps = [b-a for a,b in zip([0]+kept,kept)]
                arm = dict(ticks=[dict(pass_ns=d) for d in durations], elapsed_ns=sum(durations)+pre+between,
                           clients=[dict(row=1,deliveries_ns=original)])
                result = price_fixed_clock(arm,[[0,0,1,2]],cuts,[(4,9)])["clients"][0]
                self.assertLessEqual(result["largest_gap_floor_ns"],max(gaps))
                self.assertLessEqual(result["earliest_credit_floor_ns"],max([0]+[t-4*i for i,t in enumerate(kept,1)]))
                self.assertTrue(all(gaps[j-1]>4 for j in result["irreducible_indices"]))
                if pre+between==0:
                    self.assertEqual(result["largest_gap_floor_ns"],max(gaps))

    def test_synchronous_first_receipt_has_four_necessary_visits(self):
        menu = WidthPrices([(1,10),(2,15)])
        result = first_receipt_pair(menu,menu,[(60,0),(60,0)])["models"]
        self.assertEqual(result["end"]["receipts_ns"],(60,60))
        self.assertEqual(result["start"]["receipts_ns"],(45,45))


if __name__=="__main__":
    unittest.main()
