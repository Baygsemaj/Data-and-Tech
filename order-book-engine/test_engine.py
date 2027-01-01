import os, tempfile, unittest
from engine import Order, OrderBook, simulate
class T(unittest.TestCase):
    def test_price_time_priority_and_partial(self):
        b=OrderBook()
        b.submit(Order(1,"sell",10,101)); b.submit(Order(2,"sell",10,100)); b.submit(Order(3,"sell",5,100))
        fills=b.submit(Order(4,"buy",12,100))
        self.assertEqual([(f.resting_id,f.qty,f.price) for f in fills],[(2,10,100),(3,2,100)])
        self.assertEqual(b.best_ask(),100); b.check_invariants()
    def test_market_cancel_and_analytics(self):
        b=OrderBook(); b.submit(Order(1,"buy",10,99)); b.submit(Order(2,"sell",10,101))
        self.assertEqual((b.spread(),b.mid()),(2,100.0))
        self.assertTrue(b.cancel(1)); self.assertFalse(b.cancel(99))
        fills=b.submit(Order(3,"buy",4,None)); self.assertEqual(fills[0].price,101)
        self.assertEqual(b.vwap(),101.0)
    def test_simulation_invariants(self):
        book,stats=simulate(3000); self.assertTrue(book.check_invariants())
        self.assertGreater(stats["trades"],100)
        self.assertGreater(stats["icebergs"],0); self.assertGreater(stats["stops_submitted"],0)
    def test_iceberg_hides_reserve_and_refills(self):
        b=OrderBook()
        b.submit(Order(1,"sell",100,100,display_qty=10))
        self.assertEqual(b.depth("sell"),[(100,10)])   # reserve not shown
        fills=b.submit(Order(2,"buy",25,100))
        # Three display slices trade: 10 + 10 + 5, each a separate fill.
        self.assertEqual([f.qty for f in fills],[10,10,5])
        self.assertEqual(b.depth("sell"),[(100,5)])    # third slice, half gone
        b.check_invariants()
    def test_iceberg_refill_loses_time_priority(self):
        b=OrderBook()
        b.submit(Order(1,"sell",30,100,display_qty=10))
        b.submit(Order(2,"sell",10,100))
        fills=b.submit(Order(3,"buy",15,100))
        # Iceberg slice first, then order 2 jumps ahead of the refill.
        self.assertEqual([(f.resting_id,f.qty) for f in fills],[(1,10),(2,5)])
        b.check_invariants()
    def test_stop_market_parks_then_fires_on_trade(self):
        b=OrderBook()
        b.submit(Order(1,"buy",10,99)); b.submit(Order(2,"sell",10,101))
        self.assertEqual(b.submit(Order(3,"buy",5,None,stop_price=101)),[])
        self.assertEqual(b.depth("buy"),[(99,10)])     # parked, not in book
        self.assertEqual(len(b.pending_stops()),1)
        fills=b.submit(Order(4,"buy",4,101))           # prints at 101, fires stop
        self.assertEqual([(f.aggressor_id,f.qty,f.price) for f in fills],
                         [(4,4,101),(3,5,101)])
        self.assertEqual(b.pending_stops(),[]); b.check_invariants()
    def test_stop_limit_rests_if_limit_does_not_cross(self):
        b=OrderBook()
        b.submit(Order(1,"sell",10,100)); b.submit(Order(2,"sell",10,105))
        b.submit(Order(3,"buy",8,102,stop_price=100))  # stop-limit
        fills=b.submit(Order(4,"buy",10,100))          # clears 100, fires stop
        self.assertEqual([(f.aggressor_id,f.qty) for f in fills],[(4,10)])
        self.assertEqual(b.best_bid(),102)             # resting, ask is 105
        self.assertEqual(b.best_ask(),105); b.check_invariants()
    def test_stop_cancel_and_duplicate_id(self):
        b=OrderBook(); b.submit(Order(1,"sell",5,None,stop_price=90))
        with self.assertRaises(ValueError):
            b.submit(Order(1,"buy",5,100))
        self.assertTrue(b.cancel(1)); self.assertEqual(b.pending_stops(),[])
    def test_save_load_roundtrip(self):
        b=OrderBook()
        b.submit(Order(1,"sell",100,101,display_qty=10))
        b.submit(Order(2,"sell",10,102)); b.submit(Order(3,"buy",10,99))
        b.submit(Order(4,"buy",5,None,stop_price=101))
        b.submit(Order(5,"buy",4,101))                 # trades, fires stop 4
        b.submit(Order(6,"sell",7,None,stop_price=95)) # still parked
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"book.json"); b.save(path)
            self.assertFalse(os.path.exists(path+".tmp"))
            loaded=OrderBook.load(path)
        self.assertEqual(loaded.depth("sell"),b.depth("sell"))
        self.assertEqual(loaded.depth("buy"),b.depth("buy"))
        self.assertEqual(loaded.pending_stops(),b.pending_stops())
        self.assertEqual(loaded.trades,b.trades)
        self.assertEqual(loaded.last_price,b.last_price)
        # The loaded book keeps trading, iceberg reserve included.
        fills=loaded.submit(Order(7,"buy",15,101))
        self.assertEqual(sum(f.qty for f in fills),15)
        loaded.check_invariants()
if __name__=="__main__": unittest.main()
