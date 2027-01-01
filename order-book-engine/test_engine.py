import unittest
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
if __name__=="__main__": unittest.main()
