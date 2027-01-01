import unittest
from search import SearchEngine, make_corpus, ndcg
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=SearchEngine()
        for i,t,m in make_corpus(400): cls.e.add(i,t,m)
    def test_ranking_quality(self):
        ranked=[d for d,_ in self.e.search("option pricing volatility",10)]
        rel={d:(2 if self.e.meta[d]["topic"]=="finance" else 0) for d in self.e.docs}
        self.assertGreater(ndcg(ranked,rel),0.9)
    def test_phrase_and_filter_and_autocomplete(self):
        e=SearchEngine(); e.add(1,"machine learning models",{"topic":"data"})
        e.add(2,"learning machine parts",{"topic":"sport"})
        self.assertEqual(e.phrase_search("machine learning"),[1])
        self.assertEqual([d for d,_ in e.search("machine",filters={"topic":"sport"})],[2])
        self.assertIn("machine",e.autocomplete("mac"))
if __name__=="__main__": unittest.main()
