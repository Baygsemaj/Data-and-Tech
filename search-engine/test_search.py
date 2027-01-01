import os, tempfile, unittest
from search import SearchEngine, graded_relevance, make_corpus, ndcg
QUERIES={"finance":"option pricing volatility hedging",
         "data":"python pipeline database query",
         "sport":"goal league striker penalty",
         "cooking":"recipe garlic sauce oven"}
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=SearchEngine()
        for i,t,m in make_corpus(800): cls.e.add(i,t,m)
    def test_ranking_quality_is_good_but_not_perfect(self):
        # Overlapping topics and graded relevance: NDCG should be
        # clearly useful and clearly below the old too-easy 1.00.
        scores=[]
        for topic,q in QUERIES.items():
            ranked=[d for d,_ in self.e.search(q,10)]
            scores.append(ndcg(ranked,graded_relevance(self.e,topic)))
        mean=sum(scores)/len(scores)
        self.assertGreater(mean,0.75)
        self.assertLess(mean,1.0)
        self.assertTrue(all(s<1.0 for s in scores))
    def test_phrase_and_filter_and_autocomplete(self):
        e=SearchEngine(); e.add(1,"machine learning models",{"topic":"data"})
        e.add(2,"learning machine parts",{"topic":"sport"})
        self.assertEqual(e.phrase_search("machine learning"),[1])
        self.assertEqual([d for d,_ in e.search("machine",filters={"topic":"sport"})],[2])
        self.assertIn("machine",e.autocomplete("mac"))
    def test_spelling_correction(self):
        self.assertEqual(self.e.correct("portfoilo"),"portfolio")
        self.assertEqual(self.e.correct("optoin"),"option")
        self.assertEqual(self.e.correct("portfolio"),"portfolio")  # known word
        self.assertEqual(self.e.correct("zzzzqq"),"zzzzqq")        # nothing close
        hits=self.e.search("portfoilo optoin")
        self.assertEqual(self.e.meta[hits[0][0]]["topic"],"finance")
        self.assertEqual(self.e.search("portfoilo",correct_spelling=False),[])
    def test_synonym_expansion(self):
        e=SearchEngine()
        e.add(1,"equity portfolio risk",{"topic":"finance"})
        e.add(2,"goal league striker",{"topic":"sport"})
        self.assertEqual([d for d,_ in e.search("stock")],[1])
        self.assertEqual(e.search("stock",expand_synonyms=False),[])
        # The word actually typed outranks a synonym-only match.
        e.add(3,"stock stock stock",{"topic":"finance"})
        self.assertEqual(e.search("stock")[0][0],3)
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"index.json")
            self.e.save(path)
            self.assertFalse(os.path.exists(path+".tmp"))
            loaded=SearchEngine.load(path)
        for q in QUERIES.values():
            self.assertEqual(loaded.search(q),self.e.search(q))
        self.assertEqual(loaded.meta,self.e.meta)
        self.assertEqual(loaded.doc_len,self.e.doc_len)
        self.assertEqual(loaded.phrase_search("option pricing"),
                         self.e.phrase_search("option pricing"))
        self.assertEqual(loaded.autocomplete("por"),["portfolio"])
        self.assertEqual(loaded.correct("optoin"),"option")
if __name__=="__main__": unittest.main()
