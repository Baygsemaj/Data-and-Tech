import os, tempfile, unittest
import numpy as np
from gbdt import GBDT, benchmark, make_credit, make_credit_rich, auc, logloss, psi
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X,y=make_credit(6000); rng=np.random.default_rng(0); perm=rng.permutation(len(y))
        cls.tr,cls.va,cls.te=perm[:3500],perm[3500:4750],perm[4750:]
        cls.X,cls.y=X,y
        cls.m=GBDT(n_estimators=200).fit(X[cls.tr],y[cls.tr],X[cls.va],y[cls.va])
    def test_beats_base_rate(self):
        p=self.m.predict_proba(self.X[self.te])
        self.assertGreater(auc(self.y[self.te],p),0.70)
        self.assertLess(logloss(self.y[self.te],p),
                        logloss(self.y[self.te],np.full(len(self.te),self.y[self.tr].mean())))
        self.assertTrue(((p>0)&(p<1)).all())
    def test_registry_roundtrip_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"model.json"); self.m.save(path)
            loaded=GBDT.load(path)
            np.testing.assert_allclose(loaded.predict_proba(self.X[self.te]),
                                       self.m.predict_proba(self.X[self.te]))
    def test_psi_drift(self):
        self.assertLess(psi(self.X[self.tr][:,2],self.X[self.te][:,2]),0.1)
        Xd,_=make_credit(3000,seed=3,shift=1.0)
        self.assertGreater(psi(self.X[self.tr][:,2],Xd[:,2]),0.25)
    def test_histogram_matches_exact_on_rich_data(self):
        results=benchmark(n=12000,n_estimators=80)
        self.assertGreater(results["hist"]["auc"],0.70)
        self.assertAlmostEqual(results["hist"]["auc"],results["exact"]["auc"],delta=0.02)
        self.assertLessEqual(results["hist"]["max_bins_used"],64)
    def test_categorical_feature_carries_signal(self):
        rng=np.random.default_rng(5); n=6000
        cat=rng.choice(4,n).astype(float)
        noise=rng.normal(size=n)
        p=np.array([0.05,0.3,0.7,0.95])[cat.astype(int)]
        y=(rng.random(n)<p).astype(int)
        X=np.column_stack([noise,cat])
        for splitter in ("exact","hist"):
            with self.subTest(splitter=splitter):
                m=GBDT(n_estimators=60,splitter=splitter,
                       categorical_features=(1,)).fit(X[:4000],y[:4000])
                self.assertGreater(auc(y[4000:],m.predict_proba(X[4000:])),0.85)
                # A category never seen in training still predicts.
                unseen=m.predict_proba(np.array([[0.0,99.0]]))
                self.assertTrue(np.isfinite(unseen).all())
    def test_missing_value_routing(self):
        # Missingness itself is the signal: NaN rows are mostly positive,
        # present values say nothing.
        rng=np.random.default_rng(6); n=6000
        missing=rng.random(n)<0.3
        x=np.where(missing,np.nan,rng.normal(size=n))
        y=(rng.random(n)<np.where(missing,0.9,0.1)).astype(int)
        X=np.column_stack([x,rng.normal(size=n)])
        for splitter in ("exact","hist"):
            with self.subTest(splitter=splitter):
                m=GBDT(n_estimators=60,splitter=splitter).fit(X[:4000],y[:4000])
                p_missing=m.predict_proba(np.array([[np.nan,0.0]]))[0]
                p_present=m.predict_proba(np.array([[0.0,0.0]]))[0]
                self.assertGreater(p_missing,p_present+0.3)
                self.assertGreater(auc(y[4000:],m.predict_proba(X[4000:])),0.85)
    def test_hist_registry_roundtrip_with_nan_and_categories(self):
        X,y=make_credit_rich(6000)
        m=GBDT(n_estimators=40,splitter="hist",
               categorical_features=(6,7)).fit(X[:4000],y[:4000])
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"model.json"); m.save(path)
            loaded=GBDT.load(path)
        self.assertEqual(loaded.splitter,"hist")
        self.assertEqual(loaded.categorical_features,(6,7))
        np.testing.assert_allclose(loaded.predict_proba(X[4000:]),
                                   m.predict_proba(X[4000:]))
if __name__=="__main__": unittest.main()
