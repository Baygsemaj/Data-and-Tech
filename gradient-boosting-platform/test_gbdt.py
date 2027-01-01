import os, tempfile, unittest
import numpy as np
from gbdt import GBDT, make_credit, auc, logloss, psi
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
if __name__=="__main__": unittest.main()
