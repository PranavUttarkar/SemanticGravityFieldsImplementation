import unittest
import numpy as np
from impact import Store,learn
from latest import last_probability
from world import generate
from world_ir import score
from world_updates import f1
from binding_export import Core


class WorldTests(unittest.TestCase):
    def test_random_world(self):
        docs,queries = generate(size=100,n=120)
        self.assertEqual((docs,queries),generate(size=100,n=120))
        self.assertEqual(set(map(lambda x:len(x[1]),queries)),{0,1,2})
        self.assertTrue(all(g<=set(docs) for _,g in queries))

    def test_newest(self):
        p = last_probability(np.array([2,0,1]),np.array([.5,.6,.7]))
        np.testing.assert_allclose(p,[.5,.09,.35])
        self.assertAlmostEqual(p.sum(),1-.5*.4*.3)

    def test_scoring(self):
        self.assertEqual(score(['x','y'],{'y':1,'x':2}),1)
        self.assertEqual(score([],{'x':2}),0)
        self.assertAlmostEqual(f1('10 tokens','10'),2/3,places=4)
        self.assertEqual(Core('invented')(np.zeros((3,68))).shape,(3,))

    def test_quantized(self):
        self.assertTrue((np.diff(learn(),axis=2)>=0).all())
        docs = ['Orange\nFruit','Green\nPeas','Blue\nSky']
        store = Store(docs)
        for mode in store.weights:
            self.assertEqual(store.rank('green',mode),[(1,docs[1])])
            self.assertEqual(store.rank('unseen',mode),[])

    def test_switch_pairs(self):
        from world_report import read
        for row in read('world_switch'):
            for arm in ['bm','last','recent','learned']:
                r = row[arm]
                self.assertEqual(r['switch'],r['first']*r['updated'])
                self.assertLessEqual(r['updated']+r['stale'],1)

    def test_compiled_results(self):
        from world_report import read
        for dataset,n in [('scifact',300),('nfcorpus',323),('scidocs',1000),('arguana',1406),('fiqa',648)]:
            rows = read('compiled_'+dataset)
            self.assertEqual(len(rows),n)
            self.assertEqual([r['id'] for r in rows],[r['id'] for r in read('speed_'+dataset)])
            for r in rows:
                for k in ('sparse','fixed','blend','learned'):
                    self.assertTrue(0<=r[k]<=1)
                    self.assertGreaterEqual(r[k+'_us'],r[k+'_rank_us'])
