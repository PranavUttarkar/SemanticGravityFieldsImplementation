import unittest
from types import SimpleNamespace
import numpy as np
import torch
from binding import Batch, scramble, model
from binding_data import anchors


class BindingTest(unittest.TestCase):
    def test_scramble(self):
        x = torch.arange(8*68).reshape(8,68)
        batch = SimpleNamespace(values=x,start=[0,5],ends=[0,5,8])
        y = scramble(batch).values
        self.assertTrue(torch.equal(x[:,:37],y[:,:37]))
        self.assertFalse(torch.equal(x,y))
        for a,b in [(0,5),(5,8)]:
            self.assertEqual(sorted(x[a:b,37].tolist()),sorted(y[a:b,37].tolist()))

    def test_missing_support(self):
        batch = SimpleNamespace(start=[0,2],ends=[0,2,6],required=[2,2],
                                y=np.array([1,0,1,0,0,1]))
        np.testing.assert_equal(Batch.hits(batch,np.zeros(6)),[0,0])
        np.testing.assert_equal(Batch.hits(batch,np.arange(6)*0+batch.y),[0,1])

    def test_scorer(self):
        self.assertEqual(sum(p.numel() for p in model(0).parameters()),1121)
        np.testing.assert_equal(anchors(np.zeros((2,35))),[0,0])

    def test_export(self):
        from binding_export import memory
        from contextlib import closing
        with closing(memory('Arden\nArden connects Elmwood.\n\nElmwood\nElmwood is a city.')) as store:
            hits = store.select('Where is Arden?')
            self.assertEqual(len(hits),2)
            self.assertTrue(all(np.isfinite(x) for _,x in hits))
