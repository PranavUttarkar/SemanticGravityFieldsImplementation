import unittest
import torch
from field import Field, Config, rotate, frame
from orbital import Orbit


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.c = Config(anchor=2, span=24, window=5, bridge=3, wells=6, recall=3)
        self.f = Field(self.c, torch.empty(0,2,8))

    def test_rotation(self):
        x = torch.randn(32,8)
        p = torch.arange(32)
        f = torch.tensor([1.,0.1,0.,0.])
        torch.testing.assert_close(rotate(rotate(x,p,f),-p,f), x)
        torch.testing.assert_close(rotate(x,p,f)[:,2:4], x[:,2:4])

    def test_spacing(self):
        p = torch.tensor([4., 990., 991., 992., 993.])
        x = frame(p,1000,2,26,7)
        self.assertTrue((x.diff()>=1).all())
        self.assertEqual(x.min(), 2)
        self.assertLessEqual(x.max(), 18)

    def test_compression(self):
        tokens = torch.randn(303,2,8)
        for block in tokens.split(3):
            data, p, q, mask = self.f.read(block, torch.ones(3,dtype=torch.bool))
            self.assertLessEqual(len(self.f.gist), 6)
            self.assertLessEqual(len(self.f.exact), 9)
            self.assertTrue(p.max()<=26 and p.min()>=0)
            self.assertTrue(mask[0,-1].isneginf())
            self.assertEqual(len(p),len(data))
        f = self.f
        self.assertEqual(f.mass.sum()+len(f.exact),len(tokens))
        torch.testing.assert_close(f.exact[:2], tokens[:2])
        torch.testing.assert_close(f.exact[-5:],tokens[-5:])
        total = (f.gist*f.mass[:,None,None]).sum(0)+f.exact.sum(0)
        torch.testing.assert_close(total, tokens.sum(0),atol=3e-5,rtol=1e-5)

    def test_local_mask(self):
        f = Field(self.c, torch.empty(0,2,8), 'local')
        for _ in range(6):
            _,_,_,mask = f.read(torch.randn(128,2,8),torch.ones(128,dtype=torch.bool))
        self.assertTrue((mask.isfinite().sum(1)==512).all())

    def test_orbit(self):
        o = Orbit(':memory:')
        o.write('Alder permit 543',20)
        o.write('Alder permit 543',30)
        o.write('Alder gate 10',90)
        self.assertEqual(o.pick('alder permit?',50),[('Alder permit 543','')])
        o.close()
