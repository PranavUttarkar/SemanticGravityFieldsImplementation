import unittest

import torch
from torch.nn import functional as F

from hybrid import Index, branch, Config
from field import Field
from recurrence import recurrence
from sparse import attend,bounds,quest


class HybridTests(unittest.TestCase):
    def test_quest_exact_when_all_pages_fit(self):
        gen = torch.Generator().manual_seed(232)
        for length in (32,47,128):
            q,k,v = [torch.randn(*shape,generator=gen) for shape in
                     [(3,1,16),(length,16),(length,16)]]
            got = quest(q,k,v,bounds(k[:16],16))
            expected = F.scaled_dot_product_attention(q,k,v,scale=1.)[None]
            torch.testing.assert_close(got,expected,atol=2e-6,rtol=1e-5)

    def test_page_routing(self):
        k = torch.zeros(49,8)
        k[:16,0] = 5
        k[16:32,0] = -5
        q = torch.zeros(2,1,8)
        q[:,0,0] = torch.tensor([1.,-1.])
        y = quest(q,k,k,bounds(k[:32],16),budget=32)
        self.assertGreater(y[0,0,0,0].item(),4.9)
        self.assertLess(y[0,1,0,0].item(),-4.9)

    def test_branch(self):
        f = Field(Config(anchor=4,window=508,wells=0),torch.empty(0,2,8))
        f.read(torch.ones(400,2,8),torch.ones(400,dtype=torch.bool))
        g = branch([f])[0]
        g.read(torch.ones(200,2,8),torch.ones(200,dtype=torch.bool))
        self.assertEqual((len(f.exact),len(g.exact)),(400,512))
        self.assertEqual(f.length,400)

    def test_causal_bank(self):
        f = Field(Config(),torch.empty(0,2,8))
        f.memory = (torch.randn(50,8),torch.randn(50,8),torch.ones(50))
        q = torch.randn(2,3,8)
        k = torch.randn(3,8)
        mask = torch.full((3,3),-torch.inf).triu(1)
        y = attend(q,k,k,mask,f)
        q[:,-1].neg_()
        torch.testing.assert_close(y[:,:,:2],attend(q,k,k,mask,f)[:,:,:2])

    def test_sealed(self):
        idx = Index('short example\n'*20)
        with self.assertRaises(Exception):
            idx.db.execute("INSERT INTO doc VALUES('late')")
        idx.close()

    def test_region(self):
        self.assertFalse(recurrence(''))
        text = 'apple water river\n'*600
        self.assertLessEqual(len(recurrence(text)),384)


class PackedTests(unittest.TestCase):
    def test_two_hop_controls(self):
        from packed import Packed,ExactPages
        class Stub:
            ids = staticmethod(list)
        source = ('The elmville archive refers to redstone.\n'+
                  'Other entries are irrelevant.\n'*2200+'The redstone depot uses code 238.\n')
        for cls in (Packed,ExactPages):
            store = cls(source)
            try:
                self.assertNotIn('238',''.join(store.retrieve(Stub,'Where is elmville?',1)))
                self.assertIn('238',''.join(store.retrieve(Stub,'Where is elmville?',2)))
            finally:
                store.close()

    def test_stream_collision_rejection(self):
        from adaptive import Adaptive
        class Stub:
            ids = staticmethod(list)
        body = 'word list\n'+('apple river cloud '*6000)+'above common question\n'
        doc = Adaptive(body,robust=True)
        try:
            self.assertEqual(doc.sketch,4194304)
            self.assertEqual(doc.retrieve(Stub,'Question: which terms occur above?'),
                             list(doc.header+'\n'+doc.view)[:1320])
        finally:
            doc.close()
