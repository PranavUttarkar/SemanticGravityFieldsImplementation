import unittest
import torch
from field import Field, Config, rotate, frame
from orbital import Orbit, focus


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

    def test_focus(self):
        records = [('A-77 is 45',''),('A-77 is 32',''),('A-7 is 15',''),('x-1 is 10','')]
        self.assertEqual(focus('a-77 and X-1?',records),records[:2]+records[3:])
        self.assertEqual(focus('unknown-id?',records),records)
        self.assertEqual(focus('price?',records),records)

    def test_summary_and_links(self):
        o = Orbit(':memory:')
        for pos, line in enumerate(['VAR AB = 71234', 'VAR BC = VAR AB',
                                    'VAR CD = VAR BC', 'blue blue blue blue blue blue']):
            o.write(line, pos)
        self.assertEqual(len(o.pick('assigned 71234?', 1)), 2)
        self.assertIn('order: blue,', o.pick('most frequent words?',3)[0][0])
        o.close()

    def test_read_protection(self):
        for _ in range(8):
            self.f.read(torch.randn(3,2,8), torch.ones(3,dtype=torch.bool),
                        torch.randn(2,3,8), torch.ones(4))
        self.assertGreater(self.f.usage.sum(), 0)

    def test_short_context_attention(self):
        full = Field(self.c,torch.empty(0,2,8),'full')
        freq = torch.rand(4)
        for _ in range(4):
            kv = torch.randn(3,2,8)
            q = torch.randn(3,8)
            outputs = []
            for field in [self.f,full]:
                data,p,pos,bias = field.read(kv,torch.ones(3,dtype=torch.bool))
                weights = (rotate(q,pos,freq) @ rotate(data[:,0],p,freq).T + bias).softmax(-1)
                outputs.append(weights @ data[:,1])
            torch.testing.assert_close(*outputs)

    def test_spacing_dense(self):
        x = frame(torch.arange(384.),4194304,47,944,639)
        self.assertTrue(x.min()>=47 and x.max()<=304.001)
        self.assertGreaterEqual(x.diff().min(),257/383-1e-4)

    def test_duplicate_key_bias(self):
        # Equal logits for m identical keys collapse exactly at log(m).
        logits = torch.tensor([1.,1.,1.,2.])
        values = torch.tensor([4.,4.,4.,-3.])
        merged = torch.tensor([1.,2.])+torch.tensor([3.,1.]).log()
        torch.testing.assert_close(logits.softmax(0) @ values,merged.softmax(0) @ values[[0,3]])

    def test_spans_use_original_positions(self):
        from run import spans
        text = "hi. test\n\n" + "a"*235
        # Single token straddles the first newline.
        offsets = [(0,2),(2,4),(4,10),(10,202),(202,len(text))]
        units = list(spans(text,offsets,50))
        self.assertEqual(''.join(s for s,_,_ in units),text)
        self.assertEqual(units[0][1:],(50,53))
        self.assertEqual(units[1][1:],(52,53))
        self.assertEqual(units[-1][2],55)
        self.assertLessEqual(max(len(s) for s,_,_ in units),192)
