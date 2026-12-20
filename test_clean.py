import unittest
import torch
from field import Config,Field
from clean import retrieve,shortlist,metric


class Plain(unittest.TestCase):
    def test_sharpening(self):
        f=Field(Config(wells=1,sharpen=True,mass_bias=1.),torch.empty(0,2,8))
        f.absorb(torch.ones(1,2,8)*.1,torch.tensor([10]))
        f.mass[0]=50
        f.absorb(torch.ones(1,2,8),torch.tensor([20]))
        self.assertEqual(len(f.mass),1)
        self.assertEqual(f.mass.item(),51)
        torch.testing.assert_close(f.gist,torch.ones_like(f.gist))
    def test_expansion_only_quotes_originals(self):
        from neighborhood import expand
        text='Juniper Cove owns the refectory.\nThe refectory is near Canterbury.\nCanterbury receives fresh bread.\n'
        db=retrieve(None,text,[(i,i+1) for i in range(len(text))],len(text))
        self.addCleanup(db.close)
        model=type('Model',(),{'ids':staticmethod(str.split)})
        records=expand(db,'Juniper Cove',model,128)
        self.assertEqual(''.join(t for t,c in records),text)

    def test_equal_eviction(self):
        torch.manual_seed(127)
        fields=[Field(Config(wells=w,matched_bridge=True),torch.empty(0,2,8)) for w in (0,384)]
        for size in [128]*9+[39,23,1,1,1,1,128,128]:
            block=torch.randn(size,2,8)
            for f in fields:
                f.read(block,torch.ones(size,dtype=torch.bool))
            torch.testing.assert_close(fields[0].exact,fields[1].exact)
        self.assertEqual([len(f.mass) for f in fields],[0,384])

    def test_only_verbatim(self):
        text='VAR Alice = 100\nVAR Bob = Alice\nVAR Carol = Bob\n'
        db=retrieve(None,text,[(i,i+1) for i in range(len(text))],len(text))
        self.addCleanup(db.close)
        model=type('Model',(),{'ids':staticmethod(list)})
        self.assertEqual(shortlist(db,'Who is assigned 100?',model,128),[('VAR Alice = 100\n','')])
        self.assertEqual(shortlist(db,'Most frequent words?',model,128),[])

    def test_stale_number_fails(self):
        self.assertEqual(metric('update','1234567 corrected to 4567890',['4567890']),0)
        self.assertEqual(metric('lookup','1234567, 4567890',['4567890','1234567']),1)
