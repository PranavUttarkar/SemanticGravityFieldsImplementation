import unittest
import torch
from field import Config,Field
from clean import retrieve,shortlist,metric


class Plain(unittest.TestCase):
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
