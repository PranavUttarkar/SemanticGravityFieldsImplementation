"""Document reuse tests without internet or downloaded weights."""
import unittest
from types import SimpleNamespace
import torch
from clean import shortlist
from field import Field
from reuse import Document,preview
from spread import spread


class Model:
    def __init__(self):
        self.tok=self

    def ids(self,s):
        return list(s.encode('ascii'))

    def encode(self,s,add_special_tokens=False):
        return SimpleNamespace(ids=self.ids(s),offsets=[(i,i+1) for i in range(len(s))])

    def cache(self,cfg,full=False):
        return [Field(cfg,torch.empty(0,2,8),'full' if full else 'field')]

    def feed(self,cache,ids,logits):
        kv=torch.tensor(ids,dtype=torch.float32)[:,None,None].expand(-1,2,8)
        cache[0].read(kv,torch.ones(len(ids),dtype=torch.bool))


class Reuse(unittest.TestCase):
    def test_preview(self):
        for n in (40,512,513,16384,131072):
            ids=list(range(n))
            chosen=preview(ids)
            self.assertEqual(len(chosen),min(n,512))
            self.assertEqual(chosen[-320:],ids[-320:])
            self.assertEqual(chosen,sorted(set(chosen)))

    def test_immutable_branch(self):
        body='Elder Lake 123.\nGreen Valley 456.\n'+'Live.\n'*120
        model=Model()
        doc=Document(model,[1,2],body,'prefix')
        self.addCleanup(doc.close)
        old=doc.base[0].exact.clone()
        a,_,h=doc.prepare('Elder')
        model.feed(a,[7]*20,False)
        b,_,k=doc.prepare('Valley')
        self.assertNotEqual(h,k)
        c,_,h2=doc.prepare('Elder')
        self.assertEqual(h,h2)
        self.assertEqual(c[0].length+20,a[0].length)
        torch.testing.assert_close(old,doc.base[0].exact)

    def test_temporal_diversity(self):
        body=''.join(f'Readout number {i:03d}.\n' for i in range(80))
        model=Model()
        doc=Document(model,[1,2],body,'prefix')
        self.addCleanup(doc.close)
        records=spread(doc.db,'Readout',model,128)
        self.assertLessEqual(sum(len(s) for s,c in records),128)
        self.assertGreater(body.index(records[-1][0])-body.index(records[0][0]),500)
        self.assertEqual(shortlist(doc.db,'unrelated',model,128),[])
        self.assertEqual(spread(doc.db,'unrelated',model,128),[])
