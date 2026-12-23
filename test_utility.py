import json
import unittest
import numpy as np
from utility import match,bank,features,measure
from utility_policy import fit,load,MODEL,DOMAINS,predict,masks,audit
from utility_order import rotate


class UtilityTest(unittest.TestCase):
    def test_freeze(self):
        science = load('small','science')
        frozen = json.loads(MODEL.read_text())
        np.testing.assert_allclose(predict(fit(science),science),predict(frozen,science),atol=1e-8)
        audit(science,[load('small',d) for d in DOMAINS])

    def test_no_label_input(self):
        m = json.loads(MODEL.read_text())
        rows = load('small','reading')
        blind = [dict(x=r['x']) for r in rows]
        before = dict(masks(m,rows))
        after = dict(masks(m,blind))
        for k in before:
            np.testing.assert_array_equal(before[k],after[k])
            if k.endswith('50'):
                self.assertEqual(after[k].sum(),128)
            if k.endswith('75'):
                self.assertEqual(after[k].sum(),192)

    def test_rotate(self):
        for j in range(4):
            opts = ['fish','meat','eggs','bread']
            row,q,x,y,doc = rotate(({},'question',opts,j,'context'))
            self.assertEqual(x[y],opts[j])
            np.testing.assert_allclose(features(q,x,doc,[2,1]),features(q,opts,doc,[2,1]))

    def test_empty(self):
        db = bank([])
        try:
            text,x,source = match(db,'Which is best?',['Tea','Coffee'])
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(text,source)
            self.assertEqual(text,'')
        finally:
            db.close()

    def test_paired(self):
        def reader(text,k):
            return (np.array([1,0]) if text.startswith('Context:') else np.array([0,1])),10
        for j in (0,1):
            r = measure(reader,({},'q',['a','b'],0,'abc'),j)
            self.assertEqual((r['on']['ok'],r['off']['ok']),(1,0))
