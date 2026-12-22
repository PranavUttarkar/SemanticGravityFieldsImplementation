import unittest
import numpy as np
from fast_memory import fit_predict, quantized, sample
from unified import Unified


class Reader:
    ids = staticmethod(list)


class UnifiedTests(unittest.TestCase):
    def test_association(self):
        data = np.arange(20480,dtype='I')
        for fit in (fit_predict,quantized):
            losses = fit(data,np.array([2,31000],dtype='I'))
            self.assertGreater(losses[0],losses[1])
        self.assertEqual(sample('alpha beta gamma',3),'alpha beta gamma')
        self.assertEqual(sample(''),'')

    def test_bridge(self):
        body = '\n\n'.join(f'Entry {i}\nName {i}\nDescription of record {i} with a secondary label.'
                           for i in range(140))
        doc = Unified(body,True)
        try:
            doc.reads = 0
            self.assertTrue(doc.titles)
            hits = doc.follow('Where was Name 67 born?')
            self.assertEqual(len(hits),1)
            self.assertIn('record 67 ',hits[0])
        finally:
            doc.close()

    def test_disjoint_random_folds_preserve_order(self):
        text = ' '.join('word'+str(i) for i in range(85))
        def check(train,test):
            self.assertFalse(set(train)&set(test))
            return np.ones(len(test))
        self.assertEqual(sample(text,fit=check,shuffle=True),text)

    def test_multiple_reads(self):
        doc = Unified(''.join(f'Object id{i} is associated with parcel {i}.\n' for i in range(2000)),True)
        try:
            for i in (823,1352,823):
                result = ''.join(doc.retrieve(Reader(),f'Locate id{i}',budget=125))
                self.assertIn(f'parcel {i}.',result)
                self.assertLessEqual(len(result),125)
        finally:
            doc.close()

    def test_frozen_summary(self):
        doc = Unified(('kiwi chickadee bluebell ' * 250)+'A private label here.',True)
        try:
            frozen = doc.view
            self.assertTrue(frozen)
            doc.retrieve(Reader(),'Summarize the document')
            self.assertEqual(frozen,doc.view)
        finally:
            doc.close()
