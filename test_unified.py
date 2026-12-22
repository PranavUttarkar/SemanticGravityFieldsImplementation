import unittest
import numpy as np
from fast_memory import fit_predict, quantized, sample
from unified import Unified,normalize
from packed import page_blocks


class Reader:
    ids = staticmethod(list)


class UnifiedTests(unittest.TestCase):
    def test_preserve_medium_frequency_postings(self):
        from packed import Packed
        index = Packed(('fixture '+'x'*7900+'\n')*20,retain_common=True)
        try:
            self.assertEqual(len(index.candidates(b'fixture')),20)
        finally:
            index.close()

    def test_paragraph_control(self):
        from doc_memory import BM25, ParagraphMemory
        body = '\n\n'.join('Entry\nRecord '+str(i)+'\nA document about item'+str(i) for i in range(131))
        for cls in (BM25,ParagraphMemory):
            index = cls(body)
            try:
                for i in [0,11,12,129,130]:
                    self.assertIn('item'+str(i),''.join(index.retrieve(Reader(),'Where is item'+str(i)+'?')))
            finally:
                index.close()

    def test_staged_normalization(self):
        for n in (1199,1200,1201,16381,16382,32768):
            text = '  '+('g'*n)+' \t\n   café\u2007🍰   '+(' '*17000)
            expected = ' '.join(text.split())
            rows = list(normalize(text))
            self.assertTrue(all(len(r)<=1200 for r in rows))
            self.assertEqual(rows[0]+''.join(r[200:] for r in rows[1:]),expected)

    def test_paging_preserves_boundaries(self):
        text = 'a'*4096+'\n'+'é🍰\n'*5000+'x'*8192
        raw = text.encode()
        ref = []
        while raw:
            n = (raw.rfind(b'\n',4096,8192)+1 or 8192) if len(raw)>8192 else len(raw)
            ref.append(raw[:n])
            raw = raw[n:]
        self.assertEqual(list(page_blocks(iter(text))),ref)
        self.assertEqual(list(page_blocks(text)),ref)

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
