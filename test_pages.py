import unittest
import zlib

from packed import Packed
from learned_pages import cascade_index,cascade_evidence,select_budget,LearnedPages
from page_trial import normalize


class Reader:
    ids = staticmethod(list)


class PageTests(unittest.TestCase):
    def test_independent_posting_cap(self):
        # Two different tags share one 16-bit directory slot.
        difference = zlib.crc32(b'common') ^ zlib.crc32(b'token97156')
        self.assertFalse(difference & 0xffff00)
        self.assertTrue(difference & 255)
        raw = 'token97156 '+('common '+'x'*7900+'\n')*20
        for precise in [False,True]:
            index = Packed(raw,precise=precise)
            try:
                self.assertEqual(len(index.candidates(b'common')),0)
                self.assertEqual(len(index.candidates(b'token97156')),int(precise))
            finally:
                index.close()

    def test_selection(self):
        self.assertEqual(select_budget([],True),[])
        hits = [('one',-3.),('two',-5.),('three',-6.),('four',-7.)]
        self.assertEqual(select_budget(hits,True),['one'])
        self.assertEqual(select_budget(hits),['one','two','three'])
        self.assertEqual(normalize("The Blue-Jays!"),'bluejays')

    def test_after_seal(self):
        raw = '\n\n'.join('Entry\nSubject '+str(i)+'\nThis is entry label'+str(i) for i in range(110))
        index = cascade_index(raw)
        try:
            self.assertIsInstance(index,LearnedPages)
            for i in [10,67,10]:
                q = f'Who has label{i}?'
                reply = ''.join(cascade_evidence(index,Reader(),q))
                self.assertIn('label'+str(i),reply)
                self.assertIn('label'+str(i),''.join(cascade_evidence(index,Reader(),q,adaptive=True)))
            self.assertEqual(index.select('??'),[])
        finally:
            index.close()

    def test_short_source(self):
        index = cascade_index('The red bird departs at sunrise.')
        try:
            self.assertIn('sunrise',''.join(cascade_evidence(index,Reader(),'When?')))
        finally:
            index.close()
