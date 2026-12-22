import unittest
import zlib
import numpy as np

from packed import Packed
from learned_pages import cascade_index,cascade_evidence,select_budget,LearnedPages
from page_trial import normalize


class Reader:
    ids = staticmethod(list)


class PageTests(unittest.TestCase):
    def test_file_stream(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        raw = 'A'*65535+'\n\n'+'\n\n'.join(f'Entry\nCity {i}\nLabel{i} bridge.' for i in range(75))
        with TemporaryDirectory() as directory:
            path = Path(directory)/'example.txt'
            path.write_text(raw,encoding='utf8')
            x,y = cascade_index(raw),cascade_index(path)
            try:
                self.assertEqual(x.n,y.n)
                for index in (x,y):
                    index.file.seek(0)
                self.assertEqual(x.file.read(),y.file.read())
                self.assertEqual(x.select('What is label32?'),y.select('What is label32?'))
            finally:
                x.close()
                y.close()
    def test_slow_crossfit(self):
        from timescale import slow,choose
        train = np.resize(np.array([811,9001,811],dtype=np.uint32),40000)
        test = np.resize(np.array([811,9001,12834],dtype=np.uint32),4200)
        before = test.copy()
        logits = slow(train,test)
        self.assertGreater(logits[0],logits[2])
        np.testing.assert_array_equal(logits,choose(train,test))
        np.testing.assert_array_equal(test,before)

    def test_all_items_once(self):
        from word_trial import strict
        self.assertTrue(strict('Blue, green',['Green','blue']))
        self.assertFalse(strict('blue green green',['Green','blue']))

    def test_untitled(self):
        source = '\n\n'.join(f'Unique parcel item{i} is ticketed' for i in range(200))
        index = cascade_index(source,multiscale=True)
        try:
            self.assertIn('item77',''.join(cascade_evidence(index,Reader(),'Find item77')))
            self.assertLessEqual(index.reranked,80)
        finally:
            index.close()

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
