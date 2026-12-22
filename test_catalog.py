import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from catalog_bench import CONDITIONS,bm25,export,read,save,score
from catalog import bind
from relink import reconnect


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)/'trial'
        self.pairs = [('Mia','Mia likes roses.'),('Lou','Lou grows lavender.'),
                      ('Fox','Lou grows lavender.'),('Ada','Ada likes violets.')]
        self.cases = [('Who likes roses?',[],{'Mia\nMia likes roses.'}),
                      ('Who likes violets?',[],{'Ada\nAda likes violets.'})]
        export(self.root,self.pairs,self.cases)
        self.rows = [r for c in CONDITIONS for r in bm25(self.root,c)]
        self.out = Path(self.dir.name)/'answers.jsonl'

    def test_integrity(self):
        save(self.out,self.rows)
        self.assertEqual(score(self.root,self.out)['hotpot']['all_conditions'],1)
        titles = lambda c: sorted(t['title'] for t in read(self.root/(c+'.jsonl')))
        self.assertEqual(titles('clean'),titles('shuffled'))
        self.assertEqual(titles('clean'),titles('half'))
        (self.root/'half.jsonl').write_text('changed')
        with self.assertRaises(ValueError):
            score(self.root,self.out)

    def test_invalid(self):
        for j,rows in enumerate([self.rows[:-1],self.rows+self.rows[:1]]+
                [[dict(self.rows[0],hits=h),*self.rows[1:]] for h in ([1,1],[4],[True],[0,1,2,3])]):
            path = self.out.with_suffix('.'+str(j))
            save(path,rows)
            with self.assertRaises(ValueError):
                score(self.root,path)

    def test_binding(self):
        self.assertEqual(bind('Reading','Reading is a town.'),'Reading\nReading is a town.')
        self.assertEqual(bind('London','Reading is a town.'),'Reading\nReading is a town.')
        self.assertEqual(reconnect(['San Francisco'],['San Francisco Bay','San Francisco parks']),{0:'San Francisco'})
        self.assertEqual(reconnect(['Milan','London'],['London is large','Milan is older']),{0:'London',1:'Milan'})
