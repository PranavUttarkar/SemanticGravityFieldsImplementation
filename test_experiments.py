import unittest
from titles import passages
from compare import numbers
from audit_replay import associations


class TokenizerStub:
    tok = None
    def __init__(self):
        self.tok = self
    ids = staticmethod(list)
    decode = staticmethod(''.join)


class Experiments(unittest.TestCase):
    def test_counterfactuals(self):
        from challenge import transform
        original=' '.join(f'for green-key is: {i}.' for i in range(1000001,1000005))
        new,spaced,mapping=transform(original)
        self.assertEqual(transform(original),(new,spaced,mapping))
        self.assertEqual(len(set(mapping.values())),4)
        self.assertFalse(numbers(original)&numbers(new))
        self.assertEqual(new.replace('green-key','green key'),spaced)

    def test_symbolic_control(self):
        from orbital import Orbit
        store=Orbit(':memory:')
        self.addCleanup(store.close)
        for i,s in enumerate(['VAR FIRST = 482','VAR NEXT = VAR FIRST','VAR LAST = VAR NEXT','VAR OTHER = 700']):
            store.write(s,i)
        self.assertEqual(len(store.pick('Find 482',10)),3)
        records=store.pick('Find 482',10,resolve=True)
        self.assertEqual(records,[('VAR FIRST = 482\nVAR NEXT = 482\nVAR LAST = 482\n','')])

    def test_two_hop(self):
        body='Document 1:\nNorth Point (novel)\nNorth Point by Ella Brown. More.\n\nDocument 2:\nElla Brown\nElla Brown lives in London.'
        result=passages(body,'Who wrote North Point?',TokenizerStub(),128)
        self.assertEqual([s for s,_ in result],['North Point by Ella Brown.', 'Ella Brown lives in London.'])
        self.assertEqual(passages(body,'Where is South Point?',TokenizerStub(),128),[])
        self.assertLessEqual(sum(len(s) for s,_ in passages(body,'North Point',TokenizerStub(),30)),30)

    def test_ambiguous_link(self):
        body='Document 1:\nNorth Point\nElla Brown and Ana Black.\nDocument 2:\nElla Brown\nA.\nDocument 3:\nAna Black\nB.'
        self.assertFalse(passages(body,'North Point',TokenizerStub(),128))

    def test_numbers(self):
        self.assertEqual(numbers('1,234,567 or 1234567 or 12345678'),{'1234567'})

    def test_bindings(self):
        prompt='for blue-egg is: 1234567. for red-egg is: 9876543.'
        refs=['1234567','9876543']
        self.assertTrue(associations(prompt,'blue-egg: 1234567\nred-egg: 9876543',refs))
        self.assertFalse(associations(prompt,'red-egg: 1234567\nblue-egg: 9876543',refs))
        self.assertFalse(associations(prompt,'blue-egg: 1234567\nred-egg: 9876543\n5555555',refs))
