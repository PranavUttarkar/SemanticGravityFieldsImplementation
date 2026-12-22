import unittest
import numpy as np
from active_memory import Channel,Belief,environment,simulate
from consolidation import compare


class Maintenance(unittest.TestCase):
    def test_one_bit(self):
        c = Channel((True,False))
        self.assertEqual(c.ask(1),0)
        with self.assertRaises(ValueError):
            c.ask(0)
        with self.assertRaises(ValueError):
            Channel((False,)).ask(-1)

    def test_separate_updates(self):
        values = np.array([1,0,0])
        a,b = Belief('active'),Belief('active')
        initial = b.counts.copy()
        a.decide(values,Channel((True,False,True)),replay=0)
        b.decide(values,Channel((True,False,True)),replay=0,consolidate=False)
        self.assertEqual(a.p,b.p)
        self.assertEqual(a.counts.sum(),initial.sum()+1)
        np.testing.assert_array_equal(initial,b.counts)

    def test_replay(self):
        trace = [(np.array([1,0,0]),(True,False,True)) for _ in range(23)]
        tape = {}
        a = compare(trace,21,10,'split',tape)
        self.assertEqual(len(tape),10)
        self.assertEqual(a,compare(trace,21,10,'split',tape,True))
        compare(trace,21,10,'pooled',tape,True)

    def test_simulator_keeps_bodies(self):
        data = [(str(i),'record '+str(i)) for i in range(100)]
        batches = list(environment(data,143))
        self.assertEqual([b for docs,_ in batches for t,b in docs],[b for _,b in data])
        self.assertEqual(simulate(data,143,'random',3)[1]['audits'],3)
