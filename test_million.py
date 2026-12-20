import unittest
from io import StringIO
from million import collapse, select
from stream_select import stream_select, blocks


class RetrievalTests(unittest.TestCase):
    def test_repetition_and_order(self):
        self.assertEqual(collapse('AAA\nBBB\nAAA\nCCC\n'), 'AAA\nBBB\nCCC\n')
        self.assertEqual(collapse(('x'*513+'\n')*2),('x'*513+'\n')*2)

    def test_long_query(self):
        # Character IDs make truncation and passage provenance easy to inspect.
        body = ''.join(f'Row {i} contains review material.\n' for i in range(4000))
        body += 'The yearly review for trans-Pacific has been deferred.\n'
        body += ''.join(f'Remaining records {i}\n' for i in range(4000))
        selected = select(body,'When is trans-Pacific up for review?',list,'focus')
        self.assertIn('has been deferred.', ''.join(selected))
        self.assertLessEqual(len(selected),768)

    def test_common_query_fallback(self):
        body = 'Hello document\n'*5000
        for method in ['unique','plain','focus']:
            selected = select(body,'What is the cost?',list,method)
            self.assertTrue(0<len(selected)<=768)

    def test_distinct_values_survive(self):
        body = 'Header\n' + 'Repeated filler\n'*1000
        for i in range(4):
            body += f'The morning shuttle reaches station {i}.\n' + 'Repeated filler\n'*1000
        text = ''.join(select(body,'Where does the morning shuttle stop?',list,'focus'))
        for i in range(4):
            self.assertIn(f'station {i}.',text)

    def test_disk_parity(self):
        for length in (65530,65536,65550,131073):
            body = 'a'*length + ' bridge by the bay\n' + 'b'*70000
            for q in ('bridge','common question','a',''):
                expected = select(body,q,list,'focus')
                self.assertEqual(stream_select(StringIO(body),q,list),expected)

    def test_disk_dedup(self):
        body = ('\n\nHeader\n\n' + 'z'*65536 + '\nHeader\n')*3
        self.assertEqual(''.join(blocks(StringIO(body))),collapse(body))
