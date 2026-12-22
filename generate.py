"""Run an upstream RULER generator with a fast tokenizer adapter."""
import yaml
import hashlib
import json
import random
import nltk
from reference import rows
import argparse
import runpy
import sys
from pathlib import Path
from tokenizers import Tokenizer
nltk.data.path.insert(0, str(Path('.models/nltk').resolve()))

parser = argparse.ArgumentParser()
parser.add_argument('--length', type=int, default=4096)
parser.add_argument('--task', default='niah_single_1')
parser.add_argument('--samples', type=int, default=5)
parser.add_argument('--long', action='store_true', help='Memoize repeated sections for long NIAH. Require published hashes.')
parser.add_argument('--native-words', action='store_true', help='Disable archive-compatible word encoding')
parser.add_argument('--transfer-seed',type=int)
parser.add_argument('--qa-offset',type=int,default=1300)
parser.add_argument('--spread',action='store_true',help='Draw nonadjacent transfer questions')
parser.add_argument('--spread-start',type=int,default=2500)
args = parser.parse_args()
base = Path('.models/RULER/scripts/data').resolve()
sys.path[:0] = [str(base / 'synthetic'), str(base)]
import tokenizer
from constants import TASKS

class Fast:
    backend = Tokenizer.from_file('.models/gemma/tokenizer.json')

    def text_to_tokens(self, text):
        if args.long:
            return range(count(text))
        return self.backend.encode(text, add_special_tokens=False).ids


if args.long:
    from functools import lru_cache
    import re

    @lru_cache(maxsize=300000)
    def size(part):
        return len(Fast.backend.encode(part, add_special_tokens=False).ids)

    def count(text):
        if args.task in ('niah_multikey_2','niah_multikey_3'):
            # Gemma isolates each digit. Cache the intervening strings.
            total = 0
            for line in text.split('\n'):
                parts = re.split('[0-9]+|(?<=[a-z])-(?=[a-z])' if args.task=='niah_multikey_2' else '[0-9]+',line)
                total += len(line)+1+sum(size(p)-len(p) for p in parts if p)
            return total-1
        if args.task.startswith('qa'):
            parts = re.split(r'\n\nDocument (\d+):', text)
            return (size(parts[0]) + sum(4+len(i) for i in parts[1::2])
                    + sum(map(size, parts[2::2])))
        if args.task == 'fwe':
            head, _, tail = text.partition('coded words. ')
            body, sep, end = tail.partition('\n')
            return size(head+'coded words.') + sum(size(' '+w) for w in body.split(' ')) + size(sep+end)
        if args.task == 'cwe':
            total = 0
            for line in text.splitlines(keepends=True):
                if len(line) < 10000:
                    total += size(line)
                    continue
                parts = re.split(r' ?(\d+)\.', line)
                total += sum(len(i)+2 for i in parts[1::2])-1 + sum(map(size, parts[::2]))
            return total
        # Content-defined boundaries preserve cache hits after insertions.
        start = total = 0
        for m in re.finditer(r' the first | because |\nThe grass ', text):
            total += size(text[start:m.start()])
            start = m.start()
        return total + size(text[start:])

    original_split = nltk.tokenize.sent_tokenize

    @lru_cache(maxsize=2048)
    def split(part):
        return original_split(part)

    def sentences(text):
        start = 0
        result = []
        for m in re.finditer(r'\. (?=The )', text):
            result.extend(split(text[start:m.end()-1]))
            start = m.end()
        return result + split(text[start:])

    nltk.tokenize.sent_tokenize = sentences

def select_fast(*unused):
    # Empirical alignment with the paper's HF loading path after random.seed.
    # The native tokenizers backend alone does not advance Python's RNG.
    random.getrandbits(32)
    return Fast()

tokenizer.select_tokenizer = select_fast
spec = yaml.safe_load((base.parent/'synthetic.yaml').read_text())[args.task]
if not args.native_words and spec['task'] in ('niah','common_words_extraction'):
    import wonderwords
    original = wonderwords.random_word._get_words_from_text_file

    def compatible_words(filename):
        # Affected 8K lists contain jalape<U+FFFD>o. The archived bytes
        # correspond to reading the UTF-8 word list as Windows-1252.
        return [w.encode('utf8').decode('cp1252', errors='replace') for w in original(filename)]

    wonderwords.random_word._get_words_from_text_file = compatible_words
task = TASKS[spec['task']]
script = base / 'synthetic' / (spec['task']+'.py')
sys.argv = [str(script), '--save_dir', 'runs/' + str(args.length),
            '--save_name', args.task, '--tokenizer_path', 'gemma',
            '--tokenizer_type', 'hf',
            '--max_seq_length', str(args.length), '--tokens_to_generate', str(task['tokens_to_generate']),
            '--num_samples', str(args.samples), '--template', task['template'] + task['answer_prefix']]
if args.transfer_seed is not None:
    sys.argv[2] = f'runs/transfer-{args.transfer_seed}/{args.length}'
    if spec['task']=='qa' and not args.spread and args.qa_offset!=1300:
        sys.argv[2] = f'runs/transfer-{args.transfer_seed}-qa{args.qa_offset}/{args.length}'
    sys.argv += ['--random_seed',str(args.transfer_seed)]
    if spec['task']=='qa':
        sys.argv += ['--pre_samples',str(args.qa_offset)]
for key, value in spec['args'].items():
    sys.argv.extend(['--'+key, str(value)])
if args.spread and spec['task']=='qa':
    if args.transfer_seed is None:
        raise ValueError('Spread sampling is only for transfer sets')
    source = script.read_text(encoding='utf8')
    old = 'generate_input_output(index + args.pre_samples, used_docs)'
    assert source.count(old)==1
    # The answerable SQuAD development split has 5928 entries.
    indices = random.Random(args.transfer_seed).sample(range(args.spread_start,5900),args.samples)
    source = source.replace('except:\n                if used_docs > incremental:',
                            'except AssertionError:\n                if used_docs <= incremental: raise\n                if used_docs > incremental:')
    source = source.replace(old,'generate_input_output(spread_indices[index], used_docs)')
    exec(compile(source,str(script),'exec'),dict(__name__='__main__',__file__=str(script),spread_indices=indices))
elif args.long and spec['task']=='niah':
    import bisect

    class LazyWords:
        """Index the sorted adjective/noun product without millions of strings."""
        def __init__(self, adjs, nouns):
            self.nouns = sorted(set(nouns))
            self.groups = []
            self.ends = []
            for prefix in sorted({adj+'-' for adj in adjs}):
                if self.groups and prefix.startswith(self.groups[-1][0]):
                    self.groups[-1].append(prefix)
                else:
                    self.groups.append([prefix])
            self.merged = {}
            for i,group in enumerate(self.groups):
                if len(group)>1:
                    self.merged[i] = sorted({p+n for p in group for n in self.nouns})
                length = len(self.merged.get(i,self.nouns))
                self.ends.append((self.ends[-1] if i else 0)+length)

        def __len__(self):
            return self.ends[-1]

        def __getitem__(self, index):
            i = bisect.bisect_right(self.ends,index)
            offset = index-(self.ends[i-1] if i else 0)
            if i in self.merged:
                return self.merged[i][offset]
            return self.groups[i][0]+self.nouns[offset]

    source = script.read_text(encoding='utf8')
    start = source.index('words = [f"{adj}-{noun}"')
    stop = source.index('# Positions',start)
    source = source[:start]+'words = LazyWords(adjs,nouns)\n'+source[stop:]
    exec(compile(source,str(script),'exec'),dict(__name__='__main__',__file__=str(script),LazyWords=LazyWords))
else:
    runpy.run_path(str(script), run_name='__main__')
if args.transfer_seed is not None:
    raise SystemExit(0)
known = {r['index']:r for r in rows() if r['task']==args.task and r['length']==args.length}
with open(f'runs/{args.length}/{args.task}/validation.jsonl', encoding='utf8') as f:
    for line in f:
        sample = json.loads(line)
        r = known[sample['index']]
        print(args.length, args.task, sample['index'], hashlib.sha256(sample['input'].encode()).hexdigest()
              == r['input_sha256'], sample['outputs']==r['reference'])
