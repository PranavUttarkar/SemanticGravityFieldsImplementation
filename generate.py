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
parser.add_argument('--native-words', action='store_true', help='Disable archive-compatible word encoding')
args = parser.parse_args()
base = Path('.models/RULER/scripts/data').resolve()
sys.path[:0] = [str(base / 'synthetic'), str(base)]
import tokenizer
from constants import TASKS

class Fast:
    backend = Tokenizer.from_file('.models/gemma/tokenizer.json')

    def text_to_tokens(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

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
for key, value in spec['args'].items():
    sys.argv.extend(['--'+key, str(value)])
runpy.run_path(str(script), run_name='__main__')
known = {r['index']:r for r in rows() if r['task']==args.task and r['length']==args.length}
with open(f'runs/{args.length}/{args.task}/validation.jsonl', encoding='utf8') as f:
    for line in f:
        sample = json.loads(line)
        r = known[sample['index']]
        print(args.task, sample['index'], hashlib.sha256(sample['input'].encode()).hexdigest()
              == r['input_sha256'], sample['outputs']==r['reference'])
