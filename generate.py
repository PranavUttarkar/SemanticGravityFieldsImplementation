"""Run the upstream noise generator with a fast tokenizer adapter on Windows."""
import argparse
import runpy
import sys
from pathlib import Path
from tokenizers import Tokenizer

parser = argparse.ArgumentParser()
parser.add_argument('--length', type=int, default=4096)
parser.add_argument('--samples', type=int, default=5)
args = parser.parse_args()
base = Path('.models/RULER/scripts/data').resolve()
sys.path[:0] = [str(base / 'synthetic'), str(base)]
import tokenizer
from constants import TASKS

class Fast:
    backend = Tokenizer.from_file('.models/gemma/tokenizer.json')

    def text_to_tokens(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

tokenizer.select_tokenizer = lambda *args: Fast()
task = TASKS['niah']
sys.argv = ['niah.py', '--save_dir', 'runs/' + str(args.length),
            '--save_name', 'niah_single_1', '--tokenizer_path', 'gemma',
            '--tokenizer_type', 'hf', '--type_haystack', 'noise',
            '--max_seq_length', str(args.length), '--tokens_to_generate', '128',
            '--num_samples', str(args.samples), '--template', task['template'] + task['answer_prefix']]
runpy.run_path(str(base / 'synthetic/niah.py'), run_name='__main__')
