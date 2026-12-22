"""Fetch public artifacts to an ignored directory. No HF remote code."""
import subprocess
import argparse
import json
import hashlib
from pathlib import Path
from reference import archive

REV = '4adf15748de9e1a0097b6274cee9c15836c41c37'
RULER = 'db43f92ff634bbce1c33d1fb15858aec4bba509a'


def download(url, dest):
    path = Path(dest)
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        part = str(path) + '.part'
        subprocess.run(['curl', '--http1.1', '-fL', '--retry', '3', '--retry-all-errors',
                        '-o', part, url], check=True)
        Path(part).replace(path)


def essays():
    import nltk
    if not Path('.models/nltk/tokenizers/punkt_tab').exists():
        nltk.download('punkt_tab', download_dir='.models/nltk', raise_on_error=True)
    dest = Path('.models/RULER/scripts/data/synthetic/json')
    pinned = '.models/PaulGrahamEssays.full.json'
    download('https://github.com/Prefrontal-AI/latent-sparse-attention/releases/download/'
             'ruler-sources-v1/PaulGrahamEssays.json', pinned)
    raw = Path(pinned).read_bytes()
    if hashlib.sha256(raw).hexdigest()!='58e352531a80cef2d22c205dbebfbfd64a8afe55a32434de845f200718756c65':
        raise ValueError('Unexpected essay archive')
    full = json.loads(raw)['text']
    # First 643830 characters are the 49 sorted *.txt essays concatenated
    # from gkamradt/LLMTest_NeedleInAHaystack @ 021385d. Keep the HTML set.
    target = dest/'PaulGrahamEssays.json'
    content = json.dumps({'text':full[643830:]})
    if target.exists() and target.read_text(encoding='utf8')!=content:
        raise ValueError('Existing essay data differs. Use a fresh checkout.')
    target.write_text(content, encoding='utf8')


def ensure_words():
    rel = 'scripts/data/synthetic/json/english_words.json'
    dest = Path('.models/RULER')/rel
    sha = 'affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca'
    if dest.read_bytes().startswith(b'version https://git-lfs.github.com/'):
        source = Path('.models/words.json')
        download(f'https://media.githubusercontent.com/media/NVIDIA/RULER/{RULER}/{rel}', source)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=sha:
            raise ValueError('Unexpected Git LFS payload')
        dest.write_bytes(source.read_bytes())
    if hashlib.sha256(dest.read_bytes()).hexdigest()!=sha:
        raise ValueError('Unexpected word list')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--qa', action='store_true')
    parser.add_argument('--essays', action='store_true')
    parser.add_argument('--reference-only', action='store_true',help='Skip model, generator and data downloads')
    args = parser.parse_args()
    download('https://www.semgrav.ai/research/SGF_Fixed_Memory_Long_Context.zip', '.models/ref.zip')
    archive().close()
    if args.reference_only:
        raise SystemExit(0)
    if not Path('.models/RULER').exists():
        subprocess.run(['git','clone','https://github.com/NVIDIA/RULER.git','.models/RULER'], check=True)
        subprocess.run(['git','-C','.models/RULER','checkout',RULER], check=True)
    ensure_words()
    if args.essays:
        essays()
    if args.qa:
        dest = '.models/RULER/scripts/data/synthetic/json/'
        download('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json', dest+'squad.json')
        download('https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',
                 dest+'hotpotqa.json')
    for f in ['tokenizer.json','config.json','model.safetensors']:
        download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/{f}', '.models/gemma/'+f)
