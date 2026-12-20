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
        subprocess.run(['curl', '-fL', '--retry', '3', '-o', part, url], check=True)
        Path(part).replace(path)


def essays():
    import nltk
    if not Path('.models/essays').exists():
        subprocess.run(['git','clone','https://github.com/gkamradt/LLMTest_NeedleInAHaystack.git',
                        '.models/essays'], check=True)
        subprocess.run(['git','-C','.models/essays','checkout','021385d68d3202e37893e9d3cd29011c569abe30'], check=True)
    if not Path('.models/nltk/tokenizers/punkt_tab').exists():
        nltk.download('punkt_tab', download_dir='.models/nltk', raise_on_error=True)
    dest = Path('.models/RULER/scripts/data/synthetic/json')
    urls = (dest/'PaulGrahamEssays_URLs.txt').read_text().splitlines()
    names = sorted(u.split('/')[-1] for u in urls if 'github.com' in u)
    folder = Path('.models/essays/needlehaystack/PaulGrahamEssays')
    text = ''.join((folder/name).read_text(encoding='utf8') for name in names)
    pinned = '.models/PaulGrahamEssays.full.json'
    download('https://github.com/Prefrontal-AI/latent-sparse-attention/releases/download/'
             'ruler-sources-v1/PaulGrahamEssays.json', pinned)
    raw = Path(pinned).read_bytes()
    if hashlib.sha256(raw).hexdigest()!='58e352531a80cef2d22c205dbebfbfd64a8afe55a32434de845f200718756c65':
        raise ValueError('Unexpected essay archive')
    full = json.loads(raw)['text']
    if not full.startswith(text):
        raise ValueError('Unexpected repository essay prefix')
    # SemGrav hashes match the web portion of RULER's composite corpus.
    (dest/'PaulGrahamEssays.json').write_text(json.dumps({'text':full[len(text):]}), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--qa', action='store_true')
    parser.add_argument('--essays', action='store_true')
    args = parser.parse_args()
    download('https://www.semgrav.ai/research/SGF_Fixed_Memory_Long_Context.zip', '.models/ref.zip')
    archive().close()
    if not Path('.models/RULER').exists():
        subprocess.run(['git','clone','https://github.com/NVIDIA/RULER.git','.models/RULER'], check=True)
        subprocess.run(['git','-C','.models/RULER','checkout',RULER], check=True)
    for f in ['tokenizer.json','model.safetensors','config.json']:
        download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/{f}', '.models/gemma/'+f)
    if args.essays:
        essays()
    if args.qa:
        dest = '.models/RULER/scripts/data/synthetic/json/'
        download('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json', dest+'squad.json')
        download('https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',
                 dest+'hotpotqa.json')
