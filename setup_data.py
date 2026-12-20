"""Fetch public artifacts to an ignored directory. No HF remote code."""
import subprocess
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


if __name__ == '__main__':
    download('https://www.semgrav.ai/research/SGF_Fixed_Memory_Long_Context.zip', '.models/ref.zip')
    archive().close()
    if not Path('.models/RULER').exists():
        subprocess.run(['git','clone','https://github.com/NVIDIA/RULER.git','.models/RULER'], check=True)
        subprocess.run(['git','-C','.models/RULER','checkout',RULER], check=True)
    for f in ['tokenizer.json','model.safetensors','config.json']:
        download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/{f}', '.models/gemma/'+f)
