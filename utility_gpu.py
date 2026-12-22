"""Paired Gemma decisions. Use from the repository root on a Kaggle GPU."""
import subprocess,sys
from pathlib import Path
from setup_data import download,REV
from utility import LETTERS,run
from gemma import Gemma
import torch


class GemmaChoice:
    def __init__(self):
        self.m = Gemma(device='cuda')
        labels = [self.m.ids(s) for s in LETTERS]
        assert all(len(a)==1 for a in labels)
        self.labels = [a[0] for a in labels]

    @torch.inference_mode()
    def __call__(self,text,k):
        ids = self.m.ids('<bos><|turn>user\n'+text+'<turn|>\n<|turn>model\n')
        z = self.m.feed(self.m.cache(full=True),ids)
        return z[self.labels[:k]].float().cpu().numpy(),len(ids)


if __name__=='__main__':
    names = ['book','reading','biomedical']
    subprocess.run([sys.executable,'utility_data.py',*names],check=True)
    for f in ['tokenizer.json','config.json','model.safetensors']:
        download(f'https://huggingface.co/google/gemma-4-E2B-it/resolve/{REV}/{f}', '.models/gemma/'+f)
    m = GemmaChoice()
    m('warm up',4)
    run('gemma',m,names,Path('/kaggle/working'))
