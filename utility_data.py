"""Pin all public model and corpus revisions. No remote Python code."""
import subprocess,sys
from pathlib import Path

ROOT = Path('.models/utility')
SOURCES = dict(
    science='allenai/sciq/resolve/2c94ad3e1aafab77146f384e23536f97a4849815/data/train',
    reading='ehovy/race/resolve/2fec9fd81f1dc971569a9b729c43f2f0e6436637/all/test',
    biomedical='qiaojin/PubMedQA/resolve/9001f2853fb87cab8d220904e0de81ac6973b318/pqa_labeled/train',
    book='allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/additional/test')
MODELS = dict(small='311454e83bc784267fd7eef5940ee854144abbec',base='c6a1b98a4a35e1063d88edaceef4dc52cf3b2784')


def fetch(source,path):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix('.part')
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','300',
                        'https://huggingface.co/'+source,'-o',str(tmp)],check=True)
        tmp.replace(path)
    print(path,path.stat().st_size,flush=True)


if __name__=='__main__':
    for name in sys.argv[1:] or [*SOURCES,*MODELS]:
        if name in SOURCES:
            fetch('datasets/'+SOURCES[name]+'-00000-of-00001.parquet',ROOT/(name+'.parquet'))
        else:
            for f in ['tokenizer.json','onnx/encoder_model_quantized.onnx','onnx/decoder_model_quantized.onnx']:
                fetch('Xenova/flan-t5-'+name+'/resolve/'+MODELS[name]+'/'+f,ROOT/name/f)


def dialogue():
    import json
    path = ROOT/'dream.json'
    if not path.exists():
        ROOT.mkdir(exist_ok=True,parents=True)
        subprocess.run(['curl','-fsSL','--retry','2',
            'https://raw.githubusercontent.com/nlpdata/dream/bb64644c209cb6497bb9e13244fbf220c900a740/data/test.json',
            '-o',str(path)],check=True)
    return json.loads(path.read_text(encoding='utf8'))
