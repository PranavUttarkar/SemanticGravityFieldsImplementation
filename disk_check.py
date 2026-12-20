"""Compare disk and memory retrieval before model inference. Measure Python allocations only."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import tracemalloc

from tokenizers import Tokenizer
from million import select
from stream_select import stream_select


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file('.models/gemma/tokenizer.json')
    def ids(s):
        return tokenizer.encode(s,add_special_tokens=False).ids
    for n in (1048576,2097152,4194304):
        for path in sorted(Path(f'runs/{n}').glob('*/validation.jsonl')):
            with path.open(encoding='utf8') as f:
                for line in f:
                    sample = json.loads(line)
                    sha = hashlib.sha256(sample['input'].encode()).hexdigest()
                    body,_,query = sample['input'].rpartition('\n')
                    expected = select(body,query,ids,'focus')
                    with tempfile.TemporaryFile(mode='w+',encoding='utf8',newline='\n') as src:
                        src.write(body)
                        src.flush()
                        del body,line
                        if not args.all:
                            tracemalloc.start()
                        start = time.perf_counter()
                        actual = stream_select(src,query,ids)
                        elapsed = time.perf_counter()-start
                        peak = None
                        if not args.all:
                            peak = tracemalloc.get_traced_memory()[1]
                            tracemalloc.stop()
                    print(json.dumps(dict(length=n,task=path.parent.name,index=sample['index'],
                                          input_sha256=sha,seconds=elapsed,python_peak_bytes=peak,
                                          same=expected==actual)),flush=True)
                    if not args.all:
                        break


if __name__=='__main__':
    main()
