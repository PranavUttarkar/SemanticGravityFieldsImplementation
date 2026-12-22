"""Post-hoc support diagnostic. References never enter retrieval."""
from unified import Unified,Ranker
from tokenizers import Tokenizer
import json,time,argparse
from reference import score


class Tokens:
    tok = Tokenizer.from_file('.models/gemma/tokenizer.json')
    def ids(self,x):
        return self.tok.encode(x,add_special_tokens=False).ids


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+')
    args = parser.parse_args()
    model = Tokens()
    rank = Ranker()
    for task in args.tasks:
        with open(f'runs/4194304/{task}/validation.jsonl',encoding='utf8') as f:
            for item in map(json.loads,f):
                body,_,q = item['input'].rpartition('\n')
                start = time.monotonic()
                doc = Unified(body)
                build = time.monotonic()-start
                for neural in (False,True):
                    start = time.monotonic()
                    ids = doc.retrieve(model,q,rank if neural else None)
                    text = model.tok.decode(ids)
                    print(task,item['index'],neural,round(build,2),round(time.monotonic()-start,3),
                          doc.disk,len(ids),doc.reranked,score(task,text,item['outputs']),repr(text[:74]),flush=True)
                doc.close()
