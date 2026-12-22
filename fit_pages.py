"""Train relevance only from supporting paragraphs. No answer tokens are targets."""
import json
import hashlib
from pathlib import Path
import random
import subprocess
import numpy as np
from learned_pages import ROOT,Evidence,Trees
from doc_memory import ParagraphMemory

FILES = [
    ('.models/hot-train.part','https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_train_v1.json','13fb1ae3c3e4efa520b7c249d19e114118357533c8f128018dc7b320333dd6d0'),
    ('.models/squad-train.json','https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json','3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955')]


def corpus():
    for name,url,sha in FILES:
        path = Path(name)
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            args = ['--range','0-33554431','--max-filesize','33554432'] if name.endswith('.part') else []
            subprocess.run(['curl','-fsSL','--retry','2',*args,url,'-o',name],check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError(name)
    raw = Path(FILES[0][0]).read_text(encoding='utf8',errors='ignore')
    hot = json.loads(raw.rsplit(', {"supporting_facts":',1)[0]+']')
    squad = json.loads(Path(FILES[1][0]).read_text(encoding='utf8'))['data']
    rng = random.Random(13915)
    docs = set()
    pairs = []
    def clean(s):
        return ' '.join(s.split())
    for d in rng.sample(hot,2300):
        passages = {t:clean(t)+'\n'+clean(''.join(p)) for t,p in d['context']}
        docs.update(passages.values())
        gold = {passages[t] for t,_ in d['supporting_facts'] if t in passages}
        if gold:
            pairs.append((d['question'],gold))
    paragraphs = [(d['title'].replace('_',' '),p) for d in squad for p in d['paragraphs'] if p['qas']]
    for j,(title,p) in enumerate(rng.sample(paragraphs,9000)):
        s = (clean(title)+'\n' if rng.random()<.5 else '')+clean(p['context'])
        docs.add(s)
        if j<1800:
            pairs.append((rng.choice(p['qas'])['question'],{s}))
    docs = sorted(docs)
    rng.shuffle(docs)
    rng.shuffle(pairs)
    return docs,pairs


def fit(name,X,y):
    import xgboost as xgb
    X = np.asarray(X,dtype='f')
    model = xgb.XGBClassifier(n_estimators=80,max_depth=4,learning_rate=.12,
        n_jobs=3,subsample=.90,colsample_bytree=.85,reg_lambda=3.,base_score=.04,random_state=80)
    model.fit(X,y)
    trees = [json.loads(t) for t in model.get_booster().get_dump(dump_format='json')]
    size = 31
    feature = np.zeros((len(trees),size),np.int16)
    cut = np.zeros_like(feature,dtype='f')
    leaf = np.zeros_like(cut)
    left = np.zeros_like(feature)
    right = np.zeros_like(feature)
    def export(t,node):
        j = node['nodeid']
        if 'leaf' in node:
            leaf[t,j] = node['leaf']
            left[t,j] = right[t,j] = j
        else:
            feature[t,j] = int(node['split'][1:])
            cut[t,j] = node['split_condition']
            left[t,j],right[t,j] = node['yes'],node['no']
            for child in node['children']:
                export(t,child)
    for t,tree in enumerate(trees):
        export(t,tree)
    ROOT.mkdir(exist_ok=True)
    np.savez_compressed(ROOT/(name+'.npz'),feature=feature,cut=cut,leaf=leaf,
                        left=left,right=right,depth=4,offset=np.log(.04/.96))
    predictor = Trees(name)
    np.testing.assert_allclose(predictor(X[:2048]),model.predict(X[:2048],output_margin=True),atol=1e-5)
    print(name,len(y),sum(y),flush=True)
    return predictor


def main():
    docs,pairs = corpus()
    print(len(docs),len(pairs),flush=True)
    index = ParagraphMemory('\n\n'.join(docs))
    seed = None
    # The link scorer sees only questions held back from fitting the seed scorer.
    for name,items in [('seed',pairs[:2200]),('linked',pairs[2200:])]:
        X,y = [],[]
        for j,(q,gold) in enumerate(items):
            e = Evidence(index,q)
            ids,features = (e.ids,e.initial()) if seed is None else e.expand(seed)
            for i,row in zip(ids,features):
                assert e.doc(i)==docs[i]
                X.append(row)
                y.append(int(docs[i] in gold))
            if j%500==0:
                print(name,j,flush=True)
        seed = fit(name,X,y)
    index.close()


if __name__=='__main__':
    main()
