"""Recalculate archived comparisons using only the reference download and NumPy."""
import json
from pathlib import Path
from statistics import mean

from analysis_report import compare as analyze
from compare import compare, read
from reference import rows

folder=Path('results')


def check(name,result):
    stored=json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
    if stored!=json.loads(json.dumps(result)):
        raise ValueError('Different analysis for '+name)


def verify():
    references=list(rows())
    refs={(r['task'],r['index']):r for r in references if r['length']==4096}
    base=None
    for filename,arm,report in [('kaggle-4k','sgf','analysis-4k'),('aligned','sgf','analysis-aligned'),
                                ('linked','linked','analysis-linked'),('hybrid','hybrid','analysis-hybrid')]:
        path=folder/(filename+'.jsonl')
        result=analyze(path,4096,arm)
        check(report,result)
        data=read(path,arm,4096,refs)
        if base is None:
            base=data
        if arm in ('linked','hybrid'):
            check('change' if arm=='linked' else 'change-hybrid',compare(base,data,refs))
        print(filename,len(data),result['means'])
    for name,arm,length,tasks in [
        ('titles','titles',4096,['qa_1','qa_2']),
        ('transfer','linked',8192,['niah_multivalue','niah_multiquery']),
        ('probe','hybrid',8192,['vt','qa_1','qa_2']),
        *[('paired-gpu' if a!='shared' else a,a,4096,['niah_multivalue','niah_multiquery'])
          for a in ('rank','order','boost','joint','shared')]]:
        subset={(r['task'],r['index']):r for r in references if r['length']==length and r['task'] in tasks}
        group=read(folder/(name+'.jsonl'),arm,length,subset)
        if group.keys()!=subset.keys() or any(x['recall_tokens']>128 for x in group.values()):
            raise ValueError('Unexpected cases or budget for '+name)
        print(name,arm,length,len(group),{t:round(100*mean(group[t,i]['score'] for i in range(5)),2) for t in tasks})


if __name__=='__main__':
    verify()
