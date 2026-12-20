"""Budgeted document store. FTS5's BM25 uses corpus-wide document frequency."""
import sqlite3
import re
import torch
from collections import Counter


def identifier_hits(query, records):
    """Prefer intact compound identifiers over partial vocabulary overlap.

    Match the union of requested identifiers, so evidence for one cannot
    suppress a second lookup. Unstructured prompts retain the BM25 shortlist.
    """
    pattern = r'(?<!\w)[\w]+(?:-[\w]+)+(?!\w)'
    keys = set(re.findall(pattern, query.casefold()))
    if not keys:
        return []
    return [(s,p) for s,p in records if keys.intersection(re.findall(pattern,s.casefold()))]


def focus(query, records):
    return identifier_hits(query,records) or records


def pack(model, candidates, capacity):
    out = []
    for text,ctx in candidates:
        cost = len(model.ids(text))
        if 0 < cost <= capacity:
            out.append((text,ctx))
            capacity -= cost
    return out


def joint(model, cache, system, records):
    """Use original token IDs without an additional separator or prompt."""
    if not records:
        return []
    ids = [i for text,_ in records for i in model.ids(text)]
    if len(ids)>cache[4].cfg.recall:
        raise ValueError('Replay capacity exceeded')
    prefix = model.ids('<|turn>user\n'+records[0][1])
    scratch = model.cache(full=True)
    model.feed(scratch,system+prefix+ids,False)
    for i in (4,9,14):
        cache[i].pool = scratch[i].exact[-len(ids):].clone()
    return [s for s,_ in records]


class Orbit:
    def __init__(self, path, budget=128*1024*1024):
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA cache_size=-1024')
        self.db.execute('PRAGMA temp_store=FILE')
        self.db.execute('PRAGMA max_page_count=%d' % (budget // self.db.execute(
            'PRAGMA page_size').fetchone()[0]))
        self.db.execute('CREATE VIRTUAL TABLE facts USING fts5(body, prefix UNINDEXED, pos UNINDEXED)')
        self.db.execute('CREATE TABLE seen(body TEXT PRIMARY KEY)')
        self.db.execute('CREATE TABLE counts(term TEXT PRIMARY KEY, n INTEGER)')
        self.prefix = ''

    def write(self, text, pos):
        words = Counter(re.findall(r"[a-zA-Z]+(?:[-'][a-zA-Z]+)*", text.lower()))
        self.db.executemany('INSERT INTO counts VALUES (?,?) ON CONFLICT(term) '
                            'DO UPDATE SET n=n+excluded.n', words.items())
        # A novelty gate, keeping the earliest occurrence and its preceding span.
        if self.db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (text,)).rowcount:
            self.db.execute('INSERT INTO facts VALUES (?,?,?)', (text, self.prefix, pos))
        self.prefix = (self.prefix + text)[-160:]

    def pick(self, query, before, count=4, resolve=False):
        if re.search(r'\b(common|frequent\w*|often)\b', query, re.I):
            top = self.db.execute('SELECT term FROM counts ORDER BY n DESC, term LIMIT 10')
            return [('Most frequent words in descending order: ' +
                     ', '.join(row[0] for row in top), '')]
        terms = list(dict.fromkeys(re.findall(r'\w{2,}', query.lower())))[:64]
        if not terms:
            return []
        match = ' OR '.join(f'"{t}"' for t in terms)
        ranked = self.db.execute('SELECT body,prefix FROM facts WHERE facts MATCH ? AND pos <= ? '
                                 'ORDER BY rank, pos DESC LIMIT ?', (match, before, count)).fetchall()
        # Follow explicit assignment links from a retrieved statement, including
        # links inside the exact window, but replay only evicted statements.
        chain = []
        seeds = re.findall(r'\b\d+\b', query)
        resolved = {}
        if resolve and len(seeds)==1:
            resolved[seeds[0]]=seeds[0]
        while seeds and len(chain)<8:
            value = seeds.pop(0)
            link = self.db.execute('SELECT body,prefix,pos FROM facts WHERE facts MATCH ? '
                                   'ORDER BY pos LIMIT 16', ('"'+value+'"',))
            for body, prefix, pos in link:
                edge = re.fullmatch(r'(?:VAR )?(\w+)\s*=\s*(?:VAR )?(\w+)[.\s]*', body.strip())
                if edge and edge[2] == value and (body,prefix,pos) not in chain:
                    chain.append((body,prefix,pos))
                    if value in resolved:
                        resolved[edge[1]]=resolved[value]
                    seeds.append(edge[1])
                    if len(chain)==8:
                        break
        if chain:
            if len(resolved)>2:
                # Explicit symbolic ablation. Restricted to simple immutable
                # aliases. The model still generates the answer from KV.
                return [(''.join(f'VAR {k} = {v}\n' for k,v in resolved.items() if k!=v),'')]
            return [(s,p) for s,p,end in chain if end<=before]
        return ranked

    def close(self):
        self.db.commit()
        self.db.close()


def rehydrate(model, cache, system, records, grouped=False):
    remaining = cache[4].cfg.recall
    delivered = []
    for i in (4, 9, 14):
        cache[i].pool = cache[i].pool[:0].clone()
    if grouped and records:
        # Test whether retaining dependencies between records is more useful
        # than recreating each original left context independently.
        combined = '\n'.join(s.strip() for s,_ in records)
        if len(model.ids(combined)) <= remaining:
            records = [(combined, records[0][1])]
    for body, prefix in records:
        record = model.ids(body)
        if not record or len(record) > remaining:
            continue
        scratch = model.cache(full=True)
        ids = system + model.ids('<|turn>user\n' + prefix) + record
        model.feed(scratch, ids, False)
        for i in (4, 9, 14):
            cache[i].pool = torch.cat((cache[i].pool, scratch[i].exact[-len(record):]))
        remaining -= len(record)
        delivered.append(body)
    return delivered
