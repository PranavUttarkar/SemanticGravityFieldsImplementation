"""Budgeted document store. FTS5's BM25 uses corpus-wide document frequency."""
import sqlite3
import re


class Orbit:
    def __init__(self, path, budget=128*1024*1024):
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA cache_size=-1024')
        self.db.execute('PRAGMA temp_store=FILE')
        self.db.execute('PRAGMA max_page_count=%d' % (budget // self.db.execute(
            'PRAGMA page_size').fetchone()[0]))
        self.db.execute('CREATE VIRTUAL TABLE facts USING fts5(body, prefix UNINDEXED, pos UNINDEXED)')
        self.db.execute('CREATE TABLE seen(body TEXT PRIMARY KEY)')
        self.prefix = ''

    def write(self, text, pos):
        # A novelty gate, keeping the earliest occurrence and its preceding span.
        if self.db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (text,)).rowcount:
            self.db.execute('INSERT INTO facts VALUES (?,?,?)', (text, self.prefix, pos))
        self.prefix = (self.prefix + text)[-160:]

    def pick(self, query, before, count=4):
        terms = list(dict.fromkeys(re.findall(r'\w{2,}', query.lower())))[:64]
        if not terms:
            return []
        match = ' OR '.join(f'"{t}"' for t in terms)
        return self.db.execute('SELECT body,prefix FROM facts WHERE facts MATCH ? AND pos <= ? '
                               'ORDER BY rank, pos DESC LIMIT ?', (match, before, count)).fetchall()

    def close(self):
        self.db.commit()
        self.db.close()


def rehydrate(model, cache, system, records):
    remaining = cache[4].cfg.recall
    for i in (4, 9, 14):
        cache[i].pool = cache[i].pool[:0].clone()
    for body, prefix in records:
        record = model.ids(body)
        if not record or len(record) > remaining:
            continue
        scratch = model.cache(full=True)
        ids = system + model.ids('<|turn>user\n' + prefix) + record
        model.feed(scratch, ids, False)
        for i in (4, 9, 14):
            import torch
            cache[i].pool = torch.cat((cache[i].pool, scratch[i].exact[-len(record):]))
        remaining -= len(record)
