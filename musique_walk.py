"""Compare two graph walks as bounded candidate generators at 4M tokens."""

import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from learned_pages import LearnedPages
from musique_propagate import graph
from musique_trial import prepare
from page_trial import digest


def walk(seed, transition, source, target, weight, *, strongest):
    """Propagate lexical seed mass along paths up to four edges long."""
    frontier = seed.copy()
    scores = seed.copy()
    moved = np.zeros_like(seed)
    for _ in range(4):
        if strongest:
            moved.fill(0)
            np.maximum.at(moved, target, frontier[source] * weight)
            frontier = moved * 0.8
            np.maximum(scores, frontier, out=scores)
        else:
            frontier = 0.8 * (transition @ frontier)
            scores += frontier
    return scores


def shortlist(scores, seed_ids, limit):
    """Retain lexical seeds and use remaining slots for graph discoveries."""
    order = np.argsort(-scores, kind="stable")
    extra = order[(scores[order] > 0) & ~np.isin(order, seed_ids)]
    return np.concatenate((seed_ids, extra[:limit - len(seed_ids)]))


def run():
    body, tokens, cases = prepare()
    assert digest(body) == "a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd"
    texts = body.strip().split("\n\n")
    position = {text: i for i, text in enumerate(texts)}
    begin = time.perf_counter()
    adjacency = graph(texts)
    transition = adjacency.T.tocsr()
    edges = adjacency.tocoo()
    graph_seconds = time.perf_counter() - begin
    graph_bytes = adjacency.data.nbytes + adjacency.indices.nbytes + adjacency.indptr.nbytes
    print(f"{tokens:,} tokens, {graph_bytes:,} CSR bytes, {graph_seconds:.2f}s graph build", flush=True)
    output = Path("results/musique_walk.jsonl")
    with closing(LearnedPages(body)) as store, output.open("w", encoding="utf-8") as stream:
        for j, case in enumerate(cases[400:800]):
            begin = time.perf_counter()
            ids = [position[text] for text, _ in store.select(case["q"]) if text in position]
            ids = np.asarray(list(dict.fromkeys(ids)), dtype=np.intp)
            lexical_ms = 1000 * (time.perf_counter() - begin)
            seed = np.zeros(len(texts), dtype=np.float32)
            seed[ids] = 1 / (10 + np.arange(len(ids)))
            gold = {position[text] for text in case["gold"]}
            row = {
                "id": case["id"],
                "required": len(gold),
                "lexical": len(gold.intersection(ids)),
                "lexical_candidates": len(ids),
                "lexical_ms": lexical_ms,
            }
            for name in ("diffusion", "strongest"):
                start = time.perf_counter()
                scores = walk(
                    seed, transition, edges.row, edges.col, edges.data,
                    strongest=name == "strongest",
                )
                pools = [shortlist(scores, ids, n) for n in (128, 200)]
                row[name + "_ms"] = 1000 * (time.perf_counter() - start)
                row[name] = [len(gold.intersection(pool)) for pool in pools]
                row[name + "_candidates"] = [len(pool) for pool in pools]
            print(json.dumps(row), file=stream)
            if (j + 1) % 100 == 0:
                print(f"Evaluated {j + 1} questions", flush=True)


if __name__ == "__main__":
    run()
