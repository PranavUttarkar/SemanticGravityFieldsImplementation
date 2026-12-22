# Can synthetic practice teach a tiny model to find the second passage?

A 1,121-parameter scorer trained on 1,500 synthetic questions recovered every annotated support in the first three results on 97 of 131 additional HotpotQA questions. It lost on single-passage SQuAD. The practical gain demonstrated here is reduced need for human relevance labels on multi-hop retrieval. The shortcoming is specialization.

## Live run after export

The same 4,194,386-token collection was indexed before questions were revealed. We fixed the seed-zero synthetic model and compared live queries on CPU against SQLite FTS5 BM25 and the existing two-stage supervised trees. The metric is complete passage support at three, before reader truncation or generation. Many candidates are read internally. This is a local mixed collection, outside official full-Wikipedia evaluation.

| Method | HotpotQA | Median ms | SQuAD | Median ms |
|---|---:|---:|---:|---:|
| BM25 | 48/131 | 101.7 | 166/200 | 79.3 |
| Synthetic only | 97/131 | 39.9 | 160/200 | 31.4 |
| Supervised trees | 94/131 | 38.6 | 172/200 | 31.6 |

On HotpotQA the synthetic model gained 50 questions and lost one against BM25. Against the trees it gained seven and lost four. A paired question bootstrap gives a 95% interval of −2.29 to +6.87 percentage points versus the trees. On SQuAD the interval is −9.51 to −2.50 points. Fixed execution order, shared index, implementation differences and warm caches limit timing conclusions. The model file takes 5,474 bytes, excluding the full compressed index, postings, feature extraction and runtime. There is no sparse attention, KV efficiency or answer accuracy claim here.

We excluded question hashes recorded in prior results and the exclusion list, checked training question hashes, and rejected any exact case-folded training title or body match to a support. This left 131 eligible multi-hop questions and 4,231 single-hop questions. We used all 131 and the first 200 single-hop questions ordered by a salted hash. These additional questions share a corpus with earlier runs. This filter cannot exclude paraphrases, unlogged questions or possible exposure during benchmark design. See [rows](results/binding_fresh.jsonl).

## Controlled transfer study

Earlier mixed-corpus evaluation questions, 1,000 per task. This set has been used for prior development. Numbers are percentages averaged over five seeds for neural models. The ranker receives 68 engineered numerical features, including lexical overlap, relative scores, title matches, uncovered query terms and links to three anchors. The index uses word identities. The ranker has no token IDs, answer rules, task tags or question text. It evaluates a maximum of 80 candidates. The first pass is a fixed lexical score. All neural arms share the same candidate pool.

| Training or control | HotpotQA | SQuAD |
|---|---:|---:|
| BM25 | 44.50 | 84.10 |
| Previous edge heuristic | 58.80 | 81.30 |
| Fixed anchor score | 51.60 | 85.30 |
| Anchor plus development-tuned link bonus | 53.60 | 84.40 |
| Synthetic single-passage | 51.88 | 84.10 |
| Synthetic linked, neighborhood features shuffled | 47.00 | 80.42 |
| Synthetic linked | 74.60 | 84.30 |
| 64 human examples only | 72.34 | 85.66 |
| 64 repeated for equal steps | 72.32 | 85.02 |
| Synthetic single-passage then 64 | 71.52 | 85.56 |
| Shuffled then 64 | 70.48 | 85.50 |
| Synthetic linked then 64 | 75.62 | 84.46 |
| 1,024 human examples | 77.06 | 86.02 |
| Existing supervised trees with their own first pass | 79.00 | 85.40 |
| Neural candidate pool ceiling | 90.80 | 93.30 |

The synthetic generator samples two passages from the training collection when the first body mentions the second title. It combines the first title and two body words with two to five words from the second body. The local control draws those final words from the first body and targets only that passage. The shuffled control keeps the linked questions and targets identical but independently permutes neighborhood feature rows within each question during practice. It disrupts feature consistency as well as links. Neither control isolates a universal reasoning mechanism. The collection itself comes from curated QA contexts. Synthetic-only training bypasses human question and support targets but benefits from that curation.

Each seed uses a separate block of 64 training questions. AdamW takes 300 warm-up steps followed by 150 steps on human examples with a fresh optimizer, 16 queries per step. Direct training uses only the last 150 steps. The repeated control matches steps and optimizer reset. Candidate counts, preprocessing and training time can differ. Models use a signed log transform and one 16-unit SiLU layer. Synthetic-only scores are taken before human training.

Linked practice versus repeating 64 improved HotpotQA by 3.30 points (95% paired bootstrap 2.38 to 4.26) and reduced SQuAD by 0.56 points (−1.12 to −0.04). The intervals resample questions after averaging seeds, conditional on the five fits. They omit corpus, document clustering and training uncertainty. Comparisons are exploratory. Among HotpotQA questions, 111 had a matching training support body. After removing any title, body or question overlap, synthetic-only scored 75.07% on 885 questions, 22.85 points over local practice and 4.81 below supervised trees. See [overlap flags](results/binding_overlap.jsonl) and [per-seed outcomes](results/binding_test.jsonl).

## Prior work and a decisive next test

[The synthetic warm-up study](https://arxiv.org/abs/2609.39827) motivates retrieval practice. [Hyperlink pretraining](https://arxiv.org/abs/2203.06942), [unsupervised multi-hop question generation](https://aclanthology.org/2021.naacl-main.469/) and [multi-hop dense retrieval](https://arxiv.org/abs/2009.12756) precede this experiment. The [Cale benchmark](https://github.com/ParkingSoman/Cale_Experimentation/blob/fd44f82b5cf8084b1e4cbd96897ac1409537b1ec/research/qwen4_35b_lab/friday_core/BENCHMARK.md) records substantial deficits in the small candidates tested there. This experiment neither prunes an LLM nor establishes a general reasoning core.

The stronger hypothesis is that a transferable retrieval policy can learn when to spend another read. Freeze a controller on training data, compare local and linked retrieval at matched bytes read, and include wrong links, missing titles and unseen domains. Use an independently collected corpus with intervention pairs where only one bridge changes. Require evidence to switch with the edit, preserve unaffected answers, and beat a tuned sparse or dense retriever with the same reader. Report answer EM, storage, peak RAM and GPU memory, ingestion, time per query and amortization. The current SQuAD regression and lack of independent cross-domain evaluation preclude a frontier claim.

## Reproduce

Use the [existing data setup](CASCADE.md), PyTorch CPU and NumPy. Training verifies the downloads in fit_pages.py. The full run also needs the Gemma tokenizer and RULER QA source files. Run at this revision because future result files change the fresh-question exclusions.

```sh
python binding_data.py train
python binding_data.py test
python binding.py dev
python binding.py test
python binding_audit.py --build
python binding_export.py
python binding_fresh.py
python binding_summary.py
python -m unittest discover
```

For a quick audit of the committed results run `python binding_audit.py` and `python binding_summary.py`. Load the exported scorer with `from binding_export import memory`, call `store = memory(body)` on blank-line-separated title and body records, use `store.select(question)[:3]`, then call `store.close()`.
