# 4M memory experiments on Kaggle T4

**Best supported finding.** On 40 inputs whose hashes match the [SGF reference archive](https://www.semgrav.ai/research/fixed-memory-long-context), our revised retrieval system scored 80.50% and the published SGF answers scored 72.08%. Attaching distilled KV changed the score on zero of those 40 inputs. This is exploratory evidence from eight task families with five prompts each. We iterated using those cases. Resampling the eight task differences 20,000 times gives a wide central 95% range of −8.33 to +26.75 points. This sensitivity check does not correct for model selection.

## What the score covers

| 4M family | Adaptive index | With field | SGF archive | New inputs, index |
|---|---:|---:|---:|---:|
| Common words | 92 | 92 | 38 | 98 |
| Frequent words | 100 | 100 | 86.67 | 86.67 |
| QA 1 | 60 | 60 | 80 | 80 |
| QA 2 | 20 | 20 | 40 | — |
| Variable tracking | 72 | 72 | 32 | — |
| Single needle in noise | 100 | 100 | 100 | — |
| Multiple keys, number | 100 | 100 | 100 | — |
| Multiple keys, UUID | 100 | 100 | 100 | — |
| Mean of available families | 80.50 | 80.50 | 72.08 | 88.22 |

The [paper](https://arxiv.org/pdf/2612.17084) reports 82.44 across 65 inputs. Five essay families have incompatible hashes. We used the same local regenerated inputs as in [our previous experiment](MILLION.md) and got 25/25 in both arms. Including these yields **88.00% on a mixed local suite**. There is no full matched replication. Scores use RULER-style substring recall, with any acceptable answer sufficient for QA. The archived SGF common-word score has a [rescoring discrepancy](MILLION.md) of one item. Our scorer would give SGF 71.58 across the 40.

The new inputs have an independent generator seed and a SQuAD offset of 1300. They were excluded from initial architecture design, then reused after the routing failure. They test transfer across examples within familiar templates. They are no longer a pristine blind test. The five original QA 1 examples concern Normandy and overlap heavily. Each additional correct QA answer moves its score by 20 points.

## How it works

[The index](adaptive.py) is built from the body before query routing. It uses FTS5 for passages and deduplicates text for paragraph ranking. A [recurrence sketch](recurrence.py) marks approximate membership in six source regions using two 2 MiB byte tables. It samples raw neighborhoods surrounding words represented in every region. The model receives up to 1,320 tokens of that evidence. A selective phrase can instead trigger lexical retrieval. [The last correction](https://github.com/PranavUttarkar/SemanticGravityFieldsImplementation/commit/4aa7545) excludes pages containing an exact repeat of the query from this switch. A worked example previously hijacked the query.

The sketch has no gold labels, answer ranking or explicit top-frequency counter. It **does provide a strong lexical frequency prior**. The number of regions, long-line trigger and sampling strategy exploit regularities of these inputs. A word repeated only in one section could be missed. Treat this as task-informed retrieval. Gemma generates the answer. This experiment cannot show that neural attention learned to count over four million tokens.

[The hybrid](hybrid.py) samples eight pages with a diversity-weighted reservoir and feeds up to 1,024 sample tokens into the model. Each global KV owner compresses to at most 128 wells. The [reader](sparse.py) selects up to 32 per head using the first query vector in each block, with a mass bias and a fixed penalty. Evidence prefill precedes attachment. Compared to the index alone, this field increased mean setup from 1.72 to 2.28 s and mean question time from 1.38 to 1.41 s on the 40. Peak retained end-of-answer cache rose from 15.21 to 16.00 MB. All 65 local-suite scores and 15 transfer scores tied case by case. Keep the field experimental.

Kaggle supplied T4 ×2 sessions. The PyTorch Gemma 4 E2B IT FP16 runner uses one GPU per inference process. It scans the text on the host and skips transformer prefill for most of it. The published SGF method processes all tokens. Mean SQLite logical size on the matched subset was 11.41 MB, maximum 26.91 MB. Cache measurements exclude weights, workspaces, shared allocations outside the cache, SQLite host cache, Python objects and temporary ingestion buffers. The harness also keeps the input string. The four MiB sketch figure covers just the tables. Neither peak system RAM nor a constant total memory bound follows from these numbers.

## Questions revealed after ingestion

In [run 21](results/fanout21.jsonl) the benchmark generates the lookup questions only after the cache and index are built. Each question branches independently. Scores are fractional answer recall across eight prompts per document.

| Arm | 32,787 tokens | 4,194,329 tokens | 32K build s | 32K query sum s | 32K retained prefix MB |
|---|---:|---:|---:|---:|---:|
| Four sinks and 508 recent global tokens | 0 | — | 15.71 | 4.99 | 9.43 |
| Quest | 25 | — | 23.39 | 7.54 | 220.74 |
| Index | 100 | 100 | 0.07 | 8.35 | 0.92 |
| Index plus KV memory | 100 | 87.5 | 1.01 | 8.61 | 1.71 |

This is a PyTorch [Quest](https://arxiv.org/abs/2406.10774) algorithm implementation for Gemma. Each global query head bounds page relevance from rotated key extrema. Single-token decoding gathers at most 512 entries in 16-token pages including the current page. Prefix and question prefill are dense. The full history is retained and some tensor operations still scale with length. Sink attention uses an exact bounded cache with the repository's position handling. Neither baseline is an optimized vendor kernel. No 4M Quest or sink run was performed. A full 4M global FP16 cache alone would require 24 GiB. The sink baseline could fit but would require full-stream prefill.

## A separate storage comparison

[Run 24](results/transfer24.jsonl) showed that collisions could consume the read budget. [Run 26](results/tagged26.jsonl) adds a fingerprint and uses new records, new questions, a shared concise instruction and an exact SQLite page control. Two-hop expansion promotes candidate terms from retrieved lines. No generated answers are used in that search.

| 16 questions across two 4M documents | Mean stored MB | Evidence tokens | Direct | Two-hop | Sum of answer time s |
|---|---:|---:|---:|---:|---:|
| Original passage index | 14.28 | 5,423 | 100 | 0 | 12.80 |
| Compressed, single pass | 3.72 | 584 | 100 | 0 | 10.88 |
| Compressed, expansion | 3.72 | 814 | 100 | 75 | 13.02 |
| Exact FTS5, same expansion | 11.77 | 814 | 100 | 75 | 12.78 |

[Compressed pages](packed.py) combine independent zlib chunks with short posting fingerprints, high-fanout filtering and source checks. The matched SQLite arm has the same page boundaries and expansion. Relative to that arm, storage fell 68.4%, mean construction increased from 0.37 to 0.72 s and there was no end-to-end speedup. The 85% reduction in evidence tokens versus the original passage index came from the narrower retrieval policy. These results are separate from the RULER architecture above.

A [256-question retrieval audit](results/page_audit.jsonl) found all requested reference strings for both systems, with identical evidence tokens on 255 queries. This measures evidence availability, not generated answers. A [later CPU-only optimization](results/page_fast.jsonl) first identifies candidate line offsets in each decoded page. Median compressed lookup fell from 3.75 to 0.94 ms on parcels and 2.68 to 0.79 ms on links. SQLite with the same optimization took 0.75 and 0.79 ms. One timing pass per configuration, warm local files and no inference in these timing numbers.

## Evidence and reproducibility

Follow [setup](RUNNING.md) with QA and essays. Follow [the long generator instructions](MILLION.md) for 4M. Keep the seeded inputs separate. Commands below assume a POSIX shell.

```sh
python -m unittest discover
python frontier_report.py --matched-only
for t in cwe fwe qa_1; do
  python generate.py --long --length 4194304 --task "$t" --transfer-seed 1596731
done
python frontier_report.py
python hybrid_report.py fanout21 priority22 adaptive23 transfer24 tagged26 reader heldout
python page_audit.py
python fanout.py runs/new.jsonl --adaptive --robust --ruler cwe fwe qa_1 qa_2 vt niah_single_1 niah_multikey_2 niah_multikey_3
python fanout.py runs/new-transfer.jsonl --adaptive --robust --transfer-seed 1596731 --ruler cwe fwe qa_1
python fanout.py runs/new-essays.jsonl --adaptive --robust --variants --ruler niah_single_2 niah_single_3 niah_multikey_1 niah_multiquery niah_multivalue
```

[Run 22](results/priority22.jsonl) compared raw spans, bare sampled words and the latter plus field. [Run 23](results/adaptive23.jsonl) exposed the routing failure. [Run 25](results/dual25.jsonl) used revision 88bdafe with [transfer](results/transfer25.jsonl). [Run 27](results/echo27.jsonl) used 4aa7545 with [transfer](results/fresh27.jsonl) and [essay variants](results/variants27.jsonl). The [audit](frontier_report.py) always replaces both word tasks with every retested row. All other matched tasks use the identical unmodified path from run 25. The combined result spans two executions. Transfer and variant scoring require their local generator outputs. The separate [Q8 CPU pilot](results/reader.jsonl) used a larger sketch and is excluded from GPU aggregates.

The main barriers to a frontier claim are five examples per task, adaptation to benchmark examples, incomplete source parity, narrow synthetic transfer, and missing large-scale comparisons against optimized reusable KV and retrieval systems. Relevant alternatives include [BEAVER](https://arxiv.org/abs/2603.19635), [KV²](https://arxiv.org/abs/2610.03198), [IndexMem](https://arxiv.org/abs/2605.25475) and [Self-Indexing Attention](https://arxiv.org/abs/2609.13205). Their reported scores cannot be compared directly under this protocol.
