# Can a memory recommender trained on invented worlds follow a changing fact?

An assistant has one slot for a past message. The challenge is to pick the current answer while preserving older information that remains true. We separated finding matches, selecting the current match, asking for memory, and answering. The experiments use different models and different metrics. There is no single system achieving all the numbers below.

## What we learned about changing information

We used the [LongMemEval-S release](https://huggingface.co/datasets/xiaowu0162/longmemeval) and its annotated user turns. These are benchmark conversations. They do not establish product behavior on private user histories. Only user text was indexed for the one-slot test. We sorted by session timestamp, preserving within-session order. Dates sometimes disagree with file order. This tests timestamp recency. It cannot infer the actual date of an event described retrospectively.

[latest.py](latest.py) creates 900 histories from random word IDs. Each has 65–180 turns with noisy overlap, one to four relevant turns, and distractors. A logistic fit estimates how likely each of the top twelve BM25 hits is to be relevant from rank and absolute and relative scores. The six fitted numbers in [latest.json](weights/latest.json) never see a real question or document during fitting. No neural reader or task label is used in ranking.

For a turn with estimated relevance p, we multiply p by the probability that all later retrieved turns are irrelevant, assuming independence. This approximation can fail when several turns describe the same issue. It assumes later matches supersede earlier ones. We tested it against using the largest relevance score alone and three simpler recency rules.

Of 78 update questions, six are designated abstention cases. Of the remaining 72, 70 have annotated user turns at two distinct timestamps. We reused each question with two histories. The first ends immediately before the second labeled timestamp. The second includes the entire history. These boundaries use evaluator labels. The ranker receives text and order only. This is a retrospective evidence test. We do not assume that the benchmark supplies a valid earlier answer. The stable control uses 64 answerable single-session user questions with one annotated timestamp, a proxy for facts without a later replacement.

| One recommended message | Earlier hit /70 | Updated hit /70 | Correct at both /70 | Stale after update /70 ↓ | Stable hit /64 |
|---|---:|---:|---:|---:|---:|
| BM25 | 47 | 20 | 15 | 24 | 49 |
| Synthetic relevance alone | 47 | 20 | 15 | 24 | — |
| Newest of three hits | 10 | 39 | 8 | 0 | 19 |
| Fixed relative confidence | 36 | 33 | 20 | 4 | 35 |
| Exponential recency | 43 | 35 | 22 | 10 | 38 |
| Probability of latest relevance | 42 | 40 | 24 | 2 | 38 |
| Equal mixture of stable and latest scores | 44 | 39 | 25 | 4 | 40 |

The latest-relevance rule improved updated hits by 28.57 percentage points versus BM25 (paired 95% bootstrap interval +12.86 to +42.86). Its advantage for getting both snapshots right was uncertain (+12.86 points, interval −2.86 to +28.57). It lost 11 stable hits. The recency controls and mixture were added after the first results, so these comparisons are exploratory. Low stale counts alone are misleading. Of 70 post-update selections by the latest rule, 40 were current, two stale and 28 missed both annotations. The fixed recency rule and the learned method are close. There is no convincing evidence that learning beats every heuristic.

See [paired outcomes](results/world_switch.jsonl) and [control outcomes](results/world_persistence.jsonl).

## Automatic delivery versus asking the reader

We ran [a local Gemma Q8 reader](recommend_q8.py) through llama.cpp on all 72 answerable update questions. For each question, one prompt asked whether to search previous conversations. Another explicitly described the tool and warned that personal facts might have changed. A fresh answer call received either one dated user turn (up to 750 characters) or no turn. Both gates use the same latest-relevance recommendation when they choose SEARCH. We score the corresponding deterministic answer from the same question, reusing identical prompts. The reader generates up to 24 tokens. We use case-folded word overlap F1 against the reference string, including any alternative phrasings in that string. This is a diagnostic and can penalize correct paraphrases or reward irrelevant overlap. The official benchmark uses a different evaluation.

| Policy | Search decisions | Mean answer token F1 × 100 | Mean input tokens including gate |
|---|---:|---:|---:|
| No history | 0 | 0.74 | 45.3 |
| Basic search prompt | 3 | 1.15 | 89.4 |
| Tool and freshness prompt | 63 | 21.72 | 172.5 |
| Automatic BM25 | 72 | 16.52 | 127.4 |
| Automatic latest-relevance recommendation | 72 | 23.33 | 132.3 |

The automatic policy gained 6.80 points over automatically supplying BM25 (paired question bootstrap 95% interval +1.85 to +11.82). Its lead over the better gate was 1.60 points (0 to +4.59). Automatic input cost was 23% lower than asking the second gate first. This excludes output tokens, lookup and CPU costs. These are two-call policies with an explicit choice, not spontaneous tool calls.

We also counted missed opportunities. On 45 questions the recommendation improved F1 over no history. The basic gate skipped 43 of those. The second gate skipped two. Automatic delivery lowered F1 once and tied on the other 26. The first 12 questions informed the second prompt. On the remaining 60 questions, the gates chose search 3 and 55 times. Automatic delivery scored 22.98 versus 17.06 for BM25. All questions were designed to require memory. This cannot establish the cost of unwanted injection on ordinary conversation.

[Per-question gate choices, scores and prompt sizes](results/world_q8.jsonl) are saved without dialogue text.

## Transfer to documents outside the original QA domain

[world.py](world.py) creates a graph of 2,800 random names and random text. It generates 1,800 queries, including direct, linked and unanswerable examples. A 1,121-parameter neural ranker uses the earlier 68 engineered features. This experiment replaces the earlier use of Wikipedia passages in synthetic question generation. The weights are trained entirely on invented data. The features and index reflect earlier engineering on QA data.

On [BEIR](https://github.com/beir-cellar/beir), the first ranker lost to SQLite FTS5 BM25 on all three initial test collections. Mean nDCG@10 multiplied by 100 was 57.44 vs 66.50 on SciFact, 25.89 vs 30.65 on NFCorpus and 12.18 vs 15.39 on SCIDOCS. Reciprocal rank fusion also fell short. The same ranker returned the newest marked user turn for 54/72 update questions in its top three, compared with 57 for BM25. Reserving two slots for a strong match and a recency-weighted match reached 47. Combining the top-three lists reached 57. These numbers are before any reader truncation.

## Moving work to ingestion

[impact.py](impact.py) simulates background and topic-bearing term counts across 64 relative document lengths, then fits an empirical likelihood ratio table and stores one quantized byte per posting. It also implements a fixed BM25 saturation formula and an equal blend. All three use the same compressed payload, 32-bit term hashes, 16-bit record IDs and a compiled accumulation loop. This has a 65,535-document limit per shard and a hash collision risk. Frequent terms can dominate some queries. We did not measure a sharded implementation.

We evaluated 3,677 queries. FiQA and ArguAna were added after the first three datasets. The comparison below uses BM25S 0.2.14 with its Numba scorer activated, Lucene IDF, k1 = 1.2 and b = 0.75. Both paths use the same tokenization, unique query terms, exclusion of matching query and record IDs, top-ten selection and decompression. The fixed index uses clipped Robertson IDF and capped counts. These choices, quantization and ties affect quality. The first four numbers per row are nDCG@10 times 100.

| Dataset | BM25S | Fixed | Synthetic | Blend | Median µs BM25S / fixed | MB BM25S / fixed | Build seconds BM25S / ours |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | 66.02 | 66.39 | 66.06 | 66.35 | 689.0 / 593.5 | 8.92 / 5.99 | 3.30 / 4.07 |
| NFCorpus | 30.47 | 30.64 | 30.63 | 30.90 | 310.0 / 262.0 | 6.66 / 4.47 | 1.71 / 3.66 |
| SCIDOCS | 15.23 | 15.45 | 14.89 | 15.26 | 970.5 / 894.5 | 37.11 / 24.31 | 8.34 / 10.34 |
| ArguAna | 41.77 | 43.06 | 39.45 | 41.18 | 1311.0 / 1201.5 | 12.29 / 7.94 | 2.43 / 4.53 |
| FiQA | 23.48 | 23.46 | 23.52 | 23.83 | 1932.5 / 1860.5 | 62.47 / 39.53 | 12.20 / 15.07 |

The fixed index used 33–37% fewer counted bytes and took 4–15% less median query time than compiled BM25S here. Build times were longer. BM25S construction was charged only for its own index, since it reused the compressed payload. The experimental build made all three variants, including generating the synthetic table. Times exclude JIT warm-up. Queries were interleaved on one Windows machine under concurrent load. Treat the timings as exploratory, especially the small FiQA margin.

Bytes count each standalone variant's packed arrays, compressed text and offsets. The comparison includes BM25S score arrays plus the same compressed payload. It excludes BM25S vocabulary overhead and Python runtime. The test harness holds multiple variants and the source collection concurrently. These numbers do not measure peak RAM or GPU memory. The fixed index gained 1.285 points on ArguAna (paired query bootstrap 95% interval +0.859 to +1.705), while the synthetic blend lost 0.589 points. The synthetic table has no consistent advantage. Intervals condition on these runs and do not adjust for multiple comparisons.

See [scoring code](impact_speed.py) and [per-query results](results/).

## How these results relate to published work

- [SproutRAG Table 2](https://arxiv.org/pdf/2606.18381) reports 76.47 answer F1 for its HotpotQA setup. The [official HotpotQA board](https://hotpotqa.github.io/) separates distractor, full-wiki, answer and support scores. [Stanford's SQuAD board](https://rajpurkar.github.io/SQuAD-explorer/) lists 93.214 F1 for an ensemble on SQuAD 2.0. These are different evaluations from retrieved evidence coverage, nDCG or the local conversational reader.
- [BM25S](https://arxiv.org/abs/2407.03618) and [DeepImpact](https://arxiv.org/abs/2104.12016) already study precomputed scores and learned term impacts. Compression and eager scoring alone cannot establish novelty.
- [LongMemEval](https://arxiv.org/abs/2410.10813), [T-MEM](https://arxiv.org/abs/2612.34037) and [work on conflicting reports](https://arxiv.org/abs/2612.30091) motivate explicit tests of freshness and conflicts. [MemCog](https://arxiv.org/abs/2605.28046) and [prospective memory work](https://arxiv.org/abs/2611.05731) address when memory should enter a conversation.

## Reproduction

Use the repository Python setup with CPU PyTorch, NumPy, scikit-learn, numba and bm25s 0.2.14. The local reader requires llama-server and the existing Gemma Q8 artifact. Downloads use ignored runs/ files with SHA-256 checks. Output files are overwritten by reruns.

```sh
python world.py
python world_ir.py scifact nfcorpus scidocs
python world_updates.py
python latest.py
python persistence.py
python recommend_q8.py
python impact.py scifact nfcorpus scidocs fiqa arguana
python impact_speed.py scifact nfcorpus scidocs arguana fiqa
python impact_speed.py --compiled scifact nfcorpus scidocs arguana fiqa
python world_report.py
python -m unittest discover
```

The early impact_* files are exploratory SQLite trials that include identical query and document IDs. Use the compiled_* files for comparison. speed_* uses BM25S with its NumPy scorer. world_reader is the preliminary 12-item pilot and overlaps the expanded local run. Do not pool them. Kaggle uses `python world_updates.py gpu` for a separate, multi-message reader trial. Its scores are independent of the local one-slot reader. The GPU runner uses a short KV cache.

## Next falsification test

Freeze the selection rules and compare three tasks on the same independently sourced history. Ask about a current fact, an earlier fact and an unrelated fact that should remain unchanged. Include turns that need no memory. Randomize whether two statements agree, supersede each other or describe distinct entities. Measure accepted answers, unnecessary injection, harmful changes from injection, stale evidence and latency with a fixed reader. A useful recommender should improve the first task without sacrificing the other two. The current results fail that standard.
