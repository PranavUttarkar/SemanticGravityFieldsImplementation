# Learned retrieval and short-cache reading at 4M

**92.74% across two new 13-family runs** with Gemma 4 E2B IT on Kaggle T4. The scores are 92.67% and 92.82% on different generator seeds. A stricter answer metric gives 80.0% over the same 130 prompts. Both use the frozen cascade. Later sampler changes are separate experiments.

The strongest practical evidence comes from the paired multi-hop retrieval test and a full 4M streaming comparison. This is a trained external retrieval system with a short ordinary KV cache. It does not implement the paper's fixed-size field, prove the value of gravity, or establish a new state of the art. [SGF](https://arxiv.org/abs/2612.17084) reports 82.4% at 4M with a different architecture and input set. The [earlier ablation](FRONTIER.md) found no score gain from our field. The archive and independent input generation details are in [UNIFIED.md](UNIFIED.md).

## Two fresh seeds

| Task | [57134291](results/unified_cascade.jsonl) | [72982153](results/unified_repeat.jsonl) | Strict passes out of 10 |
|---|---:|---:|---:|
| QA 1 | 80 | 100 | 5 |
| QA 2 | 60 | 60 | 4 |
| Common words | 98 | 100 | 9 |
| Frequent words | 86.67 | 66.67 | 3 |
| Variable tracking | 100 | 100 | 10 |
| Single needle 1, 2 and 3 | 100 each | 100 each | 10 each |
| Multi-key 1 and 3 | 100 each | 100 each | 10 each |
| Multi-key 2 | 80 | 80 | 8 |
| Multi-query | 100 | 100 | 5 |
| Multi-value | 100 | 100 | 10 |

Each run has five prompts per family. The scorer accepts any reference substring for QA and measures reference substring recall for lists. Strict QA uses normalized exact match. For other tasks the entire multiset of alphanumeric or hyphenated items must agree. This penalizes repeated items, commentary and even correct key labels paired with values. The two metrics capture different error costs. The ten QA 1 prompts scored 9/10 versus 8/10 for the edge control. QA 2 scored 6/10 versus 5/10. The control shares the same compressed index, reader and instruction. The two-question improvement is inconclusive.

The target bucket is 4,194,304. Actual generator lengths including response allowance range from 3,702,377 to 4,194,304. The questions are new within familiar generator templates. These are not independent draws of new domains. A within-family prompt bootstrap with 30,000 resamples gives a descriptive 95% interval of 89.23–96.00%. Shared random layouts and training choices limit this estimate. The experiment does not establish a population lower bound of 90%.

Both multi-key 2 failures have conflicting source statements. In seed 57134291 index 0, square-timetable appears with 6412625 and 8232744. In seed 72982153 index 2, frantic-rainstorm appears with 5615407 and 1558696. Both values were retrieved each time. Gemma generated the first and the reference selected the second. Both failures are included unchanged.

## What the model sees

The indexing API receives only the document body. Questions enter after the index is built. The scoring harness retains raw inputs and labels separately. No task identifier or reference is required by the reader. The implementation exploits paragraph separators, repeated lines, title metadata and word recurrence. The layout rules are heuristic. They can discard multiplicity, order and useful short headers.

1. Long collections of paragraphs use compressed groups of 12 records and a 24-bit hashed posting key per term. The directory supports up to 65,536 records. A first ranker scores lexical candidates and title matches. Up to three seeds supply title links. A separate model reranks up to 80 candidates using query coverage, coverage missing from each seed, phrase overlap and link evidence. The top three raw passages supply at most 180 tokens each. The budget policy always keeps the first passage and retains subsequent passages with logit at least −2.2.
2. Short records and continuous text use [packed pages](packed.py). The new filter computes posting frequency by full tag, avoiding accidental deletion of rare tags in a busy directory slot. On two previously missed essay cases this recovered all five values in the evidence. Short deduplicated documents receive a general instruction to follow references and include intermediate items. Gemma follows the assignment chains. There is no variable solver.
3. For long streams with no selective query match, [fast memory](fast_memory.py) cross-fits signed random features between halves and samples 172 raw word occurrences by reconstruction quality. The reader gets source text, without a frequency table or a computed answer. There is a substantial bias toward recurrence. No exact answer count is passed to the sampler.
4. The [reader](ask_memory.py) branches a cached system prompt, prefills retrieved evidence and generates greedily. KV is allocated for that short sequence. The source does not undergo full transformer prefill. The reader is designed for independent questions. It does not preserve every token for arbitrary continuation.

The two [tree ensembles](fit_pages.py) each have 80 depth-four trees. Training used 2,300 HotpotQA and 1,800 SQuAD training questions, 31,025 passages, and support membership labels. The second model used the 1,900 questions withheld from fitting the first. Serialized weights total 22,474 bytes. Unpacked NumPy tables occupy 69,440 bytes plus object overhead. The training runtime is unnecessary for inference.

The approach draws on conditional multi-hop selection in [Beam Retrieval](https://arxiv.org/abs/2308.08973) and the use of relations in [HippoRAG](https://arxiv.org/abs/2405.14831). Our implementation uses bounded title expansion and learned ranking. Those systems were not benchmarked here.

## Evidence retrieval on 2,000 additional questions

One 4,194,386-token document contains 30,895 titled passages from the SQuAD and HotpotQA development collections. Sampling is restricted to answerable questions whose supporting passages are in the document. Supporting annotations only enter cohort selection and evaluation. The [2,000 questions](results/page_scale.jsonl) exclude the initial 400-question development diagnostic and the 80-question GPU test. No normalized question overlap was found with the ranker training set. Passage overlap across evaluation samples is expected. This is a custom shared-corpus task.

| Method | SQuAD all support % | HotpotQA all support % | Mean HotpotQA evidence tokens |
|---|---:|---:|---:|
| SQLite FTS5 BM25 | 84.1 | 44.5 | 317 |
| Previous title edges | 81.3 | 58.8 | 316 |
| First ranker | 85.2 | 55.7 | 308 |
| Both rankers | 85.4 | 79.0 | 311 |
| Both with budget | 80.7 | 71.6 | 226 |

Each column covers 1,000 questions. All support means every annotated passage appeared among the retrieved documents before token clipping. It does not ensure the final evidence contains the answer. Against BM25 the linked ranker wins 360 and loses 15 HotpotQA cases, with 625 ties. Against title edges it wins 214 and loses 12. On SQuAD it wins 44 and loses 31 against BM25, two-sided paired sign p = 0.165. A comparison with a single default SQLite configuration cannot establish frontier retrieval performance.

## Measured GPU comparisons

[Full 4M natural QA](results/unified_natural4.jsonl) uses the same 80 questions for both arms, with the same Gemma checkpoint and generation limit. [The 32K experiment](results/unified_natural.jsonl) uses 16 SQuAD and 16 HotpotQA questions on a 32,902-token document. Seven questions in the 32K comparison also appear somewhere in the broader development or retrieval cohorts. The two comparisons are separate.

| Context and method | Substring hits | Exact matches | Setup s | Mean query s | Setup + queries s | Retained KV and metadata MB | Max active cache MB | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4M streaming | 11/80 | 0/80 | 1775.15 | 2.348 | 1963.03 | 9.43 | 9.43 | 0 |
| 4M linked | 52/80 | 37/80 | 2.56 | 0.733 | 61.18 | 1.29 | 10.33 | 13.49 |
| 32K streaming | 4/32 | 0/32 | 15.88 | 1.766 | 72.38 | 9.43 | 9.43 | 0 |
| 32K Quest-style | 9/32 | 5/32 | 23.86 | 0.461 | 38.60 | 221.79 | 222.12 | 0 |
| 32K linked | 24/32 | 15/32 | 0.10 | 0.733 | 23.56 | 1.29 | 10.08 | 0.39 |

The 4M workload took **32.1× less elapsed time** with the linked reader. Streaming frequently declined to answer or repeated the question, earning some false-positive substring hits. It generated 39.5 tokens on average versus 7.3 for the linked reader. The largest difference comes from avoiding full prefill. At 32K, Quest was faster per query after setup. The timing advantage depends on reuse and output length.

[StreamingLLM](https://arxiv.org/abs/2309.17453) and [Quest](https://arxiv.org/abs/2406.10774) inform the local PyTorch controls. Streaming uses four sinks and 508 recent global positions. A CUDA graph was checked against four eager state updates before long prefill. Quest uses dense prefill, page extrema for 16-token blocks and up to 512 global keys per head on single-token decode. Local layers remain intact. The implementations lack the authors' optimized kernels. There is no 4M Quest measurement.

All MB are decimal. Retained GPU state excludes model weights and the index. Active cache is measured at the end of a question. Mean incremental peak GPU allocation at 4M was 29.39 MB for linked and 23.47 MB for streaming. The linked index includes compressed disk storage, length array and serialized rankers. The streaming control uses less combined storage. Peak host memory, OS caching, model loading, source preparation, sparse input tokenization, FLOPs, and energy are outside the comparison. The stream learner can transiently allocate a 126 MB float32 table on CPU. The reported 1.29 MB is a shared prefix, not total resident memory.

## First paired QA trial

The [four-way trial](results/unified_pages.jsonl) on the 80 questions scored 48/80 for BM25, 49/80 for title edges, 49/80 for the first ranker and 52/80 for the linked reader. Against BM25 there were six wins and two losses, two-sided paired sign p = 0.289. All four scored 33/40 for SQuAD. Index storage was 13.49 versus 29.22 MB for BM25. Setup was slower at 2.54 versus 1.15 seconds. The linked predictions agree verbatim with the separate streaming comparison.

In the [paired budget trial](results/unified_budget.jsonl) selecting fewer passages reduced evidence from 362.5 to 218.7 tokens, mean active cache from 8.65 to 6.29 MB and mean latency from 0.779 to 0.724 seconds. The smaller budget scored 54/80 versus 52/80, three wins and one loss. The 2,000-question test shows a real support recall penalty.

## Second corpus and 240 new questions

Kaggle run 45 rebuilt the index over 31,054 records totaling 4,194,330 tokens. The second collection shares 14,519 records with the first. No normalized question overlaps were found between these 240, training, the earlier 80, the 400 development questions or the 2,000 retrieval questions. One question in the second 65-prompt RULER run also appears in the 2,000-question retrieval diagnostic. All rows remain included. Check with [split_check.py](split_check.py).

| Method | SQuAD hits /120 | HotpotQA hits /120 | Exact /240 | Evidence tokens | Index MB | Mean active cache MB | Setup + 240 queries s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BM25](results/second_bm25.jsonl) | 88 | 46 | 84 | 377 | 29.20 | 8.87 | 212.84 |
| [Linked](results/second_linked.jsonl) | 90 | 62 | 95 | 364 | 13.49 | 8.69 | 203.67 |
| [Adaptive](results/second_adaptive.jsonl) | 85 | 64 | 95 | 215 | 13.49 | 6.21 | 170.08 |
| [Adaptive + examples](results/second_examples.jsonl) | 88 | 72 | 114 | 215 | 13.49 | 7.80 | 160.44 |

The first two answer columns use substring scoring. The exact column compares normalized answers. The linked reader wins 34 and loses 16 versus BM25 on substring scoring (paired sign p = 0.015), but its exact-match advantage alone is inconclusive (25 wins, 14 losses, p = 0.108). Three hand-written illustrative exchanges cached in the prefix improved exact matches over adaptive alone, 22 wins and three losses (p = 0.000157), without changing retrieved evidence. They increased the retained prefix from 1.29 to 3.06 MB. The answers were shorter on average, affecting latency.

The combined recipe wins 39 and loses nine on exact match versus BM25 (p = 0.0000152). This includes a prompt change. Tests are exploratory and unadjusted for multiple comparisons. Method order rotates within each dataset on this second corpus. Hardware timing is one run per condition.

### Matched-prompt follow-up

Run 47 repeated the same 240 questions with identical cached examples in both arms. [Learned retrieval with the adaptive budget](results/control_examples.jsonl) reproduced all 240 prior generations byte for byte. [BM25 with the same examples](results/control_bm25demo.jsonl) improved to 87 exact matches. The learned reader got 114, with 36 paired wins and nine losses (two-sided sign p = 0.000066). This comparison isolates a change in retrieval and evidence budget together.

| Same prompt | SQuAD exact | HotpotQA exact | All exact | Substring hits | Setup s | Setup + 240 s | Active cache MB, mean | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 50/120 | 37/120 | 36.25% | 139 | 1.34 | 201.71 | 9.85 | 29.20 |
| Learned + adaptive | 55/120 | 59/120 | 47.50% | 160 | 2.73 | 157.54 | 7.80 | 13.49 |

The HotpotQA comparison had 25 exact wins and three losses. SQuAD had 11 wins and six losses, p = 0.332. Both retained a 3.06 MB prefix. The learned method took 21.9% less elapsed time and used 53.8% less index space. These are task-specific results. There is no claim of equal output length or lower total process memory. The CLI configuration is `python ask_memory.py your-file.txt --policy examples --limit 64` with ordinary titles.

## What failed to transfer

A [slower random-feature learner](timescale.py) switches learning rates when a probe predicts a large share of the held-out stream accurately. It was developed after viewing the two transfer runs. On [synthetic power-law perturbations](results/stress_sampling.jsonl) the slower learner often preserved just three distinct words. When the exponent was 2, it preserved an average of three of the five most common words, compared with five for the original learner. Its concentration can be harmful when the question is unknown at ingest. These are evidence diagnostics. The separate GPU word trial tests generated answers.

The [combined development run](results/unified_multiscale.jsonl) used this sampler, the posting fix and the smaller passage budget. It scored 89.17% on the 40 hash-matched prompts versus 72.08% for archived SGF and 90.33% for our previous model on those same prompts. QA 1 was 60%, QA 2 was 80%, common words 80%, frequent words 93.33% and variable tracking 100%. Including the 25 local essay variants gave 92.95%. These numbers come from reused prompts and cannot substitute for the full SGF comparison.

The [fresh word trial](results/second_timescale.jsonl) compares only the fallback samplers with the same header and Gemma reader. Each sampler scored 94.44% on 12 frequent-word streams and 98.33% on 12 common-word streams. Each returned ten fully correct lists per family. One seed controls much of the distribution and order. This does not replace the lower frequency scores on the two full runs.

## Index construction and candidate budgets

The original [Windows process profile](results/profile_pages.jsonl) peaked at 222.13 MB for the linked index. I changed the loader to consume an iterator of paragraphs. The [new profile](results/profile_stream.jsonl) peaked at 193.27 MB for loading all text in memory and **88.44 MB** when streaming the source file. The streaming process started at 33.70 MB and used 37.86 MB after 80 lookups. Setup took 3.03 seconds. The index size was unchanged. These are whole process working sets for a separate CPU-only test, excluding the language model, with no OS file-cache accounting. The deduplication set and posting directory still grow with the source. Files with 64 or fewer paragraph breaks take the in-memory path.

A [development sweep](results/width.jsonl) compared 4, 8, 16 and 32 first-stage lexical candidates plus direct title hits. On [2,000 other questions](results/width_large.jsonl), moving from 32 to 8 reduced mean groups read from 37.33 to 13.69 and mean Windows retrieval time from 30.86 ms to 20.80 ms. SQuAD support fell from 85.4 to 84.1% and HotpotQA from 79.0 to 77.3%. The GPU trials use 32. No generation accuracy gain is inferred from these CPU measurements.

## Reproduction

Install [requirements](requirements.txt) and run `python setup_data.py --qa --essays`. The archived tables are sufficient for inference. To retrain, install XGBoost 3.2.0 and run `python fit_pages.py`. Training data downloads have pinned checksums. Two deployment files are regenerated under weights. The CLI supports `--policy cascade`, `--policy budget` and the experimental `--policy multiscale`.

| Kaggle version | Mode | Commit | Experiment |
|---|---|---|---|
| 40 | pages | 96d31bd | Four-way paired 4M natural QA |
| 41 | cascade | b2d782a | Fresh 65 plus 10 controls |
| 42 | budget | 2879fbb | Adaptive budget and 32K sparse controls |
| 43 | repeat | f3b84fe | Second 65 plus 10 controls |
| 44 | natural4 | 7cd842f | Full 4M streaming comparison |
| 45 | second | 558640b | Fresh word pairs and second natural corpus |
| 46 | multiscale | 3c975cc | Integrated development comparison |
| 47 | control | 5314099 | BM25 and adaptive retrieval with identical examples |

Run `python kaggle_unified.py MODE` in a fresh Kaggle GPU checkout of the recorded revision. Holdout hashes, scored outputs and timing records are in results. The local audits require several GB of generated inputs. Timing and bitwise GPU generation can vary by machine.

~~~sh
python -m unittest discover
python word_trial.py --prepare
python word_trial.py results/second_timescale.jsonl
python page_trial.py second
python page_trial.py control
python page_stats.py second control
python audit_unified.py --prepare cascade repeat multiscale
python page_stats.py cascade repeat pages budget natural natural4
python page_trial.py results/unified_pages.jsonl
python page_trial.py results/unified_budget.jsonl
python sparse_pages.py results/unified_natural.jsonl
python sparse_pages.py results/unified_natural4.jsonl
python page_scale.py results/page_scale.jsonl
python split_check.py
~~~

For a fresh retrieval run use `python page_scale.py runs/new_scale.jsonl --run`. The title interventions are described in [the organization study](ORGANIZATION.md). The CPU profiling script uses Windows working-set fields. Some earlier GitHub browser commits have unrelated auto-generated titles. The linked JSONL artifacts and independently checked hashes identify the experiments.
