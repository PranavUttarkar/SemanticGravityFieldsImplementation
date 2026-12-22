# Unified text memory at 4M

**The frozen reader scored 83.87% on 65 new inputs across all 13 families.** It missed the 90% target. During development it reached 90.33% on the 40 prompts that match the SGF archive. The other 25 prompts are essay variants. On all 65 local development prompts the same reader scored 92.13%. The full paper result remains unreplicated. The [SGF paper](https://arxiv.org/pdf/2612.17084) reports 82.4 on all 13 families with a different method. The [archive](https://www.semgrav.ai/research/fixed-memory-long-context) scores 72.08 on the identical 40.

The 40 cases measure progress on those examples. They cannot establish a new state of the art. The [full holdout](results/unified_holdout.jsonl) is a within-generator test using seed 98471503, five examples per family and QA indices sampled from 5000 through 5899. The generator lengths range from 3,952,857 to 4,194,304. All source hashes must differ from development and prior transfer data. Questions use familiar templates and sources. For QA 1, the background can repeat the same articles.

| Final holdout | Score % |
|---|---:|
| QA 1 and QA 2 | 20 and 60 |
| Common and frequent words | 98 and 93.33 |
| Variable tracking | 44 |
| Single needles 1, 2, 3 | 100, 80, 100 |
| Multikey 1, 2, 3 | 100, 100, 100 |
| Multiquery and multivalue | 95 and 100 |

Both word tasks had four fully correct lists out of five. Lexical retrieval tied neural reranking on both QA families. Only 4/10 QA responses passed. Across the three new QA cohorts (offset, blind and full holdout), the neural reader scored 16/26 on QA 1 and 14/26 on QA 2. These different topic mixes are much less favorable than the development examples.

**Post-hoc QA diagnostic.** In three holdout QA 1 cases the lossy directory had dropped every term in the question. The optional `--policy coverage` retains all postings for prose and ignores only terms present on more than 80% of pages during search. On the [31 QA 1 cases](results/unified_support.jsonl) the selected evidence contained an accepted answer in 25 cases versus 22 before the change. By cohort, development stayed at 5/5, offset stayed at 4/5, blind increased from 12 to 13 of 16 and the final holdout increased from 1 to 3 of 5. Mean index bytes increased from 851,165 to 961,528. This is evidence availability measured after inspecting failures. No generated-answer gain is established for this option. Repeat with `python support_transfer.py runs/new_support.jsonl` after preparing data.

The observed gain over the archived scores is 18.25 points. Resampling the eight family differences with replacement 50,000 times gives a central 95% range of 5.00 to 31.75 points. This is a sensitivity check on family composition. It does not account for prompt reuse during development, omitted families or model selection. Run [paired_stats.py](paired_stats.py) to reproduce this and the two-sided sign tests.

## What is actually stored

[Unified](unified.py) ingests the body before the final question. It builds [compressed text pages](packed.py), a lossy directory of page postings, and small previews. It removes duplicate lines or paragraphs, making this particularly effective on repeated synthetic noise. The representation loses order and multiplicity in those layouts. Disk use grows with source diversity. The original body stays in the evaluation process for scoring and generating delayed questions. Retrieval has no access to it.

* Short records use verified lexical lookup and a second hop via rare terms. Compact documents go directly to Gemma.
* Prose uses overlapping passages. Titled paragraphs get a normalized title key. The CPU [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) scores up to 24 initial passages, then up to 12 more reached by links from two seeds. Title keys and coverage affect the ranking. The lexical arm shares the store and direct title search. The paired difference includes second-hop expansion.
* Long uninterrupted streams use windows around rare query terms or a learned sample. [Fast memory](fast_memory.py) trains a sparse linear map on one half to reconstruct signed features on the other, then reverses the halves. Good predictions are sampled more often, in source order. The sampler has a strong recurrence bias. It receives no question, labels, number of requested answers or task identifier. There is no top-frequency answer list, exact counter, variable solver or answer parser. The raw baseline uses different routing and no learned sample. The change is a package comparison.
* Gemma 4 E2B IT generates every answer greedily. It reuses a system prefix and builds ordinary KV for selected evidence and the question. This is external retrieval with a short active cache. The learned reader does not maintain SGF wells or prefill the full source through Gemma. The earlier [field ablation](FRONTIER.md) found no score gain.

## Results

Kaggle T4, nominal 4,194,304-token bucket. RULER lengths include generation allowance and can undershoot the target. For example the shortest matched item has a generator length of 3,944,712. Each original family has five prompts. All means use the [same scorer](reference.py), substring recall for lists and any acceptable substring for QA. Extra answers can go unpenalized. Archived SGF uses its published scores. Our scorer yields 71.58 on those SGF answers because of one common-word discrepancy.

| Family | SGF archive | Raw v28 | Learned v32 | Blind v33 |
|---|---:|---:|---:|---:|
| QA 1 | 80 | 60 | 100 | 75 |
| QA 2 | 40 | 60 | 80 | 62.50 |
| Common words | 38 | 0 | 80 | 97.50 |
| Frequent words | 86.67 | 93.33 | 86.67 | 91.67 |
| Variable tracking | 32 | 76 | 76 | — |
| Single needle in noise | 100 | 100 | 100 | — |
| Multikey number | 100 | 100 | 100 | — |
| Multikey UUID | 100 | 100 | 100 | — |
| **Matched eight-family mean** | **72.08** | **73.67** | **90.33** | — |
| Five local essay families | — | 96 | 95 | — |
| **Mixed 13-family mean** | — | **82.26** | **92.13** | — |

The learned reader got 100, 100, 80, 95 and 100 on the local single-number, single-UUID, multikey, multiquery and multivalue essays. Repeating full NLTK sentence segmentation on the first local single-number, single-UUID, multikey and multivalue examples gave identical text to our fast path and still failed archive hashes. The original missing source or generator difference is unresolved.

The blind test uses 16 nonadjacent questions per QA dataset and eight inputs per word task with seed 9042719. The equal-family mean is **81.67%**. The lexical arm gets 12/16 and 9/16 on QA versus 12/16 and 10/16 learned. The learned arm wins four QA cases and loses three. Mean QA time after setup rises from 1.14 to 2.68 s. The separate offset-2300 run gets 3/5 and 1/5 learned versus 5/5 and 2/5 lexical. Its word inputs repeat an earlier seed. The evidence for paying for neural reranking is weak.

On a stricter blind check that requires the complete list without extra or duplicate words, 7/8 common-word and 6/8 frequent-word answers are correct. Reported percentages in the table measure recall.

## One index for 48 questions

[Kaggle 36](results/unified_shared.jsonl) mixed 30,895 titled paragraphs from SQuAD and HotpotQA into a single 4,194,386-token document. It took 2.94 s to build an 11.85 MB store. The evaluator waited for the store and prefix to be sealed before drawing 24 questions from each dataset, requiring all annotated Hotpot supporting titles to be present. Only the question went to retrieval. These are independent branches and are scored against the original dataset strings. The added distractors can make answers ambiguous. This is a separate reuse workload.

| Method | SQuAD | HotpotQA | Mean query time | Median first token |
|---|---:|---:|---:|---:|
| Lexical | 12/24 | 11/24 | 0.993 s | 0.460 s |
| Neural reranking | 10/24 | 14/24 | 2.507 s | 2.017 s |
| Fast title links | 11/24 | 13/24 | 0.891 s | 0.368 s |

The fast policy used a smaller evidence budget and scored four questions the neural reader missed. The reverse happened four times. This tie at 50% offers no assurance of equivalent accuracy elsewhere. Rebuild the document and verify the rows with `python shared_qa.py results/unified_shared.jsonl`.

## Matched-budget retrieval on a second set of questions

The [paragraph experiment](paragraph_trial.py) kept the 4,194,386-token corpus fixed and sampled another 48 questions after ingestion. It excluded the data ranges used by the previous shared QA and the earlier blind QA indices. The new [paragraph store](doc_memory.py) puts individual record IDs in compressed postings, then decompresses groups of 12 records for final ranking. It uses inverse document frequency, phrase overlap and optional searches for titles introduced by the first result. No neural reranker was loaded. The SQLite control uses FTS5 with its built-in BM25, full positional information and default tokenizer. All arms pass up to 180 tokens from each of three passages to the same model and rotate run order.

| Reader | SQuAD | HotpotQA | Index MB | Setup s | Lookup ms | Query s | Setup + 48 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQLite BM25 | 16/24 | 9/24 | 29.22 | 1.12 | 66.4 | 0.800 | 39.51 |
| Compressed paragraphs | 19/24 | 7/24 | 13.46 | 2.39 | 10.0 | 0.755 | 38.63 |
| With title links | 19/24 | 8/24 | 13.46 | 2.39 | 11.9 | 0.759 | 38.83 |

The 53.9% reduction measures serialized index storage, counting the length array too. The GPU peak increase during a query averaged about 30 MB across all three. Title links beat BM25 on four questions and lost on two, with 42 ties (two-sided sign test p = 0.6875). There is no reliable accuracy lead. The 5.6× lookup speed advantage includes query tokenization of selected evidence. Index building was slower, and end-to-end time fell by only 1.7%. This compares against a full SQLite index, and does not establish a lead over optimized compressed retrieval engines. Verify with `python paragraph_trial.py results/unified_paragraph.jsonl` and `python paired_stats.py paragraph`.

## Where cross-fitting breaks

In [a controlled locality test](stress_sampler.py), 13 randomly chosen strings each appear 27 times among 65,523 distractors that appear three times each. Each trial changes where the important words occur while preserving all multiplicities. Across five seeds both contiguous-half samplers retained every target under uniform placement and zero when all were in the first quarter. Their training split had no examples of the rare localized patterns when scoring the opposite split.

The compact version assigns occurrences randomly to two disjoint folds and restores source order at the end. It retains all 13 targets on all five seeds even when the repeated words are localized within the first 1% of background. In that condition 97.91% of its 172 sampled tokens belonged to the target set. These [45 observations](results/sampler_stress.jsonl) concern support in the sample, before the language model reads it. The random split was designed in response to this failure and needs independent validation.

**Compact regression.** The 8-bit table has five output dimensions and takes 15 MiB. Version 37 combined that change with random splits, shorter stream windows and a distinct-list instruction on non-prose inputs. With the same 65 examples, recall was 83.58% matched and 87.97% mixed. QA was unchanged. Common words rose to 82%, but 0/5 lists were exactly correct. Frequent words stayed at 86.67%. Variable tracking fell from 76% to 20% because every answer contained a single variable. That path uses no reconstruction table, so the regression implicates the instruction. The default reader retains the original prompt.

## Sparse attention controls

Each synthetic source is sealed once and queried eight times with fresh branches. A single-key or two-key parcel query requires direct lookup. A shuffled archive-to-depot-to-code query needs a join. The strict metric requires exactly the reference multiset of decimal sequences, ignoring formatting. Times are synchronized wall seconds for one setup plus eight answers. Bytes below are decimal MB for retained GPU state and index file separately.

| Source tokens | Policy | Strict | Recall % | Seconds | GPU MB | Disk MB |
|---|---|---:|---:|---:|---:|---:|
| 32,791 | Sink | 0/8 | 0 | 19.39 | 9.43 | 0 |
| 32,791 | Quest | 1/8 | 31.25 | 29.38 | 220.90 | 0 |
| 32,791 | Unified | 8/8 | 100 | 6.34 | 1.29 | 0.29 |
| 55,264 | Sink | 0/8 | 0 | 30.38 | 9.43 | 0 |
| 55,264 | Quest | 0/8 | 0 | 58.04 | 367.67 | 0 |
| 55,264 | Unified | 8/8 | 100 | 3.90 | 1.29 | 0.31 |
| 4,194,329 | Unified | 8/8 | 100 | 7.40 | 1.29 | 3.57 |
| 4,204,418 | Unified | 8/8 | 100 | 4.96 | 1.29 | 3.86 |
| 4,194,329 | Sink, paired rerun | 0/8 | 0 | 1876.63 | 9.43 | 0 |
| 4,194,329 | Unified, paired rerun | 8/8 | 100 | 7.33 | 1.29 | 3.57 |

The last pair ran in the same Kaggle job on the same ledger as version 29. The [streaming control](streaming_graph.py) checked four consecutive CUDA graph prefill steps for exact cache equality against eager execution. Prefix processing took 1,871.88 s with the sink cache and 1.12 s with the index. Average subsequent queries took 0.593 and 0.776 s respectively. The roughly 256× difference for setup plus eight queries comes from skipping the source model pass. It is specific to this implementation and exact-key workload. The rerun reuses previously tested synthetic questions, generated only after sealing. Input weights, Python memory and graph workspace are outside the retained cache figures.

These are local PyTorch implementations. The [Quest](https://arxiv.org/abs/2406.10774) mechanism uses 16-token page extrema and at most 512 selected tokens per global head at single-token decode. Prefill and question blocks use dense global attention. The implementation recomputes rotations and lacks the authors' optimized kernels. The streaming control retains four sinks and 508 recent global positions with 128-token prefill chunks. Both preserve Gemma's local layers. The 4M dense Quest backing KV exceeds a single T4. No Quest time at 4M is inferred. The index wins on setup and retained GPU memory in these synthetic trials. On the 32K ledger the average query alone takes 0.783 s versus 0.491 s sink and 0.750 s Quest. Exact identifiers favor lexical retrieval. Timings exclude sparse input tokenization, model loading, source construction and evaluation. These are latency measurements, not FLOP or energy measurements.

Across the 40 matched learned cases, median index storage is 2.88 MB, median active GPU cache is 6.41 MB and median incremental GPU peak during a query is 24.71 MB. Maxima are 11.19, 11.20 and 35.96 MB. Retained GPU state counts the 70-token system prefix. It excludes the model, CPU runtime, previews, OS page cache, and working allocations. MiniLM adds 23.2 MB of serialized CPU weights and is loaded even on record tests where it is idle. The float sampler alone allocates a temporary 120 MiB weight table. Total system peak memory has not been shown superior.

## Host build memory

[Host profiling](profile_host.py) runs one reader at a time in a separate Windows CPU process. Peak working set includes the interpreter, source string and indexing temporaries, excluding data generation, Gemma and MiniLM. One first prompt was tested per family. The [old builder](results/host_build.jsonl) and [bounded staging version](results/host_stream.jsonl) gave identical disk sizes across all ten trials. Byte comparisons also matched for seven compact indexes and previews. The staging change followed the Kaggle 37 launch. These local memory numbers must not be attributed to that GPU job.

| First 4M sample, compact policy | Original peak MB | Revised peak MB |
|---|---:|---:|
| Common words | 111.7 | 86.8 |
| Frequent words | 180.4 | 92.8 |
| QA 2 | 259.4 | 186.3 |
| Multikey number | 106.2 | 70.2 |
| Single needle in essay | 343.0 | 243.7 |

## Reproduction

Install [dependencies](requirements.txt). Kaggle launchers use a fresh checkout with internet, a T4 and write JSONL to /kaggle/working. Run `python kaggle_unified.py` followed by the mode. Each run downloads the pinned model and checks data. The archive records below preserve 778 generations from ten successful executions. They include paired controls, repeated questions and exploratory variants. Two additional attempts stopped before evaluation, one on an interrupted weights download and one on an inference wrapper error.

| Kaggle | Mode | Commit | Output |
|---|---|---|---|
| 28 | suite | 86af0e6 | [raw](results/unified_raw.jsonl) |
| 29 | sparse | 86af0e6 | [sparse](results/unified_sparse.jsonl) |
| 31 | fresh | 156f69a | [offset](results/unified_offset.jsonl) |
| 32 | learn | 156f69a | [learned](results/unified_learn.jsonl) |
| 33 | blind | 37c61f6 | [blind](results/unified_blind.jsonl) |
| 35 | sink | a3bc223 | [full streaming](results/unified_sink.jsonl) |
| 36 | shared | a3bc223 | [shared corpus](results/unified_shared.jsonl) |
| 37 | compact | b070cce | [compact](results/unified_compact.jsonl) |
| 38 | paragraph | 9ea1d89 | [BM25 and compressed paragraph readers](results/unified_paragraph.jsonl) |
| 39 | holdout | dd31c0d | [all 13 families](results/unified_holdout.jsonl) |

Use current main to verify. Run `python setup_data.py --qa --essays`, then `python audit_unified.py --prepare` to regenerate missing validation files, check source and question digests, coverage, scoring, and sparse results. The older offset run now has a distinct QA directory to preserve prior experiments. Allow several GB for generated data in addition to model storage.

## Research context and limits

The broad ideas have prior work. [Test-time training layers](https://arxiv.org/abs/2407.04620) and [Titans](https://arxiv.org/abs/2501.00663) study learned memory at inference. Here the learned state is a disposable evidence sampler outside Gemma. [StreamingLLM](https://arxiv.org/abs/2309.17453) informs the sink control. Training, accelerator kernels and supported context lengths vary across methods.

Relevant comparisons beyond our tests include [BEAVER](https://arxiv.org/abs/2603.19635) for structural prompt compression, [CoMem](https://arxiv.org/abs/2607.28263) for reusable intermediate representations, [MiniCPM-SALA](https://arxiv.org/abs/2602.11761) for hybrid sparse and linear attention and [Self-Indexing Attention](https://arxiv.org/abs/2609.13205) for shared sparse prefill and decode. We have no head-to-head results against those systems. The current evidence supports a workload-specific reduction in index storage and GPU prefill. A general efficiency or novelty claim would require matched hardware, stronger optimized implementations, equivalent accuracy and end-to-end accounting for host and GPU allocations.
