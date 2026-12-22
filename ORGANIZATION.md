# What survives when a memory loses its catalog?

**Research question**

How much of a retrieval system’s performance comes from the evidence itself, how much comes from its organization, and how cheaply can that organization be recovered without questions or labels at test time?

**In plain language**

If someone shuffled the labels on a filing cabinet, could you put it back in order by looking at the contents and still answer questions you had never seen?

## Portable benchmark with stable record IDs

**Changing just the catalog reversed the ranking of two retrievers.** On 120 HotpotQA questions, the learned reader beat BM25 by 26.7 points with intact titles and trailed it by 10.8 points when titles were permuted. The change in relative performance was 37.5 points. A paired bootstrap over questions gives a descriptive 95% interval of 27.5 to 48.3 points. The same change on 120 SQuAD questions was just 2.5 points, with an interval from −2.5 to 7.5.

| All support in top three, % | Intact | Missing | Half shuffled | Shuffled | Successful in every condition |
|---|---:|---:|---:|---:|---:|
| HotpotQA · [BM25](results/catalog_bm25.jsonl) | 48.3 | 42.5 | 40.8 | 40.0 | 38.3 |
| HotpotQA · [linked](results/catalog_linked.jsonl) | 75.0 | 53.3 | 50.8 | 29.2 | 25.8 |
| HotpotQA · [linked with title check](results/catalog_repair.jsonl) | 75.0 | 67.5 | 70.0 | 65.8 | 60.8 |
| SQuAD · BM25 | 82.5 | 82.5 | 81.7 | 80.0 | 79.2 |
| SQuAD · linked | 85.0 | 82.5 | 82.5 | 80.0 | 76.7 |
| SQuAD · linked with title check | 87.5 | 85.0 | 85.8 | 84.2 | 83.3 |

The last column counts the same questions across four directories. For HotpotQA, 73 questions passed all four with the check, versus 31 without it and 46 with BM25. Relative to BM25, the checked reader gained 32 and lost five on this outcome. The pilot uses a single permutation per severity on the second corpus. The observations are correlated and the intervals condition on these records, questions, titles and policies. This is a development finding. Multiple corruption seeds, realistic same-topic swaps, independent corpora and stronger baselines are required to assess generality.

The [benchmark](catalog_bench.py) separates an invariant file of 31,054 bodies from title sidecars. It preserves duplicate bodies and scores stable record IDs. The clean source had 4,194,330 Gemma tokens including labels and separators. The earlier title study below used body matches. The stable-ID pilot reuses the same second cohort and is not an independent replication of that study.

### Run or submit another retriever

~~~sh
python catalog_bench.py build runs/catalog_v1
python catalog_bench.py bm25 runs/catalog_v1 runs/bm25.jsonl
python catalog_bench.py linked runs/catalog_v1 runs/linked.jsonl
python catalog_bench.py repair runs/catalog_v1 runs/repair.jsonl
python catalog_bench.py score runs/catalog_v1 runs/repair.jsonl
python catalog_stats.py runs/catalog_v1
~~~

Building the collection requires the main project setup. Once built, scoring and the SQLite FTS5 baseline use only the Python standard library. The stats command compares the three archived submissions. The manifest checks file integrity. To evaluate a new system, build each index separately from records.jsonl and only that condition's title file. Reveal questions.jsonl after sealing the index. Keep judge/keys.jsonl outside the retriever. Enforce this separation in the runner when testing third-party code. The local scorer is not a secure sandbox.

Submit JSONL with exactly one row for every question and condition, 960 rows total. Use the qid from questions.jsonl, condition from clean, missing, half or shuffled, and hits as an ordered list of zero to three distinct integer record IDs. The scorer rejects duplicate query-condition rows, unknown IDs, missing rows and over-budget lists. This is a retrieval test. There is no answer parser or generator in the metric.

## An experiment that changes the organization

| All gold passages in top three | Intact | Missing | Shuffled | Leading capitals | Learned repair |
|---|---:|---:|---:|---:|---:|
| SQuAD, 1,000 questions | 85.4% | 85.4% | 83.4% | 85.0% | 85.4% |
| HotpotQA, 1,000 questions | 79.0% | 50.9% | 27.0% | **63.1%** | 59.4% |

For multi-hop questions, wrong labels cost another 23.9 points beyond simply losing the labels. Only 258 questions succeeded in all four of the intact, missing, shuffled and learned-repair conditions. The learned repair gained 107 and lost 22 cases versus missing labels. The capitalized prefix beat the learned classifier by 101 paired wins to 64 losses. This is a negative result for learned repair. The first intervention to try is a cheap consistency check on the catalog.

This pilot uses the same 2,000 questions, paragraph bodies, corpus order, model weights and top-three passage budget in five conditions. The original corpus is 4,194,386 tokens. Manipulated collections have different lengths. The outcome is whether the retrieved records contain every required support body before clipping. A reader can still answer incorrectly with complete support.

1. **Intact** uses the original article titles and bodies.
2. **Missing** removes every title. This can remove information directly, so the effect cannot be attributed solely to indexing.
3. **Shuffled** keeps the same set of titles and bodies and randomly permutes the association between them. This is a negative control for binding, with a known risk of introducing false statements.
4. **Leading capitals** uses no original titles, copying the consecutive capitalized words at the start of each paragraph as an inexpensive label.
5. **Learned repair** also sees only the body. A small classifier chooses whether an opening phrase could serve as a title. The candidates are the first one through ten words. If no logit is positive the record stays unlabeled. All labels are copied from the body. The classifier never receives a question.

The [catalog classifier](catalog.py) was fitted to 264,874 candidate boundaries in training passages, including 10,484 positives. It uses capitalization, punctuation and token lengths. Its serialized weights are 8,850 bytes. No evaluation titles are passed to the repair model. The title predictor and relevance models share some training documents. This is a retrieval diagnostic on a known collection, with no independent benchmark or novelty claim.

Records in this collection occasionally share a body. The missing-title store deduplicates four records. In the intact run grading uses the full title and body. In altered collections it uses the body to preserve identity across transformations. The comparison is sensitive to those duplicate bodies. The study uses public English encyclopedia-style passages. It cannot tell us how private enterprise records or spontaneous conversations behave.

## Checking titles before trusting them

On the second 4,194,330-token collection we [tested](results/mixed_catalog.jsonl) 240 different questions after seeing the first pilot. The first-line title is kept if the body contains at least one of its words of four or more characters. Otherwise the system falls back to a capitalized opening phrase. This is a simple organizational heuristic. It has no access to the question. It can discard a valid title, especially a short name or an alias.

| Gold support hits out of 120 | Clean | Half the titles permuted | All titles permuted |
|---|---:|---:|---:|
| SQuAD, trust | 102 | 99 | 96 |
| SQuAD, check | 105 | 103 | 101 |
| HotpotQA, trust | 90 | 61 | 35 |
| HotpotQA, check | 90 | 84 | 79 |

The same random ordering selects a nested subset, then rotates its titles. This preserves the title multiset. Repeated titles mean not every rotated record necessarily changes text. In the half-corrupted condition the check won 26 and lost three HotpotQA cases. No HotpotQA decisions changed in the clean condition. This does not establish robustness to convincing false labels from a similar topic. In particular, a false title sharing a long word with the body passes this test.

Use `python mixed_catalog.py` to inspect the matched records. The CLI option `--check-titles` is for records whose first line is genuinely a title. It may discard that line. The test measured retrieval only, so there is no end-to-end generation claim for repaired titles.

## Rebuilding an orphaned catalog

The [record linkage experiment](relink.py) sees only the shuffled multiset of titles and the bodies. It searches opening phrases of up to ten words, prefers exact leading matches and optionally backs off from a parenthetical qualifier. A greedy matching pass can cap the use of a title by the number of copies available. Unmatched records get the capitalized prefix. No original alignment or query enters this step.

On the [second collection](results/relink_second.jsonl), enforcing capacity correctly reattached 21,911 of 22,503 assigned titles out of 31,054 records. Matching took 3.48 seconds on the local CPU before indexing. HotpotQA all-support retrieval was 81/120 with capacity, 76/120 without capacity and 79/120 for the local consistency check on a permuted directory. Against that check there were eight gains and six losses. On the [first collection](results/relink_first.jsonl), capacity reached 67.4% versus 68.7% without capacity and 63.1% for a capitalized prefix alone. The more constrained linker did not consistently improve retrieval. Optimizing directory accuracy alone can miss the records people actually need.

Use `python relink.py` to reproduce the summary. This test returns to the pilot's body-based metric. Titles can be legitimate aliases or repeated across multiple paragraphs. The method relies on distinctive article openings, uses additional host memory during matching and is not a general assignment solver.

## Ideas from other fields

| Evidence or design principle | Consequence for experiments |
|---|---|
| [Tulving and Thomson on encoding specificity](https://doi.org/10.1037/h0020071) relate recall to the match between cues and encoding conditions. | Cross the presence of an indexing label with whether the question uses the label, a paraphrase or a previous name. Test the interaction. |
| [Watkins and Watkins on cue overload](https://doi.org/10.1037/0278-7393.1.4.442) examine how competing associations affect recall. | Hold document count constant and vary how many records share a plausible label. Compare with equally frequent irrelevant distractors. |
| [Wegner, Erber and Raymond on transactive memory](https://pubmed.ncbi.nlm.nih.gov/1774630/) study how people divide knowledge across partners. | Test whether keeping track of who knows what is cheaper than duplicating facts. Replace a source, then measure whether the system notices that its directory is stale. |
| [Library of Congress MARC authority records](https://www.loc.gov/marc/authority/ad400.html) associate alternate forms of a name with an authorized heading. | Retain aliases and source IDs separately from the passages. The current pilot only learns an opening label. A true authority file would also disambiguate homonyms and renames. |
| [Temporal databases](https://www2.cs.arizona.edu/~rts/pubs/ISJune96.pdf) distinguish when a fact applies from when it is recorded. | Ask two distinct questions about the same event, one about what was true then and one about what the system could have known then. Backdated corrections must not leak into earlier knowledge snapshots. |
| [Reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) combines rankings without requiring calibrated scores. | Compare a separate directory and body index with score fusion and a learned router under the same total storage and read budget. |
| [Fellegi and Sunter](https://doi.org/10.1080/01621459.1969.10501049) study record linkage. [Entity resolution research](https://arxiv.org/abs/2112.14030) tests matching algorithms between collections. | Treat displaced titles as a separate collection and measure whether global limits on title assignments improve on independent local matches. |

These are hypotheses drawn from prior work. The pilot tests title interventions and record linkage only. It does not establish a cognitive mechanism.

## Why another benchmark would need more evidence

[LongMemEval](https://arxiv.org/abs/2410.10813) already measures updates, temporal reasoning and abstention. [STALE](https://arxiv.org/abs/2605.06527) tests implicit invalidation. [MemTrace](https://arxiv.org/abs/2606.17328) groups probes by fact. [Restore-counterfactual evaluation](https://arxiv.org/abs/2609.08279) tests what comes back when gold evidence is reinstated. Simply making a longer context or adding a conflict category would duplicate existing work.

[RAGStress](https://arxiv.org/abs/2610.04691) already studies knowledge-base corruption, including factual changes, typos, relevance poisoning and contradictions. A testable extension is to estimate the **effect of changing the directory while preserving the evidence**, with a measured price for rebuilding it. A stronger dataset would store evidence and metadata separately. Its evaluator would map stable record IDs to support qualifications, including whether multiple sets of records suffice.

- Start with public revision histories and dated corrections. Keep versioned, redistributable snapshots, licenses, split manifests and adjudicated sources. Have independent annotators write questions after the snapshots are sealed. Reserve entire entities, organizations and time periods for hidden tests.
- Create counterfactual copies with identical text bytes, order and token budget. Change only a sidecar directory. Randomize reliable aliases, high-fanout aliases, missing links and false links. Include controls where directory entries are valid but unhelpful. Make the reader see identical passages whenever the retriever chooses the same IDs.
- Require answers with evidence IDs, timestamps and a calibrated option to abstain. Include cases where two valid answers conflict. Keep the original score and a separately adjudicated score. An answer that happens to repeat a gold string should not automatically pass.
- Report the fraction of facts answered correctly in every condition, the change in all-support retrieval, the fraction of lost answers recovered by repair, and the added bytes, CPU work, GPU time and I/O per recovered answer. Measure host build peaks, retained memory and retrieval time separately. Vary queries per ingest and updates per query.
- Compare BM25, strong dense and late-interaction retrieval, graph retrieval, a body-only model, a title-only model, a full-context reader where feasible, and optimized sparse attention. Use matched hardware and equal budgets. Bootstrap at source or fact level and publish failed trials.

The interesting result would be a repeatable change in which system wins as indexing cues, update rates and query budgets change. If the advantage disappears outside encyclopedia articles, or an inexpensive label heuristic matches the learned repair, the broader claim fails.

## Reproduction

After the [main setup](CASCADE.md#reproduction), run the following from the repository root. Existing reports are read without overwriting them. To regenerate the raw rows in a fresh checkout, redirect the result paths to an empty output directory or set the archived result files aside first.

~~~sh
python page_scale.py results/page_scale.jsonl
python untitled_trial.py
python organization_trial.py
~~~

To rebuild the catalog model, install XGBoost 3.2.0 and run `python catalog.py`. Use `python untitled_trial.py --run` and `python organization_trial.py --run` to regenerate comparisons. The [intact](results/page_scale.jsonl), [missing](results/untitled.jsonl), [shuffled and repaired](results/organization.jsonl) and [leading capitals](results/lead.jsonl) observations join on question digests.
