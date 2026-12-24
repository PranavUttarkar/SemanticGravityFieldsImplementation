# Organizing memory for questions we have not seen yet

**Primary research question**

How should a system organize a long stream before it knows the questions, so it can recover all necessary evidence under fixed memory and compute budgets, even when indexing cues change or disappear?

**In plain language**

If you could read a library once, what would you keep and how would you file it so you could answer a surprise question cheaply, even if someone removed the labels?

### Three current approaches

- **Keep the model’s attention history.** Full KV stores it all. [Quest](https://arxiv.org/abs/2406.10774) reads selected pages, while [StreamingLLM](https://arxiv.org/abs/2309.17453) keeps anchors and recent tokens.
- **Learn or compress a memory state.** [Titans](https://arxiv.org/abs/2501.00663) learns at inference. [SGF](https://arxiv.org/abs/2612.17084) combines a bounded field with disk recall.
- **Build an external catalog.** Lexical search, linked passages and systems such as [HippoRAG](https://arxiv.org/abs/2405.14831) organize evidence outside the language model. A short context holds the selected material.

### Current evidence

The [MuSiQue experiment](MUSIQUE.md) uses a 4,194,292-token collection and 400 development questions. At a six-passage budget, adding ingest-time passage links to a learned reranker raised complete support from 87 to 101 questions. The explored candidate pools contained complete support for 223 questions, including just 12 of 70 four-hop questions. The next bottleneck is finding evidence across more hops within a fixed search budget.

[Reader-aware memory delivery](UTILITY.md) measures both helpful and harmful context on four readers. The trained utility model struggled to transfer, and a raw retrieval score gate achieved higher accuracy at the same delivery budget. [The four-million-token readout study](READOUT.md) compares span extraction and language generation on the same evidence and audits the remaining answer failures.

[Can a recommender follow a changing fact?](WORLDS.md) A one-message policy calibrated on invented histories recovered the updated evidence on 40 of 70 questions versus 20 for BM25. It lost 11 hits on 64 stable questions. Across five separate document retrieval tests, a compressed fixed-weight index used 33–37% fewer counted bytes than compiled BM25S with a common text store. Synthetic scoring did not consistently beat the fixed weights.

[Can synthetic practice teach a tiny model to find the second passage?](BINDING.md) A 1,121-parameter ranker trained on synthetic links recovered all evidence in its top three results for 97 of 131 additional HotpotQA questions after indexing 4.19M tokens. BM25 recovered 48 and supervised trees recovered 94. The difference from the trees was inconclusive, and the tiny ranker lost on SQuAD. This measures passage retrieval before generation.

The [active memory study](ACTIVE.md) asks whether an inspection that corrects one record should also change future filing rules. In a simulated drifting catalog, separating immediate corrections from longer-term updates raised decision accuracy from 90.73% to 95.52% on the same 512 checks. A local consistency rule reached 97.41%. This is an experiment in memory maintenance, independent of language generation.

Our [learned reader](CASCADE.md) averaged **92.74% across 130 fresh nominal 4M RULER prompts**. Strict answer matching scored 80%. In a separate 4,194,386-token QA test it reached **52/80** versus **11/80** for a local streaming cache, taking 61 versus 1,963 seconds including setup. The reader uses a short KV cache and a growing external index. It did not win every memory or latency measure.

In the [catalog benchmark](ORGANIZATION.md), changing only the title assignments reversed which retriever won. On 120 multi-hop questions the linked reader beat BM25 by 26.7 points with clean titles and trailed by 10.8 points with shuffled titles. Checking titles against the text raised the number of questions solved under all four conditions from **31 to 73**, versus 46 for BM25. This measures recovery of every supporting record. Neither the benchmark nor the architecture has an established state-of-the-art claim.

On a second 4M collection, the [240-question comparison](CASCADE.md#matched-prompt-follow-up) found **47.5% normalized exact match versus 36.25% for BM25**, with 54% less index space and 22% less elapsed time for setup and all questions. Both arms used the same three cached examples. The largest gain was on multi-hop questions.

Use `python ask_memory.py your-file.txt --policy examples --limit 64` for that QA recipe, `--policy cascade` for the two-seed reader or `--policy budget` to limit evidence by confidence. These policies read paragraph collections incrementally from UTF-8 files. Use blank lines between records and optional titles on their own line. For a collection with unreliable first-line titles, `--check-titles` enables the experimental consistency check described in the organization study. See [setup and reproduction](CASCADE.md#reproduction).

## Original SGF reconstruction

This repository tests a PyTorch reconstruction of [Fixed Memory, Long Context](https://arxiv.org/abs/2612.17084) using Gemma 4 E2B IT. The original implementation is unpublished. Each 8K sweep uses 65 hash-matched prompts, five per task. The comparison uses the [author's archived SGF scores](https://www.semgrav.ai/research/fixed-memory-long-context).

## Earlier 4M GPU experiments

The [unified reader](UNIFIED.md) scored **83.87% on a new 65-prompt holdout** at nominal 4M length, below the 90% target. It scored 90.33% on 40 hash-matched development inputs and 92.13% including 25 local variants. The learned reader uses external text retrieval and a short KV cache. The complete 65-prompt SGF comparison remains open.

### Ask questions about your own file

After installing the requirements and running `python setup_data.py`, start `python ask_memory.py your-file.txt`. Enter one question per line after setup. Each response includes retrieved tokens, cache bytes and latency. The document index lasts for the session. Each question is independent. The default reader loads the MiniLM ranker on its first large prose query. Use `--policy fast` for title search without this model. Use UTF-8 plain text with paragraph breaks. Use trusted documents, since the source is included in the language model prompt. Very long lines and repeated paragraphs can lose information during compression.

For a collection of short records with a title on the first line and a blank line between records, try `--policy edge` or compare with `--policy bm25`. Both use up to three passages of 180 tokens each. Edge supports up to 65,536 records per index. Its disk accounting includes the small resident length array. The CLI reports bytes for this combined index. It does not measure total process memory.

For prose with repeated subject terms try `--policy coverage`. This experimental setting keeps a larger directory. Only passage coverage has been evaluated for this option.

## Earlier 4M experiments

[Read the paired results and limitations](FRONTIER.md). Adaptive retrieval scored 80.50% versus the archived 72.08% on 40 identical prompts. The field added no score gain. Five essay families remain unmatched. A separate compressed index saved 68% of storage against a matched SQLite control with similar query latency.

## Million-token experiments

See [the 1M, 2M and 4M study](MILLION.md) for hash-matched RULER results, separate essay variants, disk retrieval, actual llama.cpp buffer sizes and sparse-KV comparisons. The long runs test prefill reduction using retrieval. The field ablations below test a separate mechanism.

## Shortcut-free comparison, 8K RULER

**Best measured speed and quality tradeoff for mixed tasks** was simple text retrieval, with 85.03% versus 87.18% for full KV, using 82% fewer retained cache bytes and 56% less total inference time. The sharper SGF reconstruction reached 83.64% against the archived 83.44%. We found no reliable overall advantage from the wells. [Full experiment report](PRACTICAL.md) · [Rescored data](results/practical.json)

These runs excluded explicit counting, assignment solving, title and identifier rules. Each used the same 65 hash-verified prompts and Kaggle T4 FP16 inference. Times sum all 65 cases, including varying generation lengths. MB means average pre-answer retained layer tensors and excludes weights, workspaces and document indexes.

| Method | Score | MB | Seconds |
|---|---:|---:|---:|
| Full KV | 87.18% | 54.01 | 461.87 |
| Retrieved text with matched recent window | 85.03% | 9.78 | 203.58 |
| 768-token source intervals | 84.87% | 11.30 | 200.49 |
| 1,536-token source intervals | 80.51% | 16.03 | 202.30 |
| First field, 384 wells | 83.31% | 12.15 | 457.05 |
| Same replay, zero wells | 83.26% | 9.77 | 424.37 |
| Refined field, 384 wells | 83.64% | 12.13 | 481.28 |
| Refined replay, zero wells | 83.26% | 9.75 | 421.25 |
| Reusable sampled prefix | 79.95% | 10.28 | 196.87 |
| Cached 320-token tail | 78.82% | 8.46 | 180.96 |
| Cached tail with distributed selection | 78.82% | 8.46 | 181.34 |

For repeated lookups in a long document, a cached tail plus four time-distributed passages is promising. At 64K it solved 12/12 synthetic ledger cases versus 8/12 with recency ties under the same four-record limit. The general task mix above shows the limits of this specialization. The broad cached-tail diversification sweep used a twelve-record cap.

After installing the dependencies and model below, try independent questions against one local file. The default uses the matched recent window. Add --benchmark-prompt to use the archived system message. Answers are not carried into later questions.

```sh
python ask.py notes.txt
python ask.py notes.txt --method tail --spread --spread-limit 4
```

## Earlier 4K experiments including structured shortcuts

| 4K run | Score | Difference from archive | Evidence |
|---|---:|---:|---|
| Original fixed chunks | 77.69% | −13.67 pp | [Report](results/analysis-4k.json) |
| Token-aligned sentences | 76.92% | −14.44 pp | [Report](results/analysis-aligned.json) |
| Linked replay | 87.31% | −4.05 pp | [Report](results/analysis-linked.json) |
| Hybrid with symbolic aliases | **95.31%** | +3.95 pp | [Report](results/analysis-hybrid.json) |
| Archived SGF | 91.36% | — | [Reference audit](results/reference.txt) |

**Interpretation.** Linked replay recovered 70% of the initial deficit. The hybrid crossed the target by resolving explicit assignment chains outside the transformer and restoring larger chunks for document QA. Its score improved on 18 prompts, tied on 47 and dropped on none relative to the initial run. The 95% paired bootstrap interval for the hybrid difference from the archive spans −0.51 to +8.15 points. This is an exploratory comparison on the development set. It cannot establish superiority or equivalence.

## What made the difference

The model often retrieved the right records and used only one. Prefilling those records together lets their hidden states depend on one another before their global key/value tensors are inserted. On ten multi-answer cases with the same record tokens, joint replay scored 100% and independent replay in document order scored 42.5%. One joint answer included an extra number. In a separate test with changed values and spaces in the keys, joint replay achieved 90% with wells and 100% without them. These cases give strong evidence for replay and limited evidence for the compressed field itself.

[Experiments and failure cases](EXPERIMENTS.md) · [Architecture, prior work and validation plan](RESEARCH.md) · [Kaggle, Slurm and local instructions](RUNNING.md) · [Raw predictions](results)

## Verify the reported comparisons without a GPU

Run in the repository root with Python 3.11–3.13 and curl. This path downloads the checksum-pinned reference archive only.

```sh
python -m pip install numpy
python setup_data.py --reference-only
python verify_results.py
```

## Generate new answers

Allow at least 12 GB for downloads. Install a compatible PyTorch build, Git, curl and SQLite with FTS5. Use fresh result paths for changed configurations.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python setup_data.py --qa --essays
python sweep.py --arm linked --output runs/linked.jsonl
python sweep.py --arm hybrid --output runs/hybrid.jsonl
python analysis_report.py runs/hybrid.jsonl --arm hybrid
```

The original sweep arm named sgf uses independent aligned replay. The performance table uses explicit variants pinned in the [experiment ledger](EXPERIMENTS.md). The harness checks generated inputs and labels before inference. Model weights, datasets and scratch databases are excluded from Git.

## Limits

* These experiments used FP16 on T4. The paper uses llama.cpp Q8_0. Merge costs, retrieval gates, position handling and memory accounting differ. The implementation includes a frequency table, structured retrieval and an optional symbolic resolver.
* At 8K only selected tasks have GPU predictions. Hybrid multi-hop QA fell to 20%. There is no complete independent 8K–4M curve or end-to-end deep4y evaluation.
* The [4M stress test](results/stress.jsonl) streams synthetic tensors through one head. The benchmark runner materializes input tokens. Sampled retained KV bytes exclude weights, scratch prefill, allocator overhead, tokenization and disk. No end-to-end 19 MB claim is made.
