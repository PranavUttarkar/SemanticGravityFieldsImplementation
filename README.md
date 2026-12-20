# Semantic Gravity Fields · independent reconstruction

This repository tests a PyTorch reconstruction of [Fixed Memory, Long Context](https://arxiv.org/abs/2612.17084) using Gemma 4 E2B IT. The original implementation is unpublished. Each score below uses one complete Kaggle T4 run over the same 65 hash-matched 4K RULER prompts, five per task. The comparison uses the [author's archived SGF scores](https://www.semgrav.ai/research/fixed-memory-long-context).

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

The default arm named sgf uses independent aligned replay. The performance table uses explicit variants pinned in the [experiment ledger](EXPERIMENTS.md). The harness checks generated inputs and labels before inference. Model weights, datasets and scratch databases are excluded from Git.

## Limits

* These experiments used FP16 on T4. The paper uses llama.cpp Q8_0. Merge costs, retrieval gates, position handling and memory accounting differ. The implementation includes a frequency table, structured retrieval and an optional symbolic resolver.
* At 8K only selected tasks have GPU predictions. Hybrid multi-hop QA fell to 20%. There is no complete independent 8K–4M curve or end-to-end deep4y evaluation.
* The [4M stress test](results/stress.jsonl) streams synthetic tensors through one head. The benchmark runner materializes input tokens. Sampled retained KV bytes exclude weights, scratch prefill, allocator overhead, tokenization and disk. No end-to-end 19 MB claim is made.
