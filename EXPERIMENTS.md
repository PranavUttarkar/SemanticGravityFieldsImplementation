# Where the missing points went

## Starting point

The [first complete 4K run](results/kaggle-4k.jsonl) is pinned to e0a25b2. Relative to the archived SGF rows, multi-value and multi-query accounted for **8.08 points** of the 13.67-point deficit. The UUID single-key task and first multi-key task together contributed another 4.62 points. Other tasks have mixed signs, including a 1.69-point advantage from common-word extraction. This decomposition uses equal task weights. It motivated fixing replay before spending time on a more complex merge penalty.

The benchmark is small. One single-key miss changes a 65-case aggregate by 1.54 points. Report the original run, each intervention and the revised run separately. Comparisons after choosing variants on 4K are exploratory. Even the longer RULER sets can reuse keys and templates.

## Competing explanations

**Missing evidence.** The original store split long lines near 192 characters. This can separate a key from its value. In the first 4K sweep only 30% of target numbers on multi-value and 45% on multi-query appeared inside the replayed text. The local exact window contained another 10% on each. The [sentence test](results/sentence.csv) recovered 80% in replay on both, but their generated scores rose only from 45 to 50. Single UUID performance rose from 60 to 100 while multi-key 1 fell from 80 to 40. More evidence can include more distractors.

**Misplaced evidence.** Separately tokenizing each sentence shifts positions because leading and trailing whitespace changes token boundaries. A value near token 3499 was excluded based on the unit's estimated end at 3669, beyond a cutoff of 3584. Commit fd2188e maps character boundaries using the original tokenizer offsets and checks whether the start of the unit has fallen outside the window. It also splits before Markdown headings. These two changes are bundled. The [4K](results/coverage-4k.jsonl) and [8K](results/coverage-8k.jsonl) diagnostics measure the union of replay and exact-window substring coverage, which rose to 100% on the two multi-answer tasks at both lengths. A substring in the window can still be overlooked, evicted during decoding or lack its key.

**Poor use of available evidence.** Relevance order, position, cross-record attention and distractors can all matter. [Lost in the Middle](https://arxiv.org/abs/2307.03172) motivates varying position. [CacheBlend](https://arxiv.org/abs/2405.16444) studies the missing context between cached segments. Across the nine fully correct multi-answer examples in the archived 4K SGF results, all returned values in document order. That observation is compatible with chronological replay, or with the model learning order from another source. It does not establish the hidden algorithm.

In paired.py, each prompt gets one body prefill. Each treatment starts from cloned tensors and the same token-budgeted shortlist. No label is available to the intervention. All four treatments feed the identical chat tail and use greedy decoding capped at 128 tokens.

| Arm | Intervention | Useful comparison |
|---|---|---|
| rank | Independent rehydration in BM25 order | Reference |
| order | Same records and their prefixes in document order | Is sorting sufficient? |
| joint | Rebuild the selected token sequences together behind the first preceding span | Can records contextualize each other? |
| boost | Use order and add log(2) to replay logits | Does increased attention alone suffice? |

The joint arm changes both cross-record context and the original left contexts. The later shared-prefix control below tests the prefix explanation. The method keeps only the selected records' KV in global layers. The full prompt is unchanged. The later linked arm first filters candidates to intact hyphenated identifiers when present, keeps the union of requested identifiers, then runs joint prefill in document order. Other queries retain independent aligned replay. It uses neither task names nor reference strings to choose that policy. Its advantage could be specific to synthetic key formatting.

**Scoring artifacts.** RULER gives fractional credit for target substrings. A model can mention every correct value and invent another one. The CPU joint trial on multi-value index 1 did exactly this. compare.py reports exact sets of seven-digit values as a secondary check, normalizing thousands separators. It cannot detect reassigned keys, malformed shorter numbers or incorrect statements outside those strings.

## Evidence ledger

| Revision | Data | Artifact |
|---|---|---|
| f10d2b4 | CPU 4K number, 4K UUID and 8K number pilot runs | [CPU predictions](results/cpu.jsonl), first seven rows. The first four use a 40-token cap. |
| 9fc3470 | T4 single-number controls and UUID scores before the worker failed on the Git LFS word list | [30 control scores](results/kaggle-controls.csv) |
| e0a25b2 | Initial complete T4 run, all 65 prompts | [Paired analysis against the archive](results/analysis-4k.json) |
| 6919b7a | Four sentence-boundary tasks on T4 | [20 scores](results/sentence.csv) |
| fd2188e | Original document positions plus additional punctuation boundaries | [4K coverage](results/coverage-4k.jsonl) |
| e072b69 | Cloned-cache control experiment | [CPU example](results/paired-cpu.jsonl) |
| d3de37a | Identifier filtering and joint replay | Run with --arm linked |

The other CPU rows cover variable tracking, frequent words, SQuAD and a 16K single needle. The standalone [grouped trial](results/grouped.jsonl) uses a newline-joined variant for assignment chains. It differs from the paired joint arm, which concatenates original token IDs. No CPU results are substituted into the GPU aggregate.

## Results and interpretation

The [paired GPU outputs](results/paired-gpu.jsonl) and [shared-prefix control](results/shared.jsonl) use the same ten 4K cases. The first four arms cloned the same body state. The shared-prefix run repeated inference in a separate process. The [audit](results/replay.json) checks hashes, rescoring, offsets, token counts and explicit key-value bindings.

| Replay | Multi-value | Multi-query | Exact number sets out of 10 |
|---|---:|---:|---:|
| Relevance | 45% | 55% | 1 |
| Document order | 45% | 40% | 0 |
| Double attention | 45% | 65% | 2 |
| Independent with common prefix | 40% | 40% | 0 |
| Joint | 100% | 100% | 9 |

Joint improved all ten over document order, by 57.5 points on average. Sharing the prefix alone failed to reproduce this. Joint prefill also changes positions inside the scratch pass. A block-diagonal attention control with matched positions could separate that effect from cross-record attention. All five joint multi-query answers bound the four numbers to the correct identifiers. The linked policy filtered the shortlist and lost one value on index 2. Its replay shrank from 96 tokens to 69 on this prompt. An extra number on multi-value index 1 received no penalty. Linked had 8/10 exact sets at 4K and 9/10 at 8K.

**Why the hybrid crossed the target.** The [linked run](results/change.json) gained 9.615 points over the original, with a descriptive paired interval of +4.231 to +15.385. Two multi-hop QA answers regressed. The [article-link trial](results/titles.jsonl) improved QA 2 from 40% to 60%. It retrieved the right biography but sometimes returned another office held by the subject or an incomplete location. This diagnostic reads full documents in RAM and was excluded from the hybrid.

The [hybrid](results/hybrid.jsonl) uses the original fixed-width chunking and its approximate position accounting for numbered documents. QA 2 returned to 80%, adding 3.08 aggregate points over linked. For simple assignment chains the store propagates the numeric value along at most eight directed edges and replays equivalent direct assignments. It assumes immutable bindings and can also include material from the recent window. It does not support reassignment semantics. Variable tracking rose from 28% to 92%, adding 4.92 points. The [overall improvement](results/change-hybrid.json) was 17.615 points, with a paired interval of +13.077 to +22.538. No task name or ground truth selects this policy, but its rules explicitly exploit how these inputs are structured. Frequency summaries also help both word-count tasks.

As a sensitivity check, restricting comparison to the ten tasks outside variable tracking and the two word-count tasks gives 97.5% for the hybrid and 99.5% for the archive. This post hoc subset highlights how much the overall score depends on structured operations. It is excluded from the headline score.

**Longer prompts.** These are two separate subsets with different policies. Every cell uses five cases. No full-length mean is inferred.

| 8K task | Policy | Observed | Archive |
|---|---|---:|---:|
| Multi-value | [Linked](results/transfer.jsonl) | 100% | 90% |
| Multi-query | Linked | 95% | 100% |
| Variable tracking | [Hybrid](results/probe.jsonl) | 100% | 48% |
| QA 1 | Hybrid | 80% | 60% |
| QA 2 | Hybrid | 20% | 40% |

## Does the method depend on the key format?

[challenge.py](challenge.py) replaces every embedded seven-digit target using a deterministic prompt-derived seed. A second edit replaces identifier hyphens with spaces in the question and document. The base ten prompts and insertion locations remain familiar. These [40 answers](results/challenge.jsonl) are outside the official evaluation.

| Policy and input | Recall | Exact sets |
|---|---:|---:|
| Linked, new values | 100% | 10/10 |
| Linked, new values and spaces | 47.5% | 2/10 |
| Always joint on spaced keys | 90% | 9/10 |
| Always joint on spaced keys, zero wells | 100% | 10/10 |

The hyphen gate is brittle. The intervention also changes tokenization. On the same spaced inputs, forcing joint replay recovered 42.5 points. Disabling wells preserved the recent window, anchor and retrieved KV. This rules out a requirement for wells on these examples. A larger independent test should freeze a separator-independent policy, match positions and evaluate paraphrases, decoys, absence and corrections alongside plain retrieval. Measure both exact bindings and unsupported answers. The separate 8K QA failures make multi-hop evidence selection a priority.

## Kaggle run provenance

| Notebook version ID | Code | Data |
|---|---|---|
| 385350311 | e0a25b2 | [Initial 4K](results/kaggle-4k.jsonl) |
| 385355641 | 6919b7a | Sentence pilot, scores only |
| 385356917 | fd2188e | [Aligned 4K](results/aligned.jsonl) |
| 385357890 | e072b69 | Four paired conditions |
| 385359877 | d3de37a | [Linked 4K](results/linked.jsonl) and 8K transfer |
| 385362529 | aab0c81 | Prefix and article controls |
| 385364516 | 4fe9ce9 | Hybrid 4K and 8K probe |
| 385365274 | b9285b9 | Counterfactuals |

The prediction files are public here. The Kaggle notebook is private. Analyses resample five paired rows with replacement within each task 10,000 times using seed 42. The intervals condition on these tasks and do not adjust for adaptive experimentation.
