# Can a side model predict when a retrieved passage will improve an answer?

The fitted side model predicted whether to deliver one retrieved passage. Under the same 50% delivery budget it lost to prioritizing the highest BM25 scores. We retained the simpler baseline and measured the ceiling on trimming evidence at four million tokens. See [the 4M follow-up](READOUT.md).

## Real examples of helpful and harmful memory

For every question we ran a frozen reader twice. We gave it the same options in the same order, with and without one retrieved passage. The intervention is adding that passage to the prompt. A win changes a wrong choice to the correct choice. A loss changes a correct choice to a wrong choice. The resulting paired measurements let us evaluate the same question under different delivery policies without attributing easier queries to a better policy.

On 1,200 [SciQ](https://huggingface.co/datasets/allenai/sciq) training questions with FLAN-T5 Small, context fixed 255 answers, broke 98 and preserved correctness on the remaining 847. Even when the original support document ranked first, context broke 38 answers. This includes any effects of cutting a document into excerpts and changes to the prompt. It does not isolate factual contradictions.

We fitted a small ridge regression to an equal mixture of the change in binary correctness and the change in normalized correct-option probability. The [saved policy](weights/utility.json) has 20 coefficients plus an intercept and feature scaling. It sees only features available before reader inference, including query coverage, how retrieval scores differ and how distinctly the text matches the options. Neither answers, post-inference confidence, reader identity nor source-document membership are deployment inputs. A separate baseline uses the same features to predict retrieval of the original support. The learned score cutoff of 0.05 is a heuristic. Batch comparisons also allocate exactly 50% or 75% of questions per domain by score. This requires access to the unlabeled batch. It does not enforce equal token counts. Random at 50% is the exact expectation of a uniform allocation.

### What counts as transfer

We held out three collections from the science fit. [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) is a related science dataset, [RACE](https://huggingface.co/datasets/ehovy/race) covers exam reading and [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) uses biomedical abstracts. Each contributes 256 unique questions and distinct source texts. Reader pretraining exposure is unknown. Biomedical questions here are a research evaluation with fixed choices. We use only the context sentences as memory and exclude the long answer.

We built a separate SQLite FTS5 bank per dataset before evaluating the questions. A fixed hash retains about 65% of unique support documents to simulate incomplete memory. The questions and choices are real. The missing-document pattern is simulated. We search with question and choices, then take a 520-character window selected by word overlap if needed. This tests whether to show an already retrieved memory. The policy still pays for lookup. It does not replace the reader's KV cache. We did not run the official task protocols or measure 4M accuracy here.

The FLAN readers use quantized ONNX and choose among the first-token logits for answer letters. Qwen uses one grammar-constrained letter via llama.cpp. Options are shuffled deterministically per question. Both arms start fresh. Multiple-choice accuracy here is distinct from answer F1 or evidence recall. The method can be sensitive to letter preferences and changes in formatting. All readers see the same candidate text. [Audit code](utility_policy.py) checks hashes and numerical features across readers and verifies question and support separation from training.

## Matched transfer results

Accuracy is averaged over 768 questions per reader, with identical question sets. We rounded percentages after pooling. Input token counts are averaged over the three tokenizers and readers. Two readers share a tokenizer.

| Policy | Small correct | Base correct | Qwen 0.5B correct | Accuracy | Mean reader input tokens |
|---|---:|---:|---:|---:|---:|
| Never deliver | 221 | 297 | 379 | 38.93% | 51.29 |
| Always deliver | 241 | 307 | 374 | 40.02% | 137.24 |
| Learned online cutoff | 227 | 310 | 371 | 39.41% | 99.17 |
| BM25 top half | 235 | 317 | 387 | 40.76% | 93.94 |
| Relative score gap top half | 237 | 309 | 378 | 40.10% | 93.97 |
| Predicted relevance top half | 235 | 303 | 386 | 40.10% | 93.84 |
| Predicted utility top half | 226 | 302 | 372 | 39.06% | 93.94 |
| Predicted utility top 75% | 236 | 301 | 371 | 39.41% | 115.37 |

The science-trained utility model lost 1.69 percentage points to the raw BM25 gate (paired 95% interval −2.91 to −0.56) and 0.41 points to random (−1.54 to +0.74). The raw score gate improved 1.28 points over random (+0.20 to +2.39) and 0.74 points over always delivering (−0.69 to +2.26). Its 31.5% input savings are meaningful in this pilot. Its advantage in accuracy over always delivering is uncertain. No equivalence margin was specified. See [the policy summaries](results/utility_summary.json).

## Does the same memory help different readers?

We correlated the paired change in correctness, taking values −1, 0 or +1, across 768 matched questions. Small versus Base gave 0.022. Small versus Qwen gave 0.006. Base versus Qwen gave 0.118. On 55 questions where context flipped correctness for both FLAN readers, the direction agreed 30 times and disagreed 25 times.

A control rotated choices by one position for Small while holding the text, retrieved passage and semantic answer fixed. Correlation with the original Small outcomes was only 0.010. The passage changed correctness in both versions for 38 questions, with opposing effects on 18. The apparent lack of transfer between readers is therefore confounded by presentation sensitivity. We also repeated the 1,200 training pairs under three additional cyclic rotations, averaged the four targets and refit. This exploratory variation improved 0.43 points over the original (−0.35 to +1.26), still 1.26 points below BM25 (−2.34 to −0.17).

## Fourth reader on Kaggle

Version 49 evaluated Gemma 4 E2B IT on the same 768 question identifiers. Its results were 324 correct without memory, 339 with every memory, 343 under the BM25 half-budget gate and 347 under the utility half-budget gate. We archived the identifiers, correctness, probabilities, input lengths and times in [compact GPU rows](results/utility_gemma_compact.json). The analysis joins those rows to the CPU records by ID and uses their candidate features. The compact export omits the original GPU feature vectors, so this join independently checks question order but cannot verify GPU candidate equality from the archived file.

Pooling four readers, the raw BM25 half-budget rule gave 41.73% accuracy and 94.70 input tokens per question, versus 41.05% and 137.42 with always delivering. The science utility rule reached 40.59%, with 94.73 tokens. Its deficit against BM25 was 1.14 percentage points (paired 95% interval −2.21 to −0.13). Averaging over option rotations improved the utility model by 0.39 points, with an inconclusive interval. The conclusions from the first three readers survived the GPU replication.

## Iterations and a separate dialogue test

We trained a second policy with the other two evaluation collections added to SciQ for each held-out domain, using only Small outcomes. We also tried shrinking a target-specific correction towards that model using the first 64 paired questions on each target, evaluating only the remaining 192. This is exploratory adaptation. It requires labels and two reader calls per calibration example. It cannot be compared to an uncalibrated policy on a different evaluation slice.

The extra source domains shifted accuracy by −0.22 points compared with training on science alone (−1.43 to +1.00). The target correction gained 1.39 points over the uncorrected multi-domain policy on the last 192 items per domain and reader (approximately 0 to +2.84). It was only 0.64 points over random (−0.64 to +1.85). Calibration outcomes are not free. See [paired transfer results](results/utility_transfer.json).

The follow-up protocol in [commit 825ec30](https://github.com/PranavUttarkar/SemanticGravityFieldsImplementation/commit/825ec309615695dada506287dd2969aa816cecb8) was committed before evaluating [DREAM](https://github.com/nlpdata/dream) readers. We trained on binary gains from Small across the four preceding collections, transformed features into within-domain percentiles to reduce distribution shift, and tested on 576 distinct dialogues. We reserved 64 for calibration and compared all policies on the remaining 512. Each reader used 12,325 input tokens to obtain both outcomes on the calibration prefix. The 50% allocation uses the unlabeled batch. The learned regression, raw BM25 score, top-two score gap and relevance baseline all get the same number of deliveries. The frozen policy also uses the prefix in unlabeled percentile computation.

| Policy | Small correct | Base correct | Base input tokens |
|---|---:|---:|---:|
| No memory | 169 | 174 | see rows |
| Always deliver | 186 | 224 | 71,374 |
| Raw BM25 score | 174 | 215 | 45,893 |
| Relative gap between top two scores | 184 | 219 | 43,676 |
| Predicted relevance | 177 | 214 | 44,710 |
| Science utility | 183 | 208 | 46,823 |
| Percentile-aligned utility | 177 | 211 | 44,353 |
| Aligned plus 64 target examples | 176 | 187 | 44,893 |

The score gap saved 38.8% of Base input tokens and lost five correct answers compared with always delivering. We selected this comparison after seeing all policies. Calibration hurt Base here. The revised policy cannot claim an advantage.

We then ran [the gap rule online](utility_online.py) on Base. We set a cutoff from the median relative gap on 64 unlabeled questions and processed each of the remaining 512 independently. We alternated execution order, ran retrieval in both arms and timed through reader choice. This follow-up reused the evaluation questions after selecting the rule, so it is an engineering check. The cutoff delivered 246 passages. Accuracy was 218/512 versus 224/512 (−1.17 points, interval −4.50 to +2.34). Reader inputs fell from 71,374 to 42,837 tokens. Total measured time fell from 35.65 to 24.58 seconds. P95 latency fell from 108.8 to 97.2 ms. These are single-machine CPU measurements excluding indexing and setup.

## Prior work and claim boundary

[LLM-Specific Utility](https://arxiv.org/abs/2510.11358) studies how the evidence that benefits a reader varies across models. [Budget-aware Active RAG](https://arxiv.org/abs/2607.24010) distinguishes ranking from threshold transfer and cost. [Know Before You Fetch](https://arxiv.org/abs/2606.29959) compares against fixed and random retrieval depths. These precedents rule out claiming novelty from paired utility labels alone.

A useful next test is to hold the question and memory fixed while systematically changing prompt format, reader and availability of an answer. Measure whether the sign of the improvement is stable before spending more training compute predicting it. Use independent free-response tasks and a full-cost confidence baseline before making a practical deployment claim.

## Reproduce

Use Python with NumPy, SciPy, PyArrow, tokenizers and ONNX Runtime, plus llama-server on PATH for Qwen. [Data setup](utility_data.py) pins public revisions and uses the ignored .models directory. Run from the repository root. Commands that run readers overwrite the corresponding tracked results. The reporting scripts accept existing rows without GPU inference.

```sh
python utility_data.py
python utility.py small science book reading biomedical dream
python utility.py base book reading biomedical dream
python utility_qwen.py
python utility_policy.py fit
python utility_policy.py small base qwen
python utility_transfer.py small base qwen
python utility_report.py small base qwen
python utility_dialogue.py
python utility_order.py
python utility_order.py small base rotated qwen
python utility_stability.py
python utility_stability.py small base qwen
python utility_online.py --run
python -m unittest discover
```

Input lengths count tokens presented to the reader. The timer fields in the paired runs were recorded under concurrent CPU load. Replaying selected rows gives a cost estimate, not an end-to-end speed test. Intervals resample question IDs within each domain, keeping readers paired, and give the three collections equal weight. They do not reflect new domains or model families, training variation or multiple comparisons. The per-question files store hashes, features, scores and timings without the original document text.
