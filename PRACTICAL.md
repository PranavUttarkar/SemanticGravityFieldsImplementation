# What does the compressed field buy?

## Experimental design

The target is useful quality per byte and per second. A transformer still uses KV. At a new token, full global attention reads all prior keys and values. SGF bounds that read using an anchor, a recent window and bridge, replayed passages, and a set of older key/value centroids. Local attention stays windowed in every method. Compression adds work during document processing. The [paper](https://arxiv.org/pdf/2612.17084) evaluates the combined system. Section 3.5 describes a frequency summary, and section 10 notes the absence of component ablations. We deliberately excluded summary counts, explicit assignment following, title extraction, identifier filters and task-specific inference. The official scoring functions still use labels after decoding.

The [main comparison](results/clean8192-report.json) used 65 matched prompts, one fixed configuration across 13 tasks. Each arm independently fed the entire body through Gemma 4 E2B IT on a Kaggle T4 in FP16, using the same prompt, tokenization, 128-token answer cap, greedy decoding and four-candidate SQLite FTS5/BM25 retrieval. It packed at most 128 tokens of source text in document order, then rebuilt those tokens together into global KV. The published method describes separate records. Joint replay is our experimental change.

Both arms keep the same 47-token anchor, 384-token window and up to 127 overflow tokens awaiting the next absorption. An earlier zero-well pilot evicted overflow immediately. This comparison corrects that confound. The 384-well version keeps additional compressed KV per global owner. The zero-well version drops the same batch. Different activations in later layers are part of the effect. Input hashes, replay text with preceding context, window lengths, replay counts and post-hoc scoring are checked for every pair. Identical evidence does not imply identical activations.

The second version uses a bounded [graph expansion](neighborhood.py) when the direct search has a single short focus. It can follow pieces of text that share a rare term. It never constructs a new proposition. This is inspired by [retrieval paths](https://arxiv.org/abs/1911.10470) and [HippoRAG](https://arxiv.org/abs/2405.14831). A broad expansion hurt development retrieval coverage, so the frozen version is conservative. The field in this pair combines a value-distance penalty, log mass capped at log(32) and a sharper young representative when the older key has much lower norm and at least four times the mass. Key norm is only a proxy. This change deliberately gives up exact centroid conservation. The comparison between the two field variants bundles several changes. Compare each field to its own paired control.

## Stress tests beyond the archive

* [Twelve synthetic ledger prompts](results/cleannovel.jsonl) at roughly 16K and 32K asked for sets of shipment numbers, corrected numbers and the most common inspection flag. There were 11 ties, no field wins and one field loss. A correct answer requires the exact seven-digit set or a single matching color.
* [Six further cases](results/cleandeep.jsonl) ranged from 64,745 to 131,109 prompt tokens including chat markup. Both methods solved the two lookups and the correction. Both failed all three frequency questions. In these, 80 inspections have the majority color and 26 a minority color. The last six show the minority, which dominates recency-tied retrieval. The field never overcame this evidence. These numbers are synthetic probes and do not estimate the full RULER curve.
* The [local llama.cpp pilot](results/q8.jsonl) uses stock llama-server build 13382 and [Unsloth Q8_0](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2). Raw token IDs match the PyTorch input format. Variable tracking index 0 answered the worked example and scored zero. Multi-query index 1 and common words index 0 scored one. Three selected CPU examples cannot establish precision parity or GPU speed. The [llama.cpp public API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) supports manipulating sequences. Our per-layer centroid edits and custom attention bias would require changes inside the model or cache code.

## Reusing a small prefix

[reuse.py](reuse.py) implements independent reads from one immutable document state. A prefix contains eight 24-token samples from evenly spaced positions in the older body and the most recent 320 tokens. Shorter documents use all tokens once. The query branch processes up to 128 retrieved tokens in document order after this prefix, followed by the question. A branch is discarded after generation. This avoids running the transformer across the whole document. It still tokenizes the entire input and indexes passages on the host. Sampled spans can cut sentences, and this method cannot retain everything.

The comparison with standard text retrieval at 8K also changes the tail size, evidence order and whether samples are present. In the separate timing test, prefix and ordinary retrieval have identical candidate text and cutoff. The latter prepends retrieved text before the same 320-token tail and processes it on every question. It pays for the index once. Full KV and the field pay for one whole-document prefill. All four keep one base per document. The field can have a different cutoff because it preserves its original bridge. No answers become evidence for future questions.

[spread.py](spread.py) separately tests how to break near ties in the retrieval scores. It chooses representatives across document positions within 10% of the best BM25 score, taking at most 12 source passages within the same 128-token budget. The treatment also changes how many passages can be selected. The held-out random seed changes keys, positions of background content and numbers. The templates and conflict mechanism are known from development. These are original experiments in this repository. Prior work on [compressed prompt selection](https://arxiv.org/abs/2408.00167), [cache-aware evidence ordering](https://arxiv.org/abs/2606.19667) and [non-prefix reuse](https://arxiv.org/abs/2610.13060) makes a priority claim premature.

## Accounting

* All byte counts are retained layer tensors sampled before the final question. They include local KV and field metadata. They exclude model weights, transient activations, allocator overhead, tokenizer arrays, the SQLite index and separately retained branches. They measure neither peak device memory nor total host RAM. Full KV uses the same sliding local layers as the other arms.
* The 65-prompt timings sum per-case seconds, exclude model loading and vary with answer length. Different arms can run on different T4 workers. The repeated-query benchmark warms one model on one GPU and synchronizes at timing boundaries. It uses six questions per document with a 48-token answer cap. Cold first token includes setup. The follow-up median includes search, branch construction, question prefill and one greedy token. Total time includes setup once and all six generations. Timings are single runs in this research implementation. Optimized serving engines can have different tradeoffs.
* Five examples per task and shared generators give weak statistical power. Intervals are 10,000 paired resamples within each fixed task. The 8K inputs influenced development. Neither a narrow score difference nor a small pilot proves a general accuracy advantage.

## Wider neighborhoods and stronger controls

The [window method](windows.py) runs the generic linked search over the full source. Each resulting position anchors an interval and the document end always anchors another. A binary search grows these intervals to fit 768 or 1,536 source tokens. The model processes their union in document order once per question. Overlaps cost nothing extra. This trades a larger temporary cache for surrounding context. It does not need to read the full document with the transformer. It still builds an index, and the measured single-question runner includes that work each time.

For the repeated-question experiment, a fifth arm called tail uses an ordinary reusable prefix of the final 320 tokens plus the same header. Its retrieved text follows the tail. This is a stronger baseline than rebuilding a prompt for every question and isolates whether the eight older samples help. The branch size is the active cache after preparing the evidence. In a live application the immutable base and the branch may coexist. Some tensors initially share storage, and the current PyTorch implementation concatenates into new tensors. Summing base and branch gives a conservative count for those two states alone. A zero-byte RAG base means no document KV is retained between requests. Its SQLite index and stored tail still take space.

The two latency documents contain 8,168 and 32,742 body tokens and six independent lookups apiece, each with one to three expected numbers. A 48-token cap limits output verbosity but can also truncate an answer. These are controlled lookups on synthetic ledgers, not multi-turn conversational reasoning. The implementation never caches a generated answer for reuse.

## Run ledger

The [Kaggle notebook](https://www.kaggle.com/code/pranavuttarkar/gemma-sgf-ruler-replication) is private. All inference data below are independent of the earlier hybrid runs.

| Version | Git revision | Content |
|---|---|---|
| 385635123 | 6e2644a | [8K clean](results/clean8192.jsonl) |
| 385635256 | 6e2644a | [16K and 32K ledgers](results/cleannovel.jsonl) |
| 385637504 | 07aa1ef | [64K and 128K ledgers](results/cleandeep.jsonl) |
| 385639415 | 31ab858 | [8K refined](results/refined8192.jsonl) |
| 385639995 | 7ef3128 | [8K full and text retrieval](results/base8192.jsonl) |
| 385643405 | 73c5981 | [Sampled prefix](results/prefix.jsonl), [timings](results/bench.jsonl), [64K holdout](results/spread.jsonl) |
| 385644179 | c0a1566 | [8K source windows](results/windows8192.jsonl) |

The cached-tail replication used commit cba355a, Kaggle version 385646114. The second 64K comparison used commit 51c48aa, version 385647037. It repeats twelve previously tested documents as an ablation. There are still only twelve distinct inputs. Both cached bases use the same candidates for a given search policy. Within 10% of the top score, the control takes top-ranked matches with newest first on ties. The alternative spreads selection across the source. Each policy gets both a four-record and a twelve-record cap, with the same 128-token ceiling. Some cases use fewer passages, so the report includes actual record and token counts. These cases are diagnostic rather than a blind validation of a new general method.

The sample positions and the 320-token tail in the prefix prototype are engineering choices. No learned parameters or retriever training were used. The SQLite index still grows with the document, and the entire input is tokenized on the host in these prototypes. A useful next test is a randomized crossover on longer multi-document QA, with natural distractors, corrections, unanswerable questions, and measured process and GPU allocator peaks. A deployed service should also measure concurrent branches, cache-copy overhead, disk bandwidth and eviction across multiple documents.

## Findings from the matched runs

[All paired intervals and scores](results/practical.json) use regenerated or archived targets. At 8K, the first field gained 0.051 points over matched retrieval, with a paired 95% interval of −5.026 to +5.077. The refined field gained 0.385 points, interval −4.360 to +4.949. Its six wins and four losses do not establish a reliable advantage. The aggregate was 0.205 points above archived SGF and 3.538 below our native full KV. Plain retrieval gave up 2.154 points relative to our full KV, interval −7.949 to +3.795. Reading only selected text cut measured time from 461.87 to 203.58 seconds. The active layer state dropped from 54.01 to 9.78 MB on average. No optimized production runtime was measured.

### Independent questions on one 32K document

| Method | Exact sets / 6 | Setup s | Cold first token s | Median later first token ms | Six answers incl. setup s | Base MB | Max prepared branch MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full KV | 1 | 24.111 | 24.221 | 108.81 | 36.938 | 207.86 | 207.86 |
| First field | 6 | 18.356 | 18.495 | 135.65 | 24.873 | 11.46 | 11.87 |
| Sampled prefix | 5 | 0.386 | 0.517 | 125.40 | 6.139 | 9.74 | 10.16 |
| Retrieved text with 320-token tail | 4 | 0.072 | 0.381 | 308.81 | 6.483 | 0 | 8.08 |
| Cached tail | 6 | 0.274 | 0.402 | 125.79 | 6.520 | 6.83 | 8.08 |

The field's 32K setup beat full KV while losing to every selective approach. Full KV had the fastest median follow-up once loaded. The cached tail reduced median follow-up delay by 59% over recomputing text retrieval with the same cutoff. Both of those approaches took about 6.5 seconds end to end. The cached tail generated 91 tokens versus 74 for recomputation. Full KV generated 124, hitting the 48-token cap twice, with 13 extra integer values and only 33% target recall. The secondary strict integer check reproduced every method's exact-set count. At 8K, full KV again answered 1/6 and the field and cached tail each answered 6/6. Full KV still won on the broader RULER suite. See the [raw timed answers](results/bench.jsonl) before extrapolating these two documents to real traffic.

### Does temporal coverage matter at equal record counts?

| Cached state | Recent 4 | Distributed 4 | Recent up to 12 | Distributed up to 12 |
|---|---:|---:|---:|---:|
| Tail | 8/12 | 12/12 | 9/12 | 12/12 |
| Samples plus tail | 7/12 | 11/12 | 8/12 | 11/12 |

The [factorial test](results/factorcontrol.jsonl) used exactly four records on every example for both four-record variants, with 701 total source tokens for the recent control and 685 for the distributed policy. The tail arms took 7.585 and 7.346 seconds respectively after setup. All three misleading-suffix cases flipped from wrong to right. These are small, synthetic, format-specific results. Selection diversity made no score difference on the [complete 8K comparison](results/tail8192.jsonl), where the default distributed cap was twelve. The broad recommendation remains compact text retrieval. Use the cached-tail strategy when repeated lookups and latency dominate, and validate on your own workloads.
