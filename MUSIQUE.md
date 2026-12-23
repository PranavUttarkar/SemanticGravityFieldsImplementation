# Connected evidence at four million tokens

## Collection and protocol

MuSiQue-Ans was constructed to require connected two- to four-hop reasoning. We use its public development release and supplement the 21,099 unique passages with question-independent Wikipedia distractors from the existing mixed QA collection. The complete collection is 4,194,292 Gemma tokens, 34,046 paragraphs, with SHA-256 a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd. The hash-order question split occurs after ingestion. The first 400 questions supply development data, the next 400 measure retrieval, and questions 800–919 are reserved for a separate answer-generation run. This is our mixed-corpus benchmark, using the public development set and measured support identities. It differs from official MuSiQue evaluation. See the [paper](https://arxiv.org/abs/2108.00573).

## Retrieval results

| Held-out 400 questions | All supports in output | Micro support recall |
|---|---:|---:|
| BM25, 4 passages | 25 | 37.71% |
| Existing linked scorer, 4 | 66 | 43.76% |
| Joint query/graph coverage, 4 | 71 | 44.51% |
| Two-hop graph + fitted ranker, 4 | 75 | 47.21% |
| Existing linked scorer, 6 | 81 | 47.21% |
| Joint query/graph coverage, 6 | 85 | 47.39% |
| Two-hop graph + fitted ranker, 6 | 90 | 51.58% |

The graph coverage weights are chosen on the first 400 only. The learned graph model traverses up to eight frontier nodes at each of two depths, using title-text links and per-passage retrieval scores. It uses no annotated question decomposition or answer. An XGBoost ranker trained on the support labels of the first 400 ranks the resulting candidates. The 400 evaluation questions are disjoint by question ID. Documents are shared across partitions, and this version is in-domain supervised. The four-passage gain over the existing scorer was nine additional questions (paired bootstrap 95% interval 0 to 4.75 percentage points). The six-passage improvement was nine (0.25 to 4.50 points). The earlier candidate ceiling rose from 117 to 156, and median graph feature lookup took 147 ms versus 42 ms for the baseline, with mean candidate counts of 102 versus 39. Graph lookup excludes the final XGBoost scoring. A prior gradient-boosted control gave 72 and 93, respectively, so model choice is still exploratory.

This is an improvement in support recovery and an unfavorable compute tradeoff. Even the new candidate pool misses at least one marked support on 244 of 400 questions. A larger context reader cannot compensate reliably for missing evidence. We will evaluate dense and bit-packed semantic embeddings alongside this compressed lexical store on the same 400 questions, using both symmetric Hamming and asymmetric weighted lookup. [musique_dense.py](musique_dense.py) measures construction, ranking and stored embedding bytes. The reader experiment [musique_gpu.py](musique_gpu.py) compares BM25, linked and the trained graph on a separate 120 questions, all at four passages and the same Gemma prompt.

## Reproduce

```sh
python musique_trial.py --run
python musique_graph.py --build
python musique_dense.py
python musique_gpu.py
```

The first two commands run on CPU once the pinned public data and cache are available. The last two need CUDA and are designed for the Kaggle notebook. Existing corpus and model setup is described in [CASCADE.md](CASCADE.md).
