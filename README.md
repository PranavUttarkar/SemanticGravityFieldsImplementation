# Semantic Gravity Fields · independent reconstruction

Experimental PyTorch implementation of [Siemens, Fixed Memory, Long Context](https://arxiv.org/abs/2612.17084). The original implementation and several decision rules are unpublished. This project tests hypotheses with fresh inference on the author's hash-identified RULER inputs. No affiliation with SemGrav.

## Run from the project root

Use Python 3.11–3.13 with PyTorch, SQLite FTS5, Git and curl. Allow ~12 GB for downloads. Setup downloads the public [Gemma 4 E2B IT checkpoint](https://huggingface.co/google/gemma-4-E2B-it), [NVIDIA RULER](https://github.com/NVIDIA/RULER) and the [author's reference archive](https://www.semgrav.ai/research/fixed-memory-long-context). Weights and datasets stay local.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python setup_data.py
python reference.py
python generate.py
python run.py --indices 0 1 2 3 4 --arms sgf field recall stream full
```

The audit aggregates published records. Only run.py generates new answers. It checks hashes and references, reads the system prompt from the archive and sends the regenerated input to the model. Output appends to runs/results.jsonl. Use a new --output for independent trials. The initial experiment covers niah_single_1. No claim of aggregate replication.

The inference path uses BF16 weights instead of the paper's llama.cpp Q8_0. Chunked attention uses a common frame for each block. The SQLite store uses novelty and BM25. The merger uses cosine distance and log mass with parallel pairs. These approximations are experimental.
