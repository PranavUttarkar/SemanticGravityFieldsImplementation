# Running experiments

Use a fresh checkout with Python 3.11–3.13, SQLite FTS5, Git, curl and PyTorch. Allow at least 12 GB of local storage for setup. The script retrieves [Google's weights](https://huggingface.co/google/gemma-4-E2B-it), tokenizer, benchmark sources and author archive. The Kaggle T4 path uses FP16. CPU and Ampere or newer CUDA devices use BF16. Run commands in the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python setup_data.py --qa --essays
python reference.py
python sweep.py --check-only --length 4096
python run.py --length 4096 --task niah_single_1 --indices 0 1 2 3 4 --arms sgf field recall stream full
python sweep.py --length 4096 --output runs/main-4k.jsonl
python analysis_report.py runs/main-4k.jsonl
python sweep.py --arm linked --output runs/linked.jsonl
python analysis_report.py runs/linked.jsonl --arm linked
python sweep.py --length 8192 --tasks niah_multivalue niah_multiquery --arm linked --output runs/transfer.jsonl
python paired.py --arms rank order boost shared joint --output runs/paired.jsonl
python sweep.py --arm titles --tasks qa_1 qa_2 --output runs/titles.jsonl
```

The sweep generates missing data and validates hashes before inference. A single task can also be generated with `python generate.py --task vt --length 4096`. On Windows set `$env:PYTHONUTF8='1'` for direct generation of non-ASCII text. Sweeps already set this for child processes. Use a fresh output path after changing the code, model, precision or configuration. The sweep resumes a compatible run by task and index. run.py always appends. A mismatch invalidates the comparison. Inspect the specific task and regenerate with the pinned inputs before continuing.

## Additional tests

```sh
python session.py
python session.py --document notes.txt
python stress.py --tokens 4194304
python conversation.py
python run.py --task vt --indices 0 1 2 3 4 --arms sgf grouped --output runs/vt.jsonl
```

The chat demo reads one question per line, ending on a blank line. The optional UTF-8 document streams before the first question. Each session has a fresh temporary database removed on exit. Do not load personal data into public benchmark artifacts.

## Kaggle

Select a GPU runtime and enable Internet. Keep intermediates under /kaggle/temp and only the result file in /kaggle/working. The following reproduces the pinned 4K configuration in a fresh notebook.

```python
import subprocess, sys
from pathlib import Path
root = Path('/kaggle/temp/sgf')
root.parent.mkdir(exist_ok=True)
subprocess.run(['git','clone','https://github.com/PranavUttarkar/SemanticGravityFieldsImplementation.git',str(root)],check=True)
def run(*args):
    subprocess.run(args, cwd=root, check=True)
run('git','checkout','e0a25b2')
run(sys.executable,'-m','pip','install','-q','wonderwords==3.0.1')
run(sys.executable,'setup_data.py','--qa','--essays')
run(sys.executable,'-u','sweep.py','--output','/kaggle/working/main.jsonl')
```

For the linked sweep change the checkout to d3de37a and pass '--arm','linked' after 'sweep.py'. Use aab0c81 for the title and shared-prefix experiments. The latter needs generated inputs from sweep.py --check-only first. The 8K runs require the word-list encoding correction included in both revisions. Transfer completed JSONL files to the analysis checkout. The recent scripts can analyze earlier rows with the same schema.

## ACES and Slurm

Use individual scratch space. The [ACES scheduling guide](https://hprc.tamu.edu/kb/User-Guides/ACES/Batch/) describes queues and GPU requests. aces.slurm assumes a virtual environment built against the cluster's CUDA module. Setup requires internet access and should finish before submitting.

```sh
module load GCC/13.3.0 OpenMPI/5.0.3 PyTorch/2.7.1-CUDA-12.6.0
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
python setup_data.py --qa --essays
python -m unittest
sbatch --test-only aces.slurm
```

For an authorized allocation use `sbatch --account="$ACCOUNT" aces.slurm`. This requests a single H100 for at most two hours. It checks five single-needle examples at each of 16K through 128K, then tries the full 8K arm. The time limit may interrupt it. Results are flushed after each example. Keep the checkout unchanged until the job finishes. A rerun resumes from the same revision's output.

cluster.slurm is a separate generic task array. It assumes an already active Python environment, partition, account, memory and time supplied at submission. Each task writes a different file. Aggregate only the thirteen task files from a single configuration before running analysis_report.py. Do not schedule a full multi-million-token grid before measuring runtime, disk usage, queue and allocation costs on a pilot.

## Hybrid and counterfactual replication

Run after setup. The hybrid benchmark used revision 4fe9ce9 and the changed-value challenge used b9285b9. Kaggle sharded tasks across two T4 devices, with one process per GPU. The following runs them sequentially on a single device. The audit commands read the checked-in predictions and regenerated prompts.

```sh
python sweep.py --arm hybrid --output runs/hybrid-4k.jsonl
python sweep.py --length 8192 --arm hybrid --tasks vt qa_1 qa_2 --output runs/probe.jsonl
python sweep.py --check-only --length 8192 --tasks niah_multivalue niah_multiquery
python challenge.py runs/challenge.jsonl
python challenge.py results/challenge.jsonl --audit
python audit_replay.py
python verify_results.py
```
