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

## Shortcut-free 8K and reused documents

Use the setup at the top. Run each inference command in a fresh path. On Kaggle each paired experiment ran as two independent Python processes with separate CUDA_VISIBLE_DEVICES settings. For local sequential reproduction, run the following from the repository root.

```sh
python sweep.py --length 8192 --check-only
python clean.py 8192 0 runs/plain.jsonl
python clean.py 8192 384 runs/fields.jsonl
python clean.py --refined 8192 0 runs/links.jsonl
python clean.py --refined 8192 384 runs/sharp.jsonl
python clean.py novel 0 runs/novel0.jsonl
python clean.py novel 384 runs/novel384.jsonl
python clean.py deep 0 runs/deep0.jsonl
python clean.py deep 384 runs/deep384.jsonl
python baselines.py 8192 full runs/full.jsonl
python baselines.py 8192 rag runs/rag.jsonl
python reuse.py bench runs/bench.jsonl
python reuse.py prefix runs/prefix.jsonl
python spread.py runs/spread.jsonl
```

To rescore the published files with the generated inputs, run the following.

```sh
python clean_report.py results/clean8192.jsonl 8192
python clean_report.py results/refined8192.jsonl 8192
python clean_report.py results/cleannovel.jsonl novel
python clean_report.py results/cleandeep.jsonl deep
python practical_report.py
```

The optional CPU pilot uses llama-server in PATH and the Q8_0 file linked in PRACTICAL.md at .models/gemma-q8.gguf. Run python q8_control.py with port 18972 free. The server listens on loopback, then exits after three cases.

For independent questions on a local file use python ask.py notes.txt --method prefix. Use --spread to diversify close scores, --method tail to cache just the recent tail, or --method rag to process retrieved text and recent tokens anew. Blank input ends the session. No question or response is added to future prompts. Document ingestion reads the whole UTF-8 file into host memory. SQLite temporary files can spill to disk. The interactive tool uses a document QA system instruction, except field mode retains the archive prompt to match its 47-token anchor.

For the two source-window tests run python windows.py 768 runs/small.jsonl and python windows.py 1536 runs/large.jsonl. Concatenate the complete JSONL files for both budgets to reproduce the windows8192 bundle. Paired files are always concatenated as whole rows. The practical report checks every 8K input hash and score, replay parity within matched comparisons, range budgets, and the synthetic outputs.

For the cached-tail 8K comparison and follow-up 64K controls use these commands. The two tail outputs concatenate into tail8192.jsonl and the two holdout outputs into factorcontrol.jsonl.

```sh
python reuse.py tail runs/tail.jsonl
python reuse.py diverse runs/diverse.jsonl
python spread.py runs/control-tail.jsonl tail
python spread.py runs/control-prefix.jsonl prefix
```
