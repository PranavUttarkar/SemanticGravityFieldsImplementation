"""Single-process working set per document, excluding model, runner and input parsing."""
import gc
import json
import subprocess
import sys
import time
from pathlib import Path


def measure(task,mode):
    import psutil
    from unified import Unified
    p = psutil.Process()
    gc.collect()
    baseline = p.memory_info().rss
    body = Path('runs/host_probe.txt').read_text(encoding='utf8')
    before = p.memory_info().rss
    start = time.perf_counter()
    doc = Unified(body,learn=True if mode=='float' else 'compact')
    duration = time.perf_counter()-start
    size = len(body.encode())
    del body
    gc.collect()
    mem = p.memory_info()
    if hasattr(mem,'peak_wset'):
        peak = mem.peak_wset
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    print(json.dumps(dict(task=task,mode=mode,source=size,baseline=baseline,before=before,
                          retained_rss=mem.rss,peak=peak,setup=duration,disk=doc.disk,preview=doc.bytes)))
    doc.close()


def main():
    probe = Path('runs/host_probe.txt')
    if probe.exists():
        raise FileExistsError(probe)
    try:
        for task in ['cwe','fwe','qa_2','niah_multikey_2','niah_single_2']:
            with open(f'runs/4194304/{task}/validation.jsonl',encoding='utf8') as f:
                text = json.loads(next(f))['input'].rpartition('\n')[0]
            probe.write_bytes(text.encode())
            del text
            for mode in ['float','compact']:
                subprocess.run([sys.executable,__file__,task,mode],check=True)
    finally:
        probe.unlink(missing_ok=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    else:
        measure(*sys.argv[1:])
