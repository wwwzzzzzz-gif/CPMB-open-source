from pathlib import Path
import json, time, subprocess, re
root=Path.cwd()
d=root/"run_logs/native_fact_transfer_diagnostic_20261114"
e=root/"artifacts/data/qasper_seed_readiness/stability_20261114"
log=e/"eos_seed44/train.log"
def sample():
    last=""
    with log.open("rb") as f:
        f.seek(max(0,log.stat().st_size-32768))
        for l in f.read().splitlines()[::-1]:
            if b'"learning_rate"' in l and (m:=re.search(rb'"step":\s*(\d+)',l)):
                last=int(m[1]); break
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines()[0]
    bus_log=(d/"gpu.log").read_text()
    marks=re.findall(r"BENCH (\S+) (\d+) (\d+) ([\d.]+) (\d+)",bus_log)
    return dict(time=time.time(),eos_step=last,eos_state=(e/"eos_only.status").read_text().strip(),gpu=gpu,
        bus_state=(d/"gpu.status").read_text().strip(),bus_mark=list(marks[-1]) if marks else None)
with (d/"parallel_samples.jsonl").open("a",buffering=1) as f:
    while True:
        record=sample()
        f.write(json.dumps(record)+"\n")
        if record["bus_state"]=="completed" or record["bus_state"].startswith("failed"):break
        time.sleep(3)
