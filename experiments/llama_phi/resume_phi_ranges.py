import concurrent.futures as cf
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

model = Path("/root/autodl-tmp/models/Phi-3.5-mini-instruct")
work = Path("phi_range_parts")
work.mkdir(exist_ok=True)
files = [
    ("model-00001-of-00002.safetensors", 4972489328, "c5214cdb995ed3dd716add8d9efbfe016b76bb2f1c4c1e6c1c6a95497d7a8837"),
    ("model-00002-of-00002.safetensors", 2669692552, "41246eed2b75b66526339c5d32d6f7acdefe0bd24180f97c74303f4656877344"),
]
chunk = 64 * 1024**2

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def get(name, first, end, size):
    out = work / f"{name}.{first:012d}.part"
    if out.exists() and out.stat().st_size == end - first:
        return out
    temp = out.with_suffix(".downloading")
    headers = out.with_suffix(".headers")
    url = f"https://modelscope.cn/models/LLM-Research/Phi-3.5-mini-instruct/resolve/master/{name}"
    for attempt in range(4):
        result = subprocess.run(["curl","-fLsS","--connect-timeout","15","--max-time","240","--range",f"{first}-{end-1}","-D",str(headers),"-o",str(temp),url])
        match = f"content-range: bytes {first}-{end-1}/{size}"
        if result.returncode == 0 and temp.stat().st_size == end-first and match in headers.read_text().lower():
            temp.replace(out)
            print("range complete", name, first, end, flush=True)
            return out
    raise RuntimeError(f"Range failed: {name} {first}-{end-1}")

def assemble(pool, item):
    name, size, sha = item
    dest = model / name
    if dest.is_file() and digest(dest) == sha:
        return
    incomplete = model / ".cache/huggingface/download" / f"{name}.{sha}.incomplete"
    prefix_size = (min(incomplete.stat().st_size, size) // chunk) * chunk if incomplete.is_file() else 0
    assembled = work / (name + ".assembly")
    with assembled.open("wb") as output:
        if prefix_size:
            with incomplete.open("rb") as source:
                remaining = prefix_size
                while remaining:
                    buffer = source.read(min(8*1024**2, remaining))
                    if not buffer:
                        raise RuntimeError("Prefix changed during copying")
                    output.write(buffer)
                    remaining -= len(buffer)
        print("reused prefix", name, prefix_size, flush=True)
        futures = [pool.submit(get,name,first,min(first+chunk,size),size) for first in range(prefix_size,size,chunk)]
        for future in futures:
            with future.result().open("rb") as part:
                shutil.copyfileobj(part, output, length=8*1024**2)
    assert assembled.stat().st_size == size and digest(assembled) == sha, name
    try:
        os.link(assembled,dest)
    except FileExistsError:
        assert digest(dest) == sha, name
    print("sha256 verified", name, sha, flush=True)

with cf.ThreadPoolExecutor(max_workers=8) as ranges, cf.ThreadPoolExecutor(max_workers=2) as shards:
    list(shards.map(lambda item: assemble(ranges,item), files))
Path("phi_range.status").write_text("verified\n")

