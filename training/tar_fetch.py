"""List or fetch single files from a remote uncompressed tar over HTTP range requests, without downloading the rest
(G19: the Pillars teachers' tars hold training state far bigger than the weights). Python standard library only.

python tar_fetch.py URL                    # list members
python tar_fetch.py URL OUTDIR SUFFIX...   # fetch members whose names end with any SUFFIX (or "*" for every file)
"""
import os
import sys
import tarfile
import urllib.request


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def members(url):
    pos, longname = 0, None
    while True:
        h = get(url, pos, pos + 511)
        if len(h) < 512 or h.strip(b"\0") == b"":
            return
        ti = tarfile.TarInfo.frombuf(h, "utf-8", "surrogateescape")
        data_at, size = pos + 512, ti.size
        pos = data_at + (size + 511) // 512 * 512
        if ti.type in (tarfile.GNUTYPE_LONGNAME, b"L"):
            longname = get(url, data_at, data_at + size - 1).rstrip(b"\0").decode("utf-8", "surrogateescape")
            continue
        if ti.type == b"x":  # pax header: may carry the long path
            for line in get(url, data_at, data_at + size - 1).decode("utf-8", "replace").splitlines():
                if " path=" in line:
                    longname = line.split(" path=", 1)[1]
            continue
        yield (longname or ti.name), data_at, size, ti.isfile()
        longname = None


def fetch(url, start, size, path, chunk=256 << 20):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    done = os.path.getsize(path) if os.path.exists(path) else 0
    with open(path, "ab") as f:
        while done < size:
            end = min(size, done + chunk) - 1
            for attempt in range(5):
                try:
                    f.write(get(url, start + done, start + end))
                    break
                except Exception:
                    if attempt == 4:
                        raise
            done = end + 1
            print(f"  {path}: {done / 1e9:.1f}/{size / 1e9:.1f} GB", flush=True)


def fetch_all(url, out, wanted, workers=8, chunk=256 << 20):
    """Every member whose name ends with a wanted suffix, several files at once: S3 caps each connection at about 25-50 MB/s
    (measured on a 2 Gbit machine), so one file at a time leaves most of the line idle."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(name, at, size) for name, at, size, isfile in members(url)
            if isfile and ("*" in wanted or any(name.endswith(s) for s in wanted))]
    for name, _, size in jobs:
        print(f"fetching {name} ({size / 1e9:.2f} GB)", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for job in [pool.submit(fetch, url, at, size, os.path.join(out, name), chunk) for name, at, size in jobs]:
            job.result()  # re-raises a failed download


if __name__ == "__main__":
    url = sys.argv[1]
    if len(sys.argv) == 2:
        for name, _, size, isfile in members(url):
            print(f"{size / 1e6:12.1f} MB  {name}")
    else:
        fetch_all(url, sys.argv[2], sys.argv[3:])
