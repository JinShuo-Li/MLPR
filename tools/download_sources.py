"""Download author-linked archives with progress, integrity hashes, and safe extraction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import tarfile
import zipfile
import requests
from bs4 import BeautifulSoup

SOURCES = {
    "crpd_double": ("14zZ8FG0dnjzAO84Rl4v76GuhYN22bY4C", "CRPD_double.zip", "https://github.com/yxgong0/CRPD"),
    "ccpd_green": ("1m8w1kFxnCEiqz_-t2vTcgrgqNIv986PR", "CCPD2020.zip", "https://github.com/detectRecog/CCPD"),
    "ccpd_2019": ("1rdEsCUcIUaYOVRkx5IMTRNA7PcGMmSgc", "CCPD2019.tar.xz", "https://github.com/detectRecog/CCPD"),
}


def ranged_download(session, response, partial, connections=6):
    """Resume an existing prefix and download disjoint verified byte ranges."""
    total = int(response.headers["Content-Length"])
    url = response.url
    response.close()
    marker = partial.with_suffix(partial.suffix + ".ranges.json")
    if marker.exists():
        state = json.loads(marker.read_text())
        if state["total"] != total:
            raise ValueError("Remote archive size changed")
    else:
        prefix = partial.stat().st_size if partial.exists() else 0
        if prefix > total:
            raise ValueError("Local prefix exceeds remote size")
        block = 32 * 1024 * 1024
        ranges = [[a, min(a + block, total) - 1] for a in range(prefix, total, block)]
        state = {"total":total,"prefix":prefix,"ranges":ranges,"done":[]}
        marker.write_text(json.dumps(state))
    lock = threading.Lock()
    done = set(state["done"])
    fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, total)
    started, previous = time.monotonic(), [time.monotonic()]
    def fetch(index):
        if index in done:
            return
        a, b = state["ranges"][index]
        for attempt in range(4):
            try:
                with session.get(url, headers={"Range":f"bytes={a}-{b}"}, stream=True, timeout=90) as chunk:
                    chunk.raise_for_status()
                    if chunk.status_code != 206 or not chunk.headers.get("Content-Range", "").startswith(f"bytes {a}-"):
                        raise RuntimeError("Server did not honor byte range")
                    offset = a
                    for data in chunk.iter_content(2 * 1024 * 1024):
                        os.pwrite(fd, data, offset); offset += len(data)
                    if offset != b + 1:
                        raise RuntimeError("Incomplete byte range")
                with lock:
                    done.add(index)
                    state["done"] = sorted(done)
                    temporary = marker.with_suffix(".tmp")
                    temporary.write_text(json.dumps(state)); temporary.replace(marker)
                    if time.monotonic() - previous[0] > 15:
                        complete = state["prefix"] + sum(state["ranges"][i][1] - state["ranges"][i][0] + 1 for i in done)
                        print(f"{partial.name}: {complete/1e9:.2f}/{total/1e9:.2f} GB verified",flush=True)
                        previous[0] = time.monotonic()
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
    try:
        with ThreadPoolExecutor(max_workers=connections) as executor:
            list(executor.map(fetch, range(len(state["ranges"]))))
        os.fsync(fd)
    finally:
        os.close(fd)
    marker.unlink()
    print(f"Range download finished in {time.monotonic()-started:.1f}s",flush=True)


def download(name, root):
    file_id, filename, source = SOURCES[name]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / filename
    if not destination.exists():
        session = requests.Session()
        response = session.get("https://drive.google.com/uc", params={"export":"download","id":file_id}, timeout=60, stream=True)
        if "text/html" in response.headers.get("Content-Type", ""):
            soup = BeautifulSoup(response.text, "html.parser")
            form = soup.find("form", id="download-form")
            if form is None:
                raise RuntimeError(f"No download form for {name}; server response: {soup.get_text()[:300]}")
            params = {item["name"]:item.get("value","") for item in form.find_all("input", attrs={"name":True})}
            response.close()
            response = session.get(form["action"], params=params, stream=True, timeout=120)
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", ""):
            raise RuntimeError(f"HTML returned instead of {name} archive")
        partial = destination.with_suffix(destination.suffix + ".part")
        ranged_download(session, response, partial)
        partial.replace(destination)
    digest = hashlib.file_digest(destination.open("rb"), "sha256").hexdigest()
    marker = root / (filename + ".extracted")
    if not marker.exists():
        if zipfile.is_zipfile(destination):
            with zipfile.ZipFile(destination) as archive:
                for entry in archive.namelist():
                    if not (root / entry).resolve().is_relative_to(root.resolve()):
                        raise ValueError("Unsafe zip path")
                archive.extractall(root)
        else:
            with tarfile.open(destination) as archive:
                archive.extractall(root, filter="data")
        marker.write_text("Extraction completed.\n")
    metadata = {"name":name,"archive":filename,"bytes":destination.stat().st_size,"sha256":digest,"author_source":source,"google_drive_id":file_id}
    (root / (name + ".source.json")).write_text(json.dumps(metadata,indent=2)+"\n")
    print(f"{name}: downloaded, hashed, and extracted",flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", choices=list(SOURCES))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download,name,args.root) for name in args.sources]
        for future in futures:
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as error:
                print(f"DOWNLOAD FAILED: {error}", flush=True)
                raise
