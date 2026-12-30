#!/usr/bin/env python
"""Fetch the MTSD images of the paper and letterbox them to 960x1280.

    python scripts/data/fetch_mtsd.py --archives URL_OR_FILE ... --out data/mtsd

--archives are the image archives train.0, train.1, train.2 and val of the fully annotated set: local zip files, or the
download links that Mapillary sends. From a link, only the required 5,014 of the 41,909 images are read, with HTTP
range requests, instead of the complete 34 GB.
"""

import argparse
import io
import json
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from mclvs.data import letterbox


class RemoteFile(io.RawIOBase):
    """A seekable file that is read with HTTP range requests."""

    def __init__(self, url):
        self.url, self.session, self.pos = url, requests.Session(), 0
        with self.session.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r:
            r.raise_for_status()
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        self.pos = offset + {os.SEEK_SET: 0, os.SEEK_CUR: self.pos, os.SEEK_END: self.size}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        for attempt in range(5):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
        self.pos += len(r.content)
        return r.content


def save_letterboxed(data, path):
    letterbox(Image.open(io.BytesIO(data))).save(path + ".tmp", "JPEG", quality=95)
    os.replace(path + ".tmp", path)


_local = threading.local()


def open_archive(source):
    """One handle per thread and archive."""
    handles = _local.__dict__.setdefault("handles", {})
    if source not in handles:
        handles[source] = zipfile.ZipFile(RemoteFile(source) if source.startswith("http") else source)
    return handles[source]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archives", nargs="+", required=True)
    ap.add_argument("--images", default="annotations/mtsd_images.json")
    ap.add_argument("--out", default="data/mtsd")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    with open(args.images) as f:
        lists = json.load(f)
    needed = {it["key"]: split for split in ("train", "val") for it in lists[split]}
    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, split), exist_ok=True)

    jobs = {}
    for source in args.archives:
        for member in open_archive(source).namelist():
            key, extension = os.path.splitext(os.path.basename(member))
            if key in needed and extension == ".jpg":
                jobs[key] = (source, member)
    print(f"{len(jobs)} of {len(needed)} images found in the archives")

    def fetch(key):
        path = os.path.join(args.out, needed[key], key + ".jpg")
        if not os.path.exists(path):
            source, member = jobs[key]
            save_letterboxed(open_archive(source).read(member), path)

    with ThreadPoolExecutor(args.workers) as pool:
        for n, _ in enumerate(pool.map(fetch, jobs), 1):
            if n % 500 == 0:
                print(f"{n} images", flush=True)


if __name__ == "__main__":
    main()
