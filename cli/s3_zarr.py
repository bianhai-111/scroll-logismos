#!/usr/bin/env python3
"""Anonymous HTTPS OME-Zarr v2 chunk streamer for `s3://vesuvius-challenge-open-data/`.

Streams ONLY the minimal 128^3 chunks intersecting a 3D ROI (zero full-scroll download,
zero AWS credentials required). Supports raw, gzip, zlib, and numcodecs-compressed chunks.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def _http_get(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ScrollLOGISMOS/2.0 (+open-source-research)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last_err = e
        except Exception as e:
            last_err = e
        time.sleep(0.8 * attempt)
    raise RuntimeError(f"HTTP GET failed after {retries} attempts for {url}: {last_err}")


def s3_list(prefix: str = "", delimiter: str = "/", max_keys: int = 100) -> dict[str, Any]:
    params = {"list-type": "2", "max-keys": str(max_keys)}
    if prefix:
        params["prefix"] = prefix
    if delimiter:
        params["delimiter"] = delimiter
    url = f"{S3_BASE}/?{urllib.parse.urlencode(params)}"
    root = ET.fromstring(_http_get(url))
    dirs = [p.text for p in root.findall(".//s:CommonPrefixes/s:Prefix", S3_NS) if p.text]
    files = []
    for c in root.findall(".//s:Contents", S3_NS):
        key_el = c.find("s:Key", S3_NS)
        sz_el = c.find("s:Size", S3_NS)
        if key_el is not None and key_el.text:
            files.append(
                {
                    "key": key_el.text,
                    "size_bytes": int(sz_el.text) if sz_el is not None and sz_el.text else 0,
                }
            )
    return {"prefix": prefix, "dirs": dirs, "files": files}


def fetch_tifxyz(prefix: str, out_dir: Path, max_mb: float = 120.0) -> dict[str, Any]:
    norm_prefix = prefix.rstrip("/") + "/"
    listing = s3_list(prefix=norm_prefix, delimiter="", max_keys=50)
    files = listing["files"]
    if not files:
        raise FileNotFoundError(f"No files found under S3 prefix: {norm_prefix}")
    total_bytes = sum(f["size_bytes"] for f in files)
    if total_bytes > max_mb * 1024 * 1024:
        raise RuntimeError(f"Refusing to download {total_bytes/1024/1024:.1f} MB (> cap {max_mb:.1f} MB).")
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for f in files:
        key = f["key"]
        rel = key[len(norm_prefix) :]
        if not rel or rel.endswith("/"):
            continue
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == f["size_bytes"] and f["size_bytes"] > 0:
            downloaded.append({"file": str(dest), "size_bytes": f["size_bytes"], "cached": True})
            continue
        raw = _http_get(f"{S3_BASE}/{urllib.parse.quote(key)}", timeout=60)
        dest.write_bytes(raw)
        downloaded.append({"file": str(dest), "size_bytes": len(raw), "cached": False})
    return {
        "s3_prefix": norm_prefix,
        "out_dir": str(out_dir),
        "file_count": len(downloaded),
        "total_mb": round(total_bytes / 1024 / 1024, 3),
    }


class RemoteZarrReader:
    """Zero-credential OME-Zarr v2 chunk reader over HTTPS with optional local disk cache."""

    def __init__(self, volume_prefix: str, level: int = 0, cache_dir: Path | None = None):
        self.volume_prefix = volume_prefix.strip("/")
        self.level = int(level)
        self.cache_dir = cache_dir
        meta_key = f"{self.volume_prefix}/{self.level}/.zarray"
        self.meta = json.loads(_http_get(f"{S3_BASE}/{urllib.parse.quote(meta_key)}").decode("utf-8"))
        self.shape = tuple(int(x) for x in self.meta["shape"])
        self.chunks = tuple(int(x) for x in self.meta["chunks"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.fill_value = self.meta.get("fill_value", 0)
        self.dim_sep = self.meta.get("dimension_separator", ".")
        self.compressor = self.meta.get("compressor")
        self.chunk_fetches = 0
        self.chunk_cache_hits = 0

    def _decode_chunk(self, raw: bytes) -> np.ndarray:
        comp = self.compressor
        if comp is None:
            buf = raw
        elif isinstance(comp, dict) and comp.get("id") == "gzip":
            buf = gzip.decompress(raw)
        elif isinstance(comp, dict) and comp.get("id") == "zlib":
            buf = zlib.decompress(raw)
        elif isinstance(comp, dict):
            import numcodecs
            buf = numcodecs.get_codec(comp).decode(raw)
        else:
            raise NotImplementedError(f"Unsupported Zarr compressor config: {comp}")
        expected = int(np.prod(self.chunks)) * self.dtype.itemsize
        if len(buf) != expected:
            raise ValueError(f"Decoded chunk byte size {len(buf)} != expected {expected}")
        return np.frombuffer(buf, dtype=self.dtype).reshape(self.chunks)

    def read_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        cache_path = None
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"L{self.level}_{cz}_{cy}_{cx}.raw"
            if cache_path.exists():
                self.chunk_cache_hits += 1
                return np.frombuffer(cache_path.read_bytes(), dtype=self.dtype).reshape(self.chunks)
        chunk_name = self.dim_sep.join((str(cz), str(cy), str(cx)))
        key = f"{self.volume_prefix}/{self.level}/{chunk_name}"
        try:
            raw = _http_get(f"{S3_BASE}/{urllib.parse.quote(key)}", timeout=30)
            arr = self._decode_chunk(raw)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                arr = np.full(self.chunks, self.fill_value, dtype=self.dtype)
            else:
                raise
        self.chunk_fetches += 1
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(arr.tobytes())
        return arr

    def read_roi(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, max_chunks: int = 32) -> np.ndarray:
        Z, Y, X = self.shape
        cz_sz, cy_sz, cx_sz = self.chunks
        z0, z1 = max(0, z0), min(Z, z1)
        y0, y1 = max(0, y0), min(Y, y1)
        x0, x1 = max(0, x0), min(X, x1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            raise ValueError(f"Empty ROI after clipping to volume shape {self.shape}")

        cz_range = range(z0 // cz_sz, (z1 - 1) // cz_sz + 1)
        cy_range = range(y0 // cy_sz, (y1 - 1) // cy_sz + 1)
        cx_range = range(x0 // cx_sz, (x1 - 1) // cx_sz + 1)
        n_chunks = len(cz_range) * len(cy_range) * len(cx_range)
        if n_chunks > max_chunks:
            raise RuntimeError(
                f"ROI touches {n_chunks} chunks (> max_chunks={max_chunks}). "
                "Shrink ROI or raise --max-chunks explicitly."
            )

        coords = [(cz, cy, cx) for cz in cz_range for cy in cy_range for cx in cx_range]
        with ThreadPoolExecutor(max_workers=min(6, max(1, len(coords)))) as pool:
            fetched = list(pool.map(lambda c: (c, self.read_chunk(*c)), coords))

        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill_value, dtype=self.dtype)
        for (cz, cy, cx), chunk in fetched:
            gz0, gy0, gx0 = cz * cz_sz, cy * cy_sz, cx * cx_sz
            iz0, iz1 = max(z0, gz0), min(z1, gz0 + cz_sz)
            iy0, iy1 = max(y0, gy0), min(y1, gy0 + cy_sz)
            ix0, ix1 = max(x0, gx0), min(x1, gx0 + cx_sz)
            out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = chunk[
                iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
            ]
        return out
