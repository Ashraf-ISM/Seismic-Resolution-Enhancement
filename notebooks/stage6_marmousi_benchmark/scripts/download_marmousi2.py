"""Download-only helper for official AGL Elastic Marmousi2 (Vp + Density).

Tries official mirrors in order, checks file size against free disk space before
downloading, and saves strictly into ``data/marmousi2/raw/`` without extracting
or modifying any existing project files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data/marmousi2/raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; seismic-research-benchmark/1.0)"}


def _head_size(url: str, timeout: int = 15) -> int | None:
    req = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status >= 400:
            return None
        cl = resp.headers.get("Content-Length")
        return int(cl) if cl and cl.isdigit() else None


def _download_file(url: str, dest: Path, max_mb: float = 750.0, timeout: int = 60) -> tuple[int, str]:
    free_mb = shutil.disk_usage(dest.parent).free / (1024 * 1024)
    size = _head_size(url, timeout=15)
    if size is not None:
        size_mb = size / (1024 * 1024)
        print(f"   Remote size: {size_mb:.1f} MB | Free disk: {free_mb:.1f} MB")
        if size_mb > max_mb or size_mb > free_mb - 400.0:
            raise RuntimeError(f"File too large ({size_mb:.1f} MB) for available disk ({free_mb:.1f} MB)")

    req = urllib.request.Request(url, headers=HEADERS)
    h = hashlib.sha256()
    n_bytes = 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            n_bytes += len(chunk)
            if n_bytes > max_mb * 1024 * 1024:
                tmp.unlink(missing_ok=True)
                raise RuntimeError("Exceeded max download safety limit")
            if n_bytes % (25 * 1024 * 1024) == 0:
                print(f"   ... downloaded {n_bytes / (1024 * 1024):.0f} MB")
    tmp.replace(dest)
    return n_bytes, h.hexdigest()


def _find_zenodo_url(record_id: str) -> str | None:
    api = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for finfo in data.get("files", []):
        key = finfo.get("key", "")
        if "marmousi" in key.lower() and key.endswith((".tar.gz", ".tgz", ".zip")):
            return finfo["links"]["self"]
    return None


def _find_hf_url() -> str | None:
    api = "https://huggingface.co/api/datasets/shaowinw/seismic-benchmark-models"
    req = urllib.request.Request(api, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for sib in data.get("siblings", []):
        rf = sib.get("rfilename", "")
        if "elastic-marmousi" in rf.lower() and rf.endswith(".tar.gz"):
            return f"https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/{rf}"
    return None


def main() -> None:
    # Strategy 1: Hugging Face fast CDN mirror of SEG open-data elastic-marmousi-model.tar.gz
    # Strategy 2: Zenodo byte-for-byte mirror records
    # Strategy 3: Official University of Houston AGL direct gzipped SEG-Y files
    tar_dest = RAW_DIR / "elastic-marmousi-model.tar.gz"
    if tar_dest.exists() and tar_dest.stat().st_size > 10 * 1024 * 1024:
        print(f"Already downloaded: {tar_dest} ({tar_dest.stat().st_size / 1e6:.1f} MB)")
        return

    candidates: list[tuple[str, str]] = []
    for label, finder in [
        ("HuggingFace shaowinw/seismic-benchmark-models", _find_hf_url),
        ("Zenodo 23469300", lambda: _find_zenodo_url("23469300")),
        ("Zenodo 13993217", lambda: _find_zenodo_url("13993217")),
    ]:
        try:
            u = finder()
            if u:
                candidates.append((label, u))
        except Exception as exc:
            print(f"[skip discovery] {label}: {exc}")

    for label, url in candidates:
        print(f"[trying] {label}: {url}")
        try:
            n_bytes, sha = _download_file(url, tar_dest, max_mb=750.0)
            meta = {"source": label, "url": url, "file": tar_dest.name, "bytes": n_bytes, "sha256": sha}
            (RAW_DIR / "download_manifest.json").write_text(json.dumps(meta, indent=2))
            print(f"SUCCESS: {tar_dest.name} ({n_bytes / (1024*1024):.1f} MB), sha256={sha}")
            return
        except Exception as exc:
            print(f"[failed] {label}: {exc}")

    # Strategy 3: Direct AGL University of Houston Vp + Density gzipped SEG-Y
    agl_files = {
        "vp_marmousi-ii.segy.gz": "http://www.agl.uh.edu/downloads/vp_marmousi-ii.segy.gz",
        "density_marmousi-ii.segy.gz": "http://www.agl.uh.edu/downloads/density_marmousi-ii.segy.gz",
    }
    print("[trying] AGL University of Houston direct Vp + Density...")
    saved = {}
    for fname, url in agl_files.items():
        dest = RAW_DIR / fname
        n_bytes, sha = _download_file(url, dest, max_mb=400.0)
        saved[fname] = {"url": url, "bytes": n_bytes, "sha256": sha}
        print(f"   OK {fname} ({n_bytes / (1024*1024):.1f} MB)")
    (RAW_DIR / "download_manifest.json").write_text(json.dumps({"source": "AGL UH", "files": saved}, indent=2))
    print("SUCCESS: Downloaded AGL Marmousi2 Vp + Density.")


if __name__ == "__main__":
    main()
