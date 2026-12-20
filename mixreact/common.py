"""Paths, provenance and atomic files; deliberately does not import torch."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor/hero"))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def log(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(message), flush=True)


def canonical_path(path):
    for old, new in json.loads(os.getenv("MIXREACT_PATH_MAP", "{}")).items():
        prefix = old.rstrip("/") + "/"
        if str(path).startswith(prefix):
            return str((Path(new).expanduser() / str(path)[len(prefix):]).resolve())
    return str(Path(path).expanduser().resolve()) if path else ""


def atomic_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(temp, path)


def complete(path, fingerprint, files=(), **metadata):
    path = Path(path)
    write_json(path, dict(fingerprint=fingerprint,
        files={os.path.relpath(p, path.parent): sha256(p) for p in files}, **metadata))
