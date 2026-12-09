"""Run provenance: git state, input files, config -> FITS header + JSON sidecar."""

import datetime as _dt
import hashlib
import json
import socket
import subprocess
from pathlib import Path


def git_info(repo):
    def run(*args):
        return subprocess.run(["git", "-C", str(repo), *args],
                              capture_output=True, text=True).stdout.strip()
    return {
        "commit": run("rev-parse", "HEAD") or None,
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def file_info(path, md5=False):
    p = Path(path)
    st = p.stat()
    info = {
        "path": str(p),
        "resolved": str(p.resolve()),
        "bytes": st.st_size,
        "mtime": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
    }
    if md5:
        h = hashlib.md5()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        info["md5"] = h.hexdigest()
    return info


def run_record(repo, config, inputs, extra=None):
    rec = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "git": git_info(repo),
        "config": config,
        "inputs": inputs,
    }
    if extra:
        rec.update(extra)
    return rec


def write_sidecar(fits_path, record):
    path = Path(fits_path).with_suffix(".json")
    path.write_text(json.dumps(record, indent=2, default=str))
    return path
