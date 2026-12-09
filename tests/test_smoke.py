"""
Smoke test: every xpob module imports, every pipeline script and command-line module answers --help,
and the release registry is complete (CPU, no data needed).

    python tests/test_smoke.py
"""

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import xpob
    from xpob import io as xio
    from xpob.fitargs import fit_defaults
    for m in pkgutil.iter_modules(xpob.__path__):
        importlib.import_module("xpob." + m.name)
    print("xpob modules import")
    cmds = [[str(p)] for p in sorted((ROOT / "pipeline").glob("*.py")) if p.name != "09c_template_labels.py"]
    cmds += [["-m", "xpob." + m] for m in ("fit", "select", "stack", "diagnostics", "hotpass")]
    for c in cmds:
        r = subprocess.run([sys.executable, "-W", "ignore", *c, "-h"], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, f"{' '.join(c)} -h failed:\n{r.stderr[-2000:]}"
    print(f"{len(cmds)} command lines answer --help")
    keys = set.union(*(set(v) for v in xio.RELEASES.values()))
    for rel, v in xio.RELEASES.items():
        assert set(v) == keys, (rel, keys ^ set(v))
        fit_defaults(rel)                       # the release's fit options are FitConfig fields
    print(f"registry: {len(xio.RELEASES)} release(s), {len(keys)} keys")
    print("smoke test passed")


if __name__ == "__main__":
    main()
