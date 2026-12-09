"""
xpob.templates.template_at on a synthetic 3x3 grid (CPU, no data needed): the cell lookup, the covariance
kappa_0 diag(f) F diag(f), and the linear interpolation (exact at a label, convex inside a triangle).

    python tests/test_templates.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def synthetic_grid(path):
    from astropy.table import Table
    rng = np.random.default_rng(1)
    c, m = np.meshgrid([-0.3, -0.2, -0.1], [-2.0, -1.0, 0.0])
    c, m = c.ravel(), m.ravel()
    n, L = len(c), 60
    flux = np.exp(-(c[:, None] + 0.4) * np.linspace(0, 2, L)[None, :]) * 10 ** (-0.4 * m[:, None])
    A = rng.normal(size=(n, L, 3)) * 0.05
    sf = (A @ A.transpose(0, 2, 1)).astype(np.float32)
    mf = (np.eye(L)[None] * 1e-4 * np.ones(n)[:, None, None]).astype(np.float32)
    t = Table({"bp_rp": c, "mg": m, "bp_rp_bin": c, "mg_bin": m, "bp_rp_width": np.full(n, 0.1),
               "mg_width": np.full(n, 1.0), "mean_flux": flux, "count": np.full(n, 50.0),
               "scatter_frac": sf, "mean_cov_frac": mf, "kappa": np.full(n, 0.02)})
    t.write(path, path="data", serialize_meta=True)
    return t


def main():
    from xpob import io as xio
    from xpob.templates import KAPPA0, template_at
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "grid.h5"
        t = synthetic_grid(p)
        flux, _, F = xio.load_ms_grid(p)
        r = template_at(-0.21, -0.95, grid=p)
        assert r["index"] == 4 and r["inside"]                            # the centre cell
        assert np.allclose(r["cov"], KAPPA0 * flux[4][:, None] * F[4] * flux[4][None, :])
        assert np.all(np.linalg.eigvalsh(r["cov"]) > -1e-9 * np.abs(r["cov"]).max())
        o = template_at(0.5, -1.0, grid=p)                                # outside every cell: nearest cell
        assert o["index"] == 5 and not o["inside"]
        for j in range(len(t)):                                           # at a label: that template
            lj = template_at(t["bp_rp"][j], t["mg"][j], grid=p, method="linear")
            assert np.allclose(lj["flux"], flux[j], rtol=1e-12), j
        l = template_at(-0.25, -1.5, grid=p, method="linear")
        assert np.isclose(l["weights"].sum(), 1) and np.all(l["weights"] >= -1e-12)
        lo, hi = flux[l["index"]].min(0), flux[l["index"]].max(0)
        assert np.all((l["flux"] >= lo * (1 - 1e-12)) & (l["flux"] <= hi * (1 + 1e-12)))
        x = template_at(1.0, 5.0, grid=p, method="linear")                # outside the hull: falls back to cell
        assert x["method"].startswith("cell")
    print("template_at: cell lookup, covariance, linear interpolation pass")


if __name__ == "__main__":
    main()
