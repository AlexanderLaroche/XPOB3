"""
Tests for the MS template grid steps (pipeline/09_ms_grid.py, 09b_kappa_calibration.py).

    python tests/test_ms_grid.py          (from the repo root; CPU, synthetic data)

1. merge_cells_2d: a partition of the cells (every cell exactly once, nothing dropped),
   every group >= n_min, deterministic, and the identity when every cell already has n_min.
   Merges join CMD neighbours: no group spans more than a few cells in either direction on a
   smooth synthetic MS. The hot n_min keeps more hot groups; the scatter cap replaces an outlier.
2. template_covariances on merged groups is PSD and finite.
3. 09b grid_members reads the step-9 sidecar <grid>.members.npy.
4. 09b calibrate: kappa at the floor where chi2 is already below target, interpolated in between.
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S9 = _load("step9", "09_ms_grid.py")
S9B = _load("step9b", "09b_kappa_calibration.py")
from xpob.holdout import box_edges  # noqa: E402
S9.C_EDGES, S9.M_EDGES = box_edges((-0.6, 1.008, -7.0, 4.0))      # the cell box (set by step 9's main)
NM = len(S9.M_EDGES) - 1
CW, MW = S9.C_EDGES[1] - S9.C_EDGES[0], S9.M_EDGES[1] - S9.M_EDGES[0]


def synthetic_cells(rng, L=6, scale=1.0):
    """Fine cells along a mock MS (colour 0.012-mag cells, M_G 0.1-mag rows), counts falling
    toward the bright blue end, with per-cell sums like accumulate()."""
    ic, im, n = [], [], []
    for row in range(30, 90):                       # M_G -4 .. +2
        c0 = 10 + (row - 30) * 0.6                  # MS ridge moves redward with M_G
        for k in range(-3, 4):
            c = int(round(c0 + k))
            lam = scale * np.exp((row - 30) / 15.0) * np.exp(-0.5 * (k / 1.5) ** 2)
            cnt = rng.poisson(lam)
            if cnt > 0:
                ic.append(c), im.append(row), n.append(cnt)
    ic, im, n = map(np.asarray, (ic, im, n))
    order = np.argsort(ic * NM + im)
    ic, im, n = ic[order], im[order], n[order].astype(float)
    used = ic * NM + im
    c = S9.C_EDGES[ic] + CW / 2 + rng.uniform(-0.3, 0.3, len(n)) * CW
    m = S9.M_EDGES[im] + MW / 2 + rng.uniform(-0.3, 0.3, len(n)) * MW
    f = np.abs(rng.normal(1.0, 0.01, (len(n), L))) * n[:, None]
    ff = np.einsum("ki,kj->kij", f, f) / n[:, None, None] * 1.0001 + 1e-6 * np.eye(L)
    S = {"n": n, "f": f, "ff": ff, "C": 1e-7 * np.eye(L)[None].repeat(len(n), 0) * n[:, None, None],
         "bp_rp": c * n, "mg": m * n}
    return used, S


def test_merge_2d():
    rng = np.random.default_rng(3)
    used, S = synthetic_cells(rng)
    for n_min in (6, 25, 60):
        g = S9.merge_cells_2d(used, S, n_min)
        flat = np.sort(np.concatenate(g))
        assert np.array_equal(flat, np.arange(len(used))), "not a partition"
        cnt = np.array([S["n"][x].sum() for x in g])
        assert cnt.min() >= n_min, (n_min, cnt.min())
        assert cnt.sum() == S["n"].sum()
        assert g == S9.merge_cells_2d(used, S, n_min), "not deterministic"
        span_c = max(np.ptp(used[x] // NM) for x in g)
        span_m = max(np.ptp(used[x] % NM) for x in g)
        if n_min <= 25:   # real members reach 0.156 mag colour / 1.5 mag M_G at the bright end
            assert span_c <= 13 and span_m <= 15, (n_min, span_c, span_m)
        print(f"1. 2D merge n_min={n_min}: {len(used)} cells -> {len(g)} groups, min {cnt.min():.0f}, "
              f"max span {span_c} colour / {span_m} M_G cells")
    dense = dict(S, n=np.maximum(S["n"], 30.0))
    g = S9.merge_cells_2d(used, dense, 25)
    assert len(g) == len(used), "dense cells must stay single"
    print("1b. 2D merge is the identity when every cell has n_min")
    return used, S


def test_recipe(used, S):
    """hot n_min, scatter cap, box edges."""
    hot = -0.30
    g = S9.merge_cells_2d(used, S, 25, n_min_hot=10, hot_colour=hot)
    col = np.array([S["bp_rp"][x].sum() / S["n"][x].sum() for x in g])
    cnt = np.array([S["n"][x].sum() for x in g])
    assert np.all(cnt[col >= hot] >= 25) and np.all(cnt >= 10)
    assert len(g) >= len(S9.merge_cells_2d(used, S, 25)), "hot n_min must not reduce the template count"
    rng = np.random.default_rng(5)
    L = 6
    shape = np.array([np.eye(L) * 1e-4 * rng.uniform(0.9, 1.1) for _ in range(9)])
    shape[4] *= 20.0                                    # one outlier among CMD neighbours
    c = np.array([0.0, 0.01, 0.02, -0.01, 0.0, 0.01, -0.02, 0.02, 0.0])
    m = np.array([0.0, 0.1, -0.1, 0.0, 0.05, -0.05, 0.1, 0.0, -0.1])
    out, capped = S9.cap_scatter(shape, c, m, np.full(9, 30.0), 3.0)
    assert capped == [4] and np.trace(out[4]) < 2 * np.median(np.trace(shape, axis1=1, axis2=2))
    ce, me = box_edges((-0.6, 1.008, -7.0, 4.0))
    assert len(ce) == 135 and len(me) == 111 and abs(ce[100] - 0.6) < 1e-9 and abs(me[100] - 3.0) < 1e-9
    print(f"1c. recipe: hot n_min 10 gives {len(g)} groups; scatter cap replaces the outlier; box edges ok")


def test_covariances(used, S):
    A = np.linspace(1.5, 0.5, S["f"].shape[1])
    g = S9.merge_cells_2d(used, S, 25)
    shape, mean = S9.template_covariances(S, g, A)
    assert np.all(np.isfinite(shape)) and np.all(np.isfinite(mean))
    ev = np.linalg.eigvalsh(shape)
    assert ev.min() > -1e-12, ev.min()
    print(f"2. template covariances on {len(g)} merged groups finite and PSD")


def test_grid_members_sidecar():
    with tempfile.TemporaryDirectory() as d:
        raw = Path(d) / "grid_x.h5"
        raw.write_bytes(b"")
        ids = np.array([5, 3, 9], np.int64)
        np.save(raw.with_suffix(".members.npy"), ids)
        got, src = S9B.grid_members(raw)
        assert np.array_equal(got, ids) and src == "grid_x.members.npy"
    print("3. 09b uses the step-9 members sidecar")


def test_calibrate():
    kappas = np.array([0.02, 0.05, 0.1, 0.2])
    meds = np.array([[40., 70., 120.], [35., 57.3, 90.], [30., 50., 70.], [25., 45., 60.]])
    k = S9B.calibrate(meds, kappas, 0.02)
    assert k.shape == (3,) and np.all(k >= 0.02) and k[2] > k[1] > k[0] >= 0.02
    print(f"4. calibrate: {np.round(k, 4)}")


if __name__ == "__main__":
    used, S = test_merge_2d()
    test_recipe(used, S)
    test_covariances(used, S)
    test_grid_members_sidecar()
    test_calibrate()
    print("all passed")
