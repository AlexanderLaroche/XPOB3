"""
Step 9p: member cache of the rejection grid -- the spectra of every template member, kept per member.

Step 9 sums member spectra per fine cell in one pass over the XP file. The rejection grid (step 9r) rebuilds
templates many times from different member subsets, so this step reads the XP file once and keeps each
member's spectrum and covariance (xpob.gridlib reads them back).

Members are step 9's: step-8 SINGLE_MS stars of the mask with an XP spectrum, E below the release's
ms_grid_emax and labels ((BP-RP)_0, M_G,0) inside the release's ms_grid_box. Each member also gets its
step-11 half (xpob.holdout.split_halves over all SINGLE_MS stars with spectra, seed 0, as step 11), so step 9r
can build the half-A grid of the held-out null.

Inputs: the mask, XP spectra, parallaxes (the release's plx_col) and E (E_param) of the template members.
Each comes from the release's ms_member_inputs (a dict with any of mask, xp_processed, xp_metadata,
extinction_params), else from the release's own product (ms_mask for the mask); the options below override
both. For r3.3 the members are r3.1's (single_ms_r3b_it1, xp_processed_r3b, xp_metadata_r3b) with the E of the
r3 extinction table (extinction_params_r3.h5) that the r3.1 template grid was built with -- not r3.3's fit
prior.

    python pipeline/09p_member_cache.py --release r33 [--out CACHE.h5] [--mask ...] [--xp-file ...]
        [--metadata ...] [--extinction ...] [--overwrite]

Output (HDF5, rows in XP-file order): source_id, cell (ic * nm + im), half_step11 (0 = A), bp_rp0, mg0, plx, E,
flux (N, 60) and cov_tri (N, 1830; upper triangle in np.triu_indices(60) order) as observed (float32, the XP
file's values), A (the extinction curve on the XP sampling), C_EDGES, M_EDGES; attributes nc, nm, EMAX, MASK,
XP, REL. About 7.6 kB per member (12 GB for the 1.6M members of r3.3). One sequential pass over the XP file.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402
from xpob.holdout import grid_edges, split_halves  # noqa: E402

HALF_SEED = 0                       # step 11's default --seed: half A of runs/<release>/holdout_s0


def main():
    import h5py
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--mask", default=None, help="step-8 mask")
    ap.add_argument("--xp-file", default=None, help="XP spectra (xp_processed format)")
    ap.add_argument("--metadata", default=None, help="table with the members' parallaxes (xp_metadata format)")
    ap.add_argument("--extinction", default=None, help="table with the members' E_param (extinction_params format)")
    ap.add_argument("--out", default=None, help="default: the release's ms_member_cache")
    ap.add_argument("--block", type=int, default=16_384, help="XP rows per read")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    inputs = rel.get("ms_member_inputs") or {}

    def source(opt, key, product):
        return Path(opt) if opt else (ROOT / inputs[key] if inputs.get(key) else xio.product(product, a.release))
    mask_path = source(a.mask, "mask", "ms_mask")
    xpf = source(a.xp_file, "xp_processed", "xp_processed")
    meta_path = source(a.metadata, "xp_metadata", "xp_metadata")
    ext_path = source(a.extinction, "extinction_params", "extinction_params")
    if a.out is None and not rel.get("ms_member_cache"):
        raise SystemExit(f"release {a.release} has no ms_member_cache: pass --out")
    out = Path(a.out) if a.out else ROOT / rel["ms_member_cache"]
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    C_EDGES, M_EDGES = grid_edges(a.release)
    emax = rel["ms_grid_emax"]

    m = Table.read(mask_path)
    sel = np.asarray(m["SINGLE_MS"])
    sid = np.asarray(m["source_id"], np.int64)[sel]
    c, mg = np.asarray(m["BP_RP_0"], float)[sel], np.asarray(m["M_G_0"], float)[sel]
    meta = xio.read_table(meta_path, [rel["plx_col"]])
    ms = np.asarray(meta["source_id"], np.int64)
    o = np.argsort(ms)
    plx = np.asarray(meta[rel["plx_col"]], float)[o[np.searchsorted(ms[o], sid)]]
    ext = xio.read_table(ext_path, ["E_param"])
    es = np.asarray(ext["source_id"], np.int64)
    o = np.argsort(es)
    E = np.asarray(ext["E_param"], float)[o[np.searchsorted(es[o], sid)]]
    print(f"members of {mask_path.name}; spectra {xpf.name}; parallaxes {meta_path.name}; E {ext_path.name}", flush=True)
    with h5py.File(xpf, "r") as f:
        xid = f["source_id"][:]
    rows = np.searchsorted(xid, sid)
    has = (rows < len(xid)) & (xid[np.minimum(rows, len(xid) - 1)] == sid)
    nc, nm = len(C_EDGES) - 1, len(M_EDGES) - 1
    ic, im = np.digitize(c, C_EDGES) - 1, np.digitize(mg, M_EDGES) - 1
    ok = has & (E < emax) & (ic >= 0) & (ic < nc) & (im >= 0) & (im < nm)
    h11 = np.ones(len(sid), np.int8)
    in_a = split_halves(sid[has], c[has], mg[has], C_EDGES, M_EDGES, seed=HALF_SEED)
    h11[np.nonzero(has)[0][in_a]] = 0
    print(f"SINGLE_MS {sel.sum():,}; members (XP, E < {emax}, grid box): {ok.sum():,}", flush=True)
    sid, rows, c, mg, plx, E, h11 = (x[ok] for x in (sid, rows, c, mg, plx, E, h11))
    cell = (ic[ok] * nm + im[ok]).astype(np.int32)
    o = np.argsort(rows)
    sid, rows, c, mg, plx, E, h11, cell = (x[o] for x in (sid, rows, c, mg, plx, E, h11, cell))
    N = len(sid)
    iu = np.triu_indices(60)
    t0, block = time.time(), a.block
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with h5py.File(tmp, "w") as g, h5py.File(xpf, "r") as f:
        for k, v in (("source_id", sid), ("cell", cell), ("half_step11", h11), ("bp_rp0", c), ("mg0", mg),
                     ("plx", plx), ("E", E)):
            g[k] = v
        g.attrs.update({"nc": nc, "nm": nm, "EMAX": emax, "MASK": mask_path.name, "XP": Path(xpf).name,
                        "REL": a.release, "EXTINCTION": Path(ext_path).name})
        g["C_EDGES"], g["M_EDGES"] = C_EDGES, M_EDGES
        g["A"] = xio.load_extinction_curve(xio.product("extinction_curve", a.release))
        dfl = g.create_dataset("flux", (N, 60), "f4")
        dcv = g.create_dataset("cov_tri", (N, len(iu[0])), "f4")
        n_rows = f["flux"].shape[0]
        for b0 in range(0, n_rows, block):
            lo, hi = np.searchsorted(rows, [b0, b0 + block])
            if hi == lo:
                continue
            r = rows[lo:hi] - b0
            dfl[lo:hi] = f["flux"][b0:b0 + block][r]
            dcv[lo:hi] = f["flux_covariance"][b0:b0 + block][r][:, iu[0], iu[1]]
            if (b0 // block) % 50 == 0:
                print(f"  rows {b0:,}/{n_rows:,}  {(time.time() - t0) / 60:.1f} min", flush=True)
    tmp.replace(out)
    print(f"done: {N:,} members -> {out} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
