"""
Step 6: extinction E (in Zhang, Green & Rix 2023 units) and its uncertainty
for every star, from the first applicable 3D/2D dust map:

    d < 69 pc                        ZeroNearby    E = 0, sigma = 0.01
    69 pc <= d <= 1.25 kpc           Edenhofer23   native ZGR23 units
    otherwise                        Bayestar19    (reliable, converged)
    otherwise, in DECaPS footprint   DECaPS        (reliable, converged, not infilled)
    otherwise                        SFD

Map units are converted with xpob.io.map_to_E: A_V = R(540 nm) E = 2.779 E and
A_V = 2.74 E_B19, 3.32 E_DC, 2.74 E_SFD, so E = 0.986 E_B19, 1.195 E_DC, 0.986 E_SFD,
sigma_SFD = 0.01 (step 6c adds a fractional floor).
Bayestar19/DECaPS: E = median and sigma = std (ddof=1) of the released posterior samples
(5 per pixel and distance; half the 16-84% range of 5 samples is ~27% low).

Distances: the median of the EDSD posterior (step 5, pipeline/05_edsd_distance.py).
used_inverse_parallax (always False) is kept for the table format (step 6c carries it).

    python pipeline/06_query_extinction.py --release r31 [--overwrite]

Output: product("extinction_step6")
        (source_id, E_param, E_param_error, dust_map, distance_used_pc, used_inverse_parallax)
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DECAPS_WINDOWS = 64   # DECaPS queried in pixel-index windows (bounded RAM; see decaps())
# dust_map values, sorted ("" = not yet assigned); checkpoints store their index
MAP_NAMES = np.array(sorted(["", "Bayestar19", "DECaPS", "Edenhofer23", "SFD", "ZeroNearby"]))
from xpob import io as xio      # noqa: E402


def sample_stats(samples):
    """(N, n_samples) map samples -> (median, std with ddof=1). The median is np.nanpercentile(.., 50), as
    dustmaps' percentile mode, so E equals that mode's value."""
    smp = np.asarray(samples, float)
    return np.nanpercentile(smp, 50, axis=1), np.std(smp, axis=1, ddof=1)


def main():
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    OUT = xio.product("extinction_step6", args.release)
    if OUT.exists() and not args.overwrite:
        raise SystemExit(f"{OUT} exists; pass --overwrite to replace it")

    meta = Table.read(xio.product("query", args.release))
    meta.sort("source_id")
    dist = Table.read(xio.product("distances", args.release))
    dist.sort("source_id")
    C, sfd_sigma = xio.map_to_E(args.release)          # map units -> E
    print("conversions:", {k: round(v, 5) for k, v in C.items()}, flush=True)

    assert np.array_equal(np.asarray(meta["source_id"]), np.asarray(dist["source_id"]))
    d, used_plx = np.asarray(dist["r_med"], float), np.zeros(len(meta), bool)
    coords = SkyCoord(ra=meta["ra"].data * u.deg, dec=meta["dec"].data * u.deg,
                      distance=d * u.pc, frame="icrs")
    n = len(meta)
    E = np.full(n, np.nan)
    sig = np.full(n, np.nan)
    src = np.full(n, "", dtype="<U20")

    def query(q, idx, chunk=2_000_000, **kw):
        """q(coords[idx], **kw) in chunks (~10^8 stars). With
        return_flags, returns (values, flags) with the flag structured arrays
        concatenated."""
        out = [q(coords[idx[c0:c0 + chunk]], **kw) for c0 in range(0, len(idx), chunk)]
        if kw.get("return_flags"):
            return (np.concatenate([np.asarray(v, float) for v, _ in out]),
                    np.concatenate([f for _, f in out]))
        return np.concatenate([np.asarray(v, float) for v in out])

    def assign(idx, e, s, ok, name):
        E[idx[ok]], sig[idx[ok]], src[idx[ok]] = e[ok], s[ok], name
        print(f"{name:12s} {ok.sum():>10,}", flush=True)

    # Checkpoint after each map: a crash (e.g. out of memory while loading
    # DECaPS) reruns only the unfinished maps. Removed once OUT is written.
    ckpt = OUT.with_name(OUT.stem + ".ckpt.npz")
    done = []
    if ckpt.exists():
        with np.load(ckpt) as c:
            if np.array_equal(c["source_id"], np.asarray(meta["source_id"], np.int64)):
                E[:], sig[:], done = c["E"], c["sig"], list(c["done"])
                src[:] = np.asarray(MAP_NAMES)[c["src_code"]]
                print(f"resumed from {ckpt.name}: {done} done", flush=True)

    def stage(name, fn):
        if name in done:
            return
        fn()
        done.append(name)
        code = np.searchsorted(MAP_NAMES, src).astype(np.int8)   # ~2 GB for 94M stars, not 9
        np.savez(ckpt, source_id=np.asarray(meta["source_id"], np.int64), E=E, sig=sig,
                 src_code=code, done=np.array(done))
        gc.collect()

    def nearby():          # negligible dust
        idx = np.where(d < 69)[0]
        assign(idx, np.zeros(len(idx)), np.full(len(idx), 0.01), np.ones(len(idx), bool), "ZeroNearby")

    def edenhofer():       # Edenhofer23 (ZGR23 units), 69 pc - 1.25 kpc
        import dustmaps.edenhofer2023
        dustmaps.edenhofer2023.fetch(fetch_samples=True)
        from dustmaps.edenhofer2023 import Edenhofer2023Query
        q = Edenhofer2023Query(integrated=True, load_samples=True)
        idx = np.where((d >= 69) & (d <= 1250))[0]
        e = query(q, idx, mode="mean")
        s = query(q, idx, mode="std")
        assign(idx, e, s, np.isfinite(e) & np.isfinite(s) & (e >= 0) & (s >= 0), "Edenhofer23")

    def bayestar():
        from dustmaps.bayestar import BayestarQuery
        q = BayestarQuery(max_samples=100, version="bayestar2019")
        idx = np.where(np.isnan(E))[0]
        smp, fl = query(q, idx, mode="samples", return_flags=True)
        med, sd = sample_stats(smp)
        del smp
        e, s = C["Bayestar19"] * med, C["Bayestar19"] * sd
        assign(idx, e, s, np.isfinite(e) & np.isfinite(s) & (e >= 0) & (s >= 0)
               & fl["reliable_dist"] & fl["converged"], "Bayestar19")

    def decaps():
        # Query only in-footprint sources: out-of-footprint ones get
        # pix_idx == -1, which breaks DECaPSQueryLite's contiguous bulk load.
        import dustmaps.decaps
        dustmaps.decaps.fetch()
        from dustmaps.decaps import DECaPSQueryLite
        q = DECaPSQueryLite(contiguous=True)
        idx = np.where(np.isnan(E))[0]
        gal = coords[idx].galactic
        pix = q._find_data_idx(gal.l.deg, gal.b.deg)
        idx, pix = idx[pix != -1], pix[pix != -1]
        if len(idx) == 0:          # no star in the footprint (small subsets)
            print(f"{'DECaPS':12s} {0:>10,}", flush=True)
            return
        # contiguous=True loads the map rows between a call's min and max
        # pixel index. 2M-star chunks in source_id order spanned most of the
        # map (samples + mean ~74 GB in RAM). Query in DECAPS_WINDOWS windows of the sorted pixel
        # index instead: each loads ~1/64 of the map (~1 GB), every pixel once.
        order = np.argsort(pix, kind="stable")
        idx, pix = idx[order], pix[order]
        bounds = np.searchsorted(pix, np.linspace(pix.min(), pix.max() + 1, DECAPS_WINDOWS + 1))
        med, sd = np.empty(len(idx)), np.empty(len(idx))
        fl = None
        for w0, w1 in zip(bounds[:-1], bounds[1:]):
            if w1 > w0:
                sw, fw = query(q, idx[w0:w1], mode="samples", return_flags=True)
                med[w0:w1], sd[w0:w1] = sample_stats(sw)
                fl = np.empty(len(idx), fw.dtype) if fl is None else fl
                fl[w0:w1] = fw
        e, s = C["DECaPS"] * med, C["DECaPS"] * sd
        assign(idx, e, s, np.isfinite(e) & np.isfinite(s) & (e >= 0) & (s >= 0)
               & fl["reliable_dist"] & fl["converged"] & ~fl["infilled"], "DECaPS")

    def sfd():             # last resort
        from dustmaps.sfd import SFDQuery
        idx = np.where(np.isnan(E))[0]
        sfd = query(SFDQuery(), idx)
        e, s = C["SFD"] * sfd, sfd_sigma(sfd)
        assign(idx, e, s, np.isfinite(e) & (e >= 0), "SFD")

    for name, fn in (("nearby", nearby), ("edenhofer", edenhofer), ("bayestar", bayestar),
                     ("decaps", decaps), ("sfd", sfd)):
        stage(name, fn)

    assert np.all(np.isfinite(E)) and np.all(E >= 0) and np.all(sig >= 0)
    t = Table({"source_id": np.asarray(meta["source_id"], np.int64), "E_param": E,
               "E_param_error": sig, "dust_map": src, "distance_used_pc": d,
               "used_inverse_parallax": used_plx})
    t.meta["MAPSIG"] = "Edenhofer23: std of samples; Bayestar19/DECaPS: std (ddof=1) of the samples; SFD: rule"
    t.write(OUT, serialize_meta=True, compression="lzf", overwrite=args.overwrite)
    ckpt.unlink(missing_ok=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
