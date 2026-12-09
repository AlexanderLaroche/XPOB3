"""
Step 8: select the single-main-sequence stars that build the MS template grid.

Dereddened CMD (1/parallax distances), MS band from MIST [Fe/H]=0 tracks
(1-30 Msun, ZAMS -> TAMS), plus astrometric single-star cuts (release registry
ms_mask_*): non_single_star == 0, RUWE < 1.4 and parallax S/N > 10, except
S/N > 5 where M_G,0 < -3 (bright members are distant and scarce; their cells are wide anyway).

Band extinctions of the members: the spectrum of the MS templates nearest in
(BP-RP)_0 (xpob.bands.band_extinctions_sed_iter, iterated from the flat-F_lam
colour), from the product "extinction_params" E, and the SED library of
--sed-grid (default: the release's grid). Step 9 dereddens the member spectra
with the same E, so labels and spectra share it. Steps 8 and 9 are iterated,
grid -> SED library -> members, until the template labels settle (step 8b;
pipeline/run_grid.sh). The first iteration, before any grid exists, uses the
step-7 band extinctions (--sed-grid none).

    python pipeline/08_ms_mask.py --release r31 [--sed-grid PATH|none] [--out ...]

Output columns: source_id, SINGLE_MS, BP_RP_0, M_G_0.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402
from xpob.cmd import dereddened_cmd, in_ms_band, mist_ms_edges, parallax_distance  # noqa: E402


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--out", default=None, help="default: the release's ms_mask")
    ap.add_argument("--sed-grid", default=None,
                    help="MS grid whose templates give the member SEDs (default: the release's ms_grid); "
                         "'none': the step-7 band extinctions (first iteration)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    rel = xio.RELEASES[args.release]
    out = Path(args.out) if args.out else xio.product("ms_mask", args.release)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    def load(name):
        t = Table.read(xio.product(name, args.release))
        t.sort("source_id")
        return t
    meta = load("xp_metadata")
    # distances and A_X cover every queried star; keep meta's
    sid = np.asarray(meta["source_id"])
    dist = xio.subset_rows(load("distances"), sid)
    sed_grid = None
    if args.sed_grid != "none":
        from xpob.bands import band_extinctions_sed_iter
        E = np.asarray(xio.subset_rows(load("extinction_params"), sid)["E_param"], float)
        sed_grid = Path(args.sed_grid) if args.sed_grid else xio.product("ms_grid", args.release)
        bp_rp = (np.asarray(meta["phot_bp_mean_mag"], float) - np.asarray(meta["phot_rp_mean_mag"], float))
        A_X = Table({"source_id": sid, **band_extinctions_sed_iter(
            E, bp_rp, xio.product("extinction_curve", args.release), sed_grid, progress=True)})
    else:
        A_X = xio.subset_rows(load("A_X"), sid)

    # template members need precise distances (the release's parallax over its external error)
    ruwe_max = rel["ms_mask_ruwe"]
    snr_min = rel["ms_mask_snr"]
    mg_bright, snr_bright = rel["ms_mask_snr_bright"]
    d, good_plx = parallax_distance(meta, dist, 5.0, rel["plx_col"], rel["plx_err_col"])
    bp_rp0, mg0 = dereddened_cmd(meta, d, A_X)
    snr = np.asarray(meta[rel["plx_col"]], float) / np.asarray(meta[rel["plx_err_col"]], float)
    need = np.full(len(snr), snr_min)
    need[mg0 < mg_bright] = snr_bright
    good_plx = good_plx & (snr > need)
    edges = mist_ms_edges(ROOT / "data/mist_data/MIST_eep_FEH0")
    single = (good_plx & (np.asarray(meta["ruwe"], float) < ruwe_max)
              & (np.asarray(meta["non_single_star"]) == 0))

    t = Table({"source_id": np.asarray(meta["source_id"], np.int64),
               "SINGLE_MS": single & in_ms_band(bp_rp0, mg0, edges),
               "BP_RP_0": bp_rp0, "M_G_0": mg0})
    t.meta.update({"RELEASE": args.release, "PLXCOL": rel["plx_col"],
                   "DIST": "1/parallax", "SNR_MIN": snr_min,
                   "SNRBRT": f"S/N > {snr_bright} at M_G,0 < {mg_bright}",
                   "RUWE_MAX": ruwe_max,
                   "AXSRC": f"MS-template SED ({sed_grid.name}), extinction_params E" if sed_grid else "product A_X",
                   "NSS": "non_single_star == 0", "TRACKS": "MIST v1.2 [Fe/H]=0, 1-30 Msun",
                   "N_FULL": int(t["SINGLE_MS"].sum()),
                   "MG_TOP": float(np.min(edges["tams_mg"]))})
    t.write(out, serialize_meta=True, compression="lzf", chunks=True, overwrite=args.overwrite)
    print(f"wrote {out}: {t.meta['N_FULL']:,} members; brightest TAMS M_G = {t.meta['MG_TOP']:.2f}")


if __name__ == "__main__":
    main()
