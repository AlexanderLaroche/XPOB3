"""
Step 7g: member-only XP targets that extend the MS template grid's faint edge to M_G,0 = 3.
The step-7b cut M_G,0(r_hi) < 2.0 would end the grid near M_G,0 2.4, and the secondaries of
binaries would pile up at that edge.

These stars are template-member candidates only: they are NOT 7b candidates and never enter the fit
sample. The selection mirrors step 8 (members) and 7d (cap), on the release's own inputs:

    pool    query stars not in product("candidates"), E_param (step 6c) < ms_grid_emax,
            RUWE < ms_mask_ruwe, parallax / error (release columns) > ms_mask_snr,
            1/parallax distance, A_X (step 7): (BP-RP)_0 in [C_LO, C_HI], M_G,0 < MG_HI,
            inside the MIST ZAMS->TAMS band (xpob.cmd.in_ms_band) for some M_G,0 shift within
            +-BAND_SLACK. Defaults 3.1 / 0.65 / 0.15: step 8 uses SED band extinctions, which for
            A/F stars are 0.24-0.31 mag smaller in A_G than the 20 kK blackbody at E = 1; leftovers
            are caught by 8c (members without spectra)
    cap     MEMBER_CAP per step-9 fine cell, ranked by hash_u64(source_id, CAP_SEED) together with the
            current members in that cell (--members mask, SINGLE_MS); new stars below the cap are kept
    meta    all step-1 columns from the Gaia archive (07b's fetch); non_single_star != 0 dropped

    python pipeline/07g_member_targets.py --release r31 --members MASK.h5 \
        [--mg-hi 3.1 --c-hi 0.65 --band-slack 0.15] [--workers 4]

Outputs: product("member_targets") (sorted source_ids, after the nss cut) and product("xp_metadata") =
product("xp_metadata_candidates") + the new rows, with a bool column member_only. N checks: base rows
kept, targets all present, no overlap with the candidates.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                      # noqa: E402
from xpob.holdout import cap_per_cell, fine_cell, grid_edges  # noqa: E402
from xpob.tables import read_columns as rd   # noqa: E402

MEMBER_CAP = 2000
CAP_SEED = 7        # as 7d


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m          # so worker processes can pickle its functions (07b's _fetch) by name
    spec.loader.exec_module(m)
    return m


def main():
    from astropy.table import Table
    from xpob.cmd import in_ms_band, mist_ms_edges

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--members", required=True, help="current step-8 mask (SINGLE_MS) for the cap ranking")
    ap.add_argument("--mg-hi", type=float, default=3.1)
    ap.add_argument("--c-lo", type=float, default=-0.6)
    ap.add_argument("--c-hi", type=float, default=0.65)
    ap.add_argument("--band-slack", type=float, default=0.15,
                    help="in the MS band for an M_G,0 shift within +-slack (blackbody vs step 8's SED A_X)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    out_t = xio.product("member_targets", a.release)
    out_m = xio.product("xp_metadata", a.release)
    base_m = xio.product("xp_metadata_candidates", a.release)
    for p in (out_t, out_m):
        if p.exists():
            raise SystemExit(f"{p} exists")
    b7 = _load("b7", "07b_candidates.py")

    q = rd(xio.product("query", a.release), ["source_id", rel["plx_col"], rel["plx_err_col"], "ruwe", "emax_sfd",
                                              "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"])
    ax = rd(xio.product("A_X", a.release), ["source_id", "A_G", "A_BP", "A_RP"])
    e = rd(xio.product("extinction_params", a.release), ["source_id", "E_param"])
    sid = q["source_id"].astype(np.int64)
    assert np.array_equal(sid, ax["source_id"]) and np.array_equal(sid, e["source_id"]), "tables not row-aligned"
    cand = np.asarray(rd(xio.product("candidates", a.release), ["source_id"])["source_id"], np.int64)
    plx, eplx = q[rel["plx_col"]].astype(float), q[rel["plx_err_col"]].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = plx / eplx
        d = 1000.0 / np.where(plx > 0, plx, np.nan)
        c0 = q["phot_bp_mean_mag"] - q["phot_rp_mean_mag"] - (ax["A_BP"] - ax["A_RP"])
        mg = q["phot_g_mean_mag"] - 5 * np.log10(d / 10) - ax["A_G"]
    pool = ((snr > rel["ms_mask_snr"]) & (q["ruwe"] < rel["ms_mask_ruwe"]) & (e["E_param"] < rel["ms_grid_emax"])
            & (c0 >= a.c_lo) & (c0 <= a.c_hi) & (mg < a.mg_hi) & np.isfinite(mg) & ~np.isin(sid, cand))
    edges = mist_ms_edges(ROOT / "data/mist_data/MIST_eep_FEH0")
    band = np.zeros(len(sid), bool)
    for dm in (-a.band_slack, 0.0, a.band_slack):
        band |= in_ms_band(c0, mg + dm, edges)
    pool &= band
    print(f"pool: {pool.sum():,} non-candidate stars in the MS band, M_G,0 < {a.mg_hi}, "
          f"(BP-RP)_0 [{a.c_lo}, {a.c_hi}], band slack +-{a.band_slack} mag", flush=True)

    # cap per step-9 fine cell (the release's box), ranked together with the current members
    ce, me = grid_edges(a.release)
    m = rd(a.members, ["source_id", "SINGLE_MS", "BP_RP_0", "M_G_0"])
    m = m[m["SINGLE_MS"]]
    # slack-zone stars (beyond the box edges with the blackbody A_X) are ranked in the edge cells
    eps = 1e-6
    cell_n = fine_cell(np.minimum(c0[pool], ce[-1] - eps), np.minimum(mg[pool], me[-1] - eps), ce, me)
    cell_m = fine_cell(m["BP_RP_0"].astype(float), m["M_G_0"].astype(float), ce, me)
    s_all = np.r_[sid[pool], m["source_id"].astype(np.int64)]
    is_new = np.r_[np.ones(pool.sum(), bool), np.zeros(len(m), bool)]
    keep = cap_per_cell(s_all, np.r_[cell_n, cell_m], MEMBER_CAP, CAP_SEED) & is_new
    new = np.sort(s_all[keep])
    print(f"cap {MEMBER_CAP}/cell with {(cell_m >= 0).sum():,} current members: {len(new):,} new member-only "
          f"targets ({(cell_n < 0).sum():,} pool stars outside the grid cells)", flush=True)

    # metadata: archive fetch (07b), non_single_star cut
    print("metadata:", flush=True)
    extra = b7.fetch_metadata(new, out_m.with_name(out_m.stem + "_batches"), q,
                              (rel["plx_col"], rel["plx_err_col"]), a.workers)
    nss = np.asarray(extra["non_single_star"]) == 0
    extra = extra[nss]
    print(f"non_single_star == 0: {nss.sum():,} of {len(nss):,}", flush=True)

    base = Table.read(base_m)
    n_base = len(base)
    t = b7.append_rows(base, extra, flag="member_only")
    t.meta["MEMBONLY"] = (f"07g: {len(extra):,} member-only rows (M_G,0 < {a.mg_hi}, cap {MEMBER_CAP}/cell, "
                          f"mask {Path(a.members).name})")
    targets = np.sort(np.asarray(extra["source_id"], np.int64))
    np.save(out_t, targets)
    tmp = out_m.with_suffix(".part.h5")
    t.write(tmp, serialize_meta=True, compression="lzf", chunks=True, overwrite=True)
    tmp.rename(out_m)
    print(f"wrote {out_t} ({len(targets):,}) and {out_m} ({len(t):,} rows = {n_base:,} + {len(extra):,})",
          flush=True)


if __name__ == "__main__":
    main()
