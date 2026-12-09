"""Distances, dereddened CMD positions and MIST main-sequence edges."""

from pathlib import Path

import numpy as np


def parallax_distance(meta, dist, snr_min, plx_col, err_col, dist_col="r_med"):
    """
    Distance in pc: 1/parallax where parallax S/N > snr_min, else the
    fallback distance column of `dist` (step 5's EDSD r_med). Returns
    (d, used_parallax). Tables must be row-aligned.
    """
    assert np.array_equal(np.asarray(meta["source_id"]), np.asarray(dist["source_id"]))
    d = np.asarray(dist[dist_col], dtype=float).copy()
    plx = np.asarray(meta[plx_col], dtype=float)
    eplx = np.asarray(meta[err_col], dtype=float)
    good = (np.isfinite(plx) & np.isfinite(eplx) & (plx > 0) & (eplx > 0)
            & (plx / np.where(eplx > 0, eplx, 1.0) > snr_min))
    d[good] = 1e3 / plx[good]
    return d, good


def dereddened_cmd(meta, d, A_X):
    """(BP-RP)_0 and M_G,0 from Gaia photometry, distance d (pc) and band extinctions."""
    assert np.array_equal(np.asarray(meta["source_id"]), np.asarray(A_X["source_id"]))
    bp_rp0 = (np.asarray(meta["phot_bp_mean_mag"], float) - np.asarray(meta["phot_rp_mean_mag"], float)
              - (np.asarray(A_X["A_BP"], float) - np.asarray(A_X["A_RP"], float)))
    mg0 = (np.asarray(meta["phot_g_mean_mag"], float) - 5 * np.log10(d / 10)
           - np.asarray(A_X["A_G"], float))
    return bp_rp0, mg0


def _read_mist(path):
    """MIST .eep.cmd file -> DataFrame; column names are on the last '#' line."""
    import pandas as pd
    comments = [ln for ln in open(path) if ln.startswith("#")]
    return pd.read_csv(path, comment="#", names=comments[-1].split()[1:], sep=r"\s+")


def mist_ms_edges(track_dir):
    """
    ZAMS and TAMS points (BP-RP, M_G) of every MIST track in track_dir:
    ZAMS = first point with phase == 0, TAMS = brightest phase-0 point (stars
    brighten along the MS). Tracks are cut at the first point with BP-RP >= 1.
    Returns dict of arrays sorted by ZAMS M_G.
    """
    zams, tams = [], []
    for f in sorted(Path(track_dir).glob("*.track.eep.cmd")):
        t = _read_mist(f)
        t = t[t["phase"] > -1]                                  # drop pre-MS
        bp_rp = t["Gaia_BP_EDR3"].to_numpy() - t["Gaia_RP_EDR3"].to_numpy()
        mg = t["Gaia_G_EDR3"].to_numpy()
        phase = t["phase"].to_numpy()
        red = np.nonzero(bp_rp >= 1.0)[0]
        stop = red[0] if len(red) else len(bp_rp)
        ms = np.nonzero(phase[:stop] == 0)[0]
        zams.append((bp_rp[ms[0]], mg[ms[0]]))
        k = ms[np.argmin(mg[ms])]
        tams.append((bp_rp[k], mg[k]))
    zams, tams = np.array(zams), np.array(tams)
    o = np.argsort(zams[:, 1])
    return {"zams_bp_rp": zams[o, 0], "zams_mg": zams[o, 1],
            "tams_bp_rp": tams[o, 0], "tams_mg": tams[o, 1]}


def in_ms_band(bp_rp0, mg0, edges):
    """Stars in the main-sequence band: between the ZAMS and the TAMS (edges linearly extrapolated beyond
    the tracks), below the brightest TAMS."""
    from scipy.interpolate import interp1d
    top = mg0 > np.min(edges["tams_mg"])
    lo = interp1d(edges["zams_mg"], edges["zams_bp_rp"], fill_value="extrapolate")(mg0)
    hi = interp1d(edges["tams_mg"], edges["tams_bp_rp"], fill_value="extrapolate")(mg0)
    return (bp_rp0 > lo) & (bp_rp0 < hi) & top
