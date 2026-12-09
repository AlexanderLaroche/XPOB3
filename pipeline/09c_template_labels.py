"""
Step 9c: initial mass, fractional main-sequence age and Teff of each MS template label, the
per-template labels the fitter marginalises over its refined candidates (ms_mass_marg, ...).

Labels ((BP-RP)_0, M_G,0) of a grid are placed on the MIST v1.2 [Fe/H] = 0, v/vcrit = 0.4 tracks
(1-30 Msun, data/mist_data/MIST_eep_FEH0):

  - each track's main sequence (phase 0) runs from the ZAMS (first phase-0 point) to the TAMS of step 8
    (xpob.cmd.mist_ms_edges: the brightest phase-0 point in G, at 0.989-1.000 of the core-H-exhaustion age),
    so the end-of-MS fade, which folds back on itself in the CMD for 6-20 Msun, is left out;
  - frac_age = (t - t_ZAMS) / (t_TAMS - t_ZAMS) with that TAMS, so 0 on the ZAMS line and 1 on the TAMS line;
  - the CMD is not one-to-one in (mass, age) near the two ends of the MS: after the ZAMS each track first fades
    (by up to 0.08 mag at 8-12 Msun; back to ZAMS brightness only at frac_age 0.02-0.12), and the hook of
    1.5-15 Msun loops blueward (2 Msun: BP-RP 0.46 -> 0.22 -> 0.44) across the late MS of higher masses.
    So each track is resampled on anchored segments, as the EEP method does: ZAMS -> end of the dip (first
    point brighter than the ZAMS again), -> start of the hook (reddest point at frac_age > 0.8, or frac_age
    0.985 where there is none), -> TAMS. The first and last segments are straight lines (frac_age linear
    along them): the dip and the hook loop are dropped, i.e. a label in the overlap gets the pre-hook
    solution of the higher mass, the phase that lasts ~50x longer. The middle segment is uniform in age;
  - between neighbouring tracks, positions are interpolated linearly in log M at the same segment position, so
    the band edges are the straight ZAMS / TAMS segments of the step-8 member band (xpob.cmd.in_ms_band);
  - log M, frac_age and log Teff at each label: linear interpolation over the Delaunay triangulation of the
    mesh nodes (scipy LinearNDInterpolator); inside = within the mesh outline (1 and 30 Msun tracks, ZAMS and
    TAMS lines). Labels outside (inside = False) get the values at the nearest point of the band edge and a
    class: below the ZAMS, beyond the TAMS, above the 30 Msun track or below the 1 Msun track, with the
    distance to it in mag.
A leave-one-track-out test gives the interpolation error.

    python pipeline/09c_template_labels.py GRID.h5

Writes <GRID stem>.template_mass.npz next to the grid, row-matched to it (bp_rp, mg, mass, frac_age,
inside, edge, dist, teff, count, mg_bin, track_masses, ...). xpob.fit reads it automatically.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRACKS = ROOT / "data/mist_data/MIST_eep_FEH0"
SEG = (8, 160, 8)    # mesh nodes per track segment: ZAMS -> end of dip, -> hook start, -> TAMS
NSUB = 24            # log-mass substeps between neighbouring tracks
U_NOHOOK = 0.985     # hook-start anchor where the track has none (1, 20, 30 Msun)
EDGES = ("ZAMS", "TAMS", "M_lo", "M_hi")


def read_tracks():
    """{mass: dict(x, y, lt, u, f_tams, k1, kr)} for the MS of each MIST track, ZAMS -> step-8 TAMS;
    k1 = end of the post-ZAMS dip, kr = start of the hook."""
    from xpob.cmd import _read_mist
    out = {}
    for f in sorted(TRACKS.glob("*.track.eep.cmd")):
        t = _read_mist(f)
        t = t[t["phase"] == 0]
        x = (t["Gaia_BP_EDR3"] - t["Gaia_RP_EDR3"]).to_numpy()
        y = t["Gaia_G_EDR3"].to_numpy()
        age = t["star_age"].to_numpy()
        kb = np.argmin(y)                                   # step-8 TAMS: brightest phase-0 point
        x, y, lt, age = x[: kb + 1], y[: kb + 1], t["log_Teff"].to_numpy()[: kb + 1], age[: kb + 1]
        u = (age - age[0]) / (age[-1] - age[0])
        kf = np.argmax(np.where(u < 0.1, y, -np.inf))       # faintest point of the dip
        k1 = kf + np.argmax(y[kf:] < y[0])                  # first point brighter than the ZAMS again
        late = np.nonzero(u > 0.8)[0]
        kr = late[np.argmax(x[late])]                       # hook start: reddest late point
        if kr >= kb - 1:                                    # no hook
            kr = np.searchsorted(u, U_NOHOOK)
        out[int(f.name[:7]) / 1e4] = dict(x=x, y=y, lt=lt, u=u, k1=k1, kr=kr,
                                          f_tams=(age[-1] - age[0]) / (t["star_age"].to_numpy()[-1] - age[0]))
    return out


def resample(t):
    """Nodes (x, y, u, log Teff) along one track on the anchored segments: straight over the dip, along the
    track to the hook start, straight from there to the TAMS (the hook loop is dropped)."""
    k1, kr = t["k1"], t["kr"]
    line = lambda ka, kb, n, end: [np.linspace(t[q][ka], t[q][kb], n, endpoint=end) for q in ("x", "y", "u", "lt")]
    a = line(0, k1, SEG[0], False)
    ub = np.linspace(t["u"][k1], t["u"][kr], SEG[1], endpoint=False)
    b = [np.interp(ub, t["u"], t[q]) for q in ("x", "y", "u", "lt")]
    c = line(kr, len(t["u"]) - 1, SEG[2], True)
    return [np.r_[p, q, r] for p, q, r in zip(a, b, c)]


def build_mesh(tracks, masses=None):
    """Structured mesh: rows = log M (tracks plus NSUB substeps between neighbours), columns = segment
    position; node positions (x, y) and values (log M, u, log Teff), and its triangles."""
    masses = sorted(tracks) if masses is None else sorted(masses)
    X, Y, U, T = (np.array(v) for v in zip(*[resample(tracks[m]) for m in masses]))
    L = np.log10(masses)
    w = np.linspace(0, 1, NSUB + 1)[:-1]
    fine = lambda A: np.vstack([((1 - w)[:, None] * A[:-1, None] + w[:, None] * A[1:, None])
                               .reshape(-1, A.shape[1]), A[-1:]])
    Xm, Ym, Um, Tm = fine(X), fine(Y), fine(U), fine(T)
    lm = np.append(((1 - w)[None, :] * L[:-1, None] + w[None, :] * L[1:, None]).ravel(), L[-1])
    nk, nu = Xm.shape
    k, j = np.meshgrid(np.arange(nk - 1), np.arange(nu - 1), indexing="ij")
    a, b, c, d = k * nu + j, (k + 1) * nu + j, (k + 1) * nu + j + 1, k * nu + j + 1
    tri = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    mesh = dict(x=Xm.ravel(), y=Ym.ravel(), lm=np.repeat(lm, nu), u=Um.ravel(), lt=Tm.ravel(),
                tri=tri, shape=(nk, nu))
    px, py = mesh["x"][tri], mesh["y"][tri]
    area = 0.5 * ((px[:, 1] - px[:, 0]) * (py[:, 2] - py[:, 0]) - (px[:, 2] - px[:, 0]) * (py[:, 1] - py[:, 0]))
    flip = np.sign(area) != np.sign(np.median(area))
    mesh["flipped"] = int(flip.sum())
    mesh["flipped_where"] = np.unique(tri[flip, 0] % nu)
    mesh["area"] = area
    idx = np.arange(nk * nu).reshape(nk, nu)
    mesh["edges"] = {"ZAMS": idx[:, 0], "TAMS": idx[:, -1], "M_lo": idx[0], "M_hi": idx[-1]}
    ring = np.r_[idx[0], idx[1:, -1], idx[-1, ::-1][1:], idx[::-1, 0][1:]]
    mesh["outline"] = np.c_[mesh["x"][ring], mesh["y"][ring]]
    return mesh


def locate(mesh, x, y):
    """(log M, frac_age, log Teff, inside, edge, dist) at points (x, y)."""
    from matplotlib.path import Path as MPath
    from scipy.interpolate import LinearNDInterpolator
    nodes = np.c_[mesh["x"], mesh["y"]]
    f = LinearNDInterpolator(nodes, np.c_[mesh["lm"], mesh["u"], mesh["lt"]])
    v = f(np.c_[x, y])
    inside = MPath(mesh["outline"]).contains_points(np.c_[x, y])
    # outside: the values at the nearest node of the band edge (ZAMS, TAMS, 1 or 30 Msun track); a plane
    # extrapolation is unstable on the thin triangles of the straightened hook segment
    names = list(mesh["edges"])
    q = [cKDTree(nodes[n]).query(np.c_[x, y]) for n in mesh["edges"].values()]
    d = np.stack([r[0] for r in q], 1)
    best = np.argmin(d, 1)
    near = np.array([mesh["edges"][names[b]][q[b][1][i]] for i, b in enumerate(best)])
    for i, k in enumerate(("lm", "u", "lt")):
        v[:, i] = np.where(inside, v[:, i], mesh[k][near])
    edge = np.where(inside, "", np.array(EDGES)[best])
    dist = np.where(inside, 0.0, d.min(1))
    return v[:, 0], v[:, 1], v[:, 2], inside, edge, dist


def leave_one_out(tracks, us=(0.0, 0.25, 0.5, 0.75, 0.9, 1.0)):
    """Drop each interior track, interpolate its points from the rest: error in log M and frac_age."""
    ms = sorted(tracks)
    print("Leave-one-track-out (the gap doubles, so this overstates the error of the full mesh):")
    for m in ms[1:-1]:
        mesh = build_mesh(tracks, [q for q in ms if q != m])
        t = tracks[m]
        x, y = np.interp(us, t["u"], t["x"]), np.interp(us, t["u"], t["y"])
        lm, u, *_ , inside, _, _ = locate(mesh, x, y)
        dm = 10 ** lm / m - 1
        print(f"    {m:4.1f} Msun: mass error " + " ".join(f"{v:+.0%}" for v in dm)
              + f" | frac_age error " + " ".join(f"{a - b:+.2f}" for a, b in zip(u, us))
              + ("" if inside.all() else f"  ({(~inside).sum()} outside)"))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    grid = Path(sys.argv[1]).resolve()
    out = grid.with_suffix(".template_mass.npz")
    if out.exists():
        raise SystemExit(f"{out} exists")
    with h5py.File(grid, "r") as f:
        d = f["__astropy_table__"].fields(["bp_rp", "mg", "mg_bin", "count"])[:]
    g = {n: np.asarray(d[n], float) for n in d.dtype.names}
    tracks = read_tracks()
    print("MIST tracks (ZAMS -> step-8 TAMS):")
    for m, t in tracks.items():
        print(f"    {m:4.1f} Msun: ZAMS ({t['x'][0]:+.3f}, {t['y'][0]:+.2f}) Teff {10 ** t['lt'][0] / 1e3:5.1f} kK, "
              f"TAMS ({t['x'][-1]:+.3f}, {t['y'][-1]:+.2f}) at {t['f_tams']:.3f} of the core-H-exhaustion age; "
              f"dip ends at frac_age {t['u'][t['k1']]:.3f}, hook starts at {t['u'][t['kr']]:.3f}")
    mesh = build_mesh(tracks)
    lm, u, lt, inside, edge, dist = locate(mesh, g["bp_rp"], g["mg"])
    mass, teff = 10 ** lm, 10 ** lt

    n = len(mass)
    print(f"\n{inside.sum()} of {n} templates inside the 1-30 Msun ZAMS-TAMS band, {n - inside.sum()} outside:")
    for k in EDGES:
        s = edge == k
        if s.any():
            print(f"    {s.sum():3d} beyond the {k} edge: M_G,0 {g['mg'][s].min():+.2f}..{g['mg'][s].max():+.2f}, "
                  f"(BP-RP)_0 {g['bp_rp'][s].min():+.3f}..{g['bp_rp'][s].max():+.3f}, distance median "
                  f"{np.median(dist[s]):.3f} max {dist[s].max():.3f} mag")
    print(f"inside: mass {mass[inside].min():.2f}-{mass[inside].max():.2f} Msun (median {np.median(mass[inside]):.2f}), "
          f"frac_age {u[inside].min():.3f}-{u[inside].max():.3f} (median {np.median(u[inside]):.2f}), "
          f"Teff {teff[inside].min() / 1e3:.1f}-{teff[inside].max() / 1e3:.1f} kK\n")
    leave_one_out(tracks)

    np.savez(out, bp_rp=g["bp_rp"], mg=g["mg"], mass=mass, frac_age=u, inside=inside, edge=edge, dist=dist,
             teff=teff, count=g["count"].astype(int), mg_bin=g["mg_bin"], track_masses=np.array(sorted(tracks)),
             grid=grid.name, tracks=TRACKS.name,
             method="MIST [Fe/H]=0 phase-0 tracks, ZAMS to brightest-G point (step-8 TAMS); anchored segments "
                    "(ZAMS, end of post-ZAMS dip, hook start, TAMS; dip and hook loop straightened); linear in log M "
                    "between tracks at the same segment position; Delaunay linear interpolation; outside: values at "
                    "the nearest band-edge node")
    print("wrote", out)


if __name__ == "__main__":
    main()
