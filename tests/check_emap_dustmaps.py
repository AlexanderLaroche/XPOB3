"""
The README's "Reproducing E_map" recipe end to end with the dustmaps package, for NPER random stars per map
(Edenhofer23, Bayestar19, DECaPS, SFD) of the deposited full table, outside the 1.0-1.4 kpc blend band: the map
chain (step 2) must give dust_map, and E_m and E_map must agree. Needs the four dustmaps maps (~63 GB on disk) and
~15 GB RAM (Bayestar19 in memory; Edenhofer23 integrated from its mean density, which equals the mean of the
integrated samples up to float error, instead of loading the samples (~60 GB); DECaPS read per star).

    python tests/check_emap_dustmaps.py ZENODO_DIR [NPER=25]

Paper I (r34d), 100 stars: chain 100/100, max |E_map difference| 5.4e-4 (median 3.7e-5).
"""

import importlib.util
import sys

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PKG = sys.argv[1]
spec = importlib.util.spec_from_file_location("s17", ROOT / "pipeline/17_zenodo_package.py")
S17 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S17)
import json
glue = json.load(open(ROOT / "calibration/glue_coeff_g2.json"))
SFD_EC = ((1.45, 1.90, 2.60, 3.50, 4.70), (0.75, 1.20, 1.35, 1.50, 1.80))
NPER = int(sys.argv[2]) if len(sys.argv) > 2 else 25

with fits.open(f"{PKG}/xpob3_full.fits", memmap=True) as h:
    T = h[1].data
    cat = {k: np.asarray(T[k]) for k in ("source_id", "RA_ICRS", "DE_ICRS", "dist", "dust_map", "E_m", "E_map")}
dm = np.char.strip(cat["dust_map"].astype("U12"))
d = 1e3 * cat["dist"].astype(float)
out_band = (d < 1000) | (d >= 1400)
rng = np.random.default_rng(7)
ix = np.concatenate([rng.choice(np.flatnonzero((dm == m) & out_band & np.isfinite(cat["E_map"])), NPER, replace=False)
                     for m in ("Edenhofer23", "Bayestar19", "DECaPS", "SFD")])
n = len(ix)
dd = d[ix]
co = SkyCoord(ra=cat["RA_ICRS"][ix] * u.deg, dec=cat["DE_ICRS"][ix] * u.deg, distance=dd * u.pc, frame="icrs")
gal = co.galactic
E, src = np.full(n, np.nan), np.full(n, "", "<U12")

near = dd < 69
E[near], src[near] = 0.0, "ZeroNearby"

from dustmaps.edenhofer2023 import Edenhofer2023Query
q = Edenhofer2023Query(integrated=True, load_samples=False)
k = np.flatnonzero(~near & (dd <= 1250))
e = np.asarray(q(co[k], mode="mean"), float)
ok = np.isfinite(e) & (e >= 0)
E[k[ok]], src[k[ok]] = e[ok], "Edenhofer23"
del q
print("Edenhofer done", flush=True)

from dustmaps.bayestar import BayestarQuery
q = BayestarQuery(max_samples=100, version="bayestar2019")
k = np.flatnonzero(src == "")
smp, fl = q(co[k], mode="samples", return_flags=True)
med = np.nanpercentile(np.asarray(smp, float), 50, axis=1) * 0.986
ok = np.isfinite(med) & (med >= 0) & fl["reliable_dist"] & fl["converged"]
E[k[ok]], src[k[ok]] = med[ok], "Bayestar19"
del q
print("Bayestar19 done", flush=True)

from dustmaps.decaps import DECaPSQueryLite
q = DECaPSQueryLite(contiguous=False)
k = np.flatnonzero(src == "")
pix = q._find_data_idx(gal.l.deg[k], gal.b.deg[k])
k = k[pix != -1]
if len(k):
    smp, fl = q(co[k], mode="samples", return_flags=True)
    med = np.nanpercentile(np.asarray(smp, float), 50, axis=1) * 1.195
    ok = np.isfinite(med) & (med >= 0) & fl["reliable_dist"] & fl["converged"] & ~fl["infilled"]
    E[k[ok]], src[k[ok]] = med[ok], "DECaPS"
del q
print("DECaPS done", flush=True)

from dustmaps.sfd import SFDQuery
k = np.flatnonzero(src == "")
e = np.asarray(SFDQuery()(co[k]), float) * 0.986
E[k], src[k] = e, "SFD"

Em_cat = cat["E_m"][ix].astype(float)
Emap = S17.emap_recipe(glue, SFD_EC, src, E, dd, gal.b.deg)
ref = cat["E_map"][ix].astype(float)
print(f"\n{'map':12s} {'n':>3s} {'map==':>6s} {'max|dE_m|':>10s} {'max|dE_map|':>11s} {'max rel E_map':>13s}")
for m in ("Edenhofer23", "Bayestar19", "DECaPS", "SFD"):
    k = dm[ix] == m
    same = src[k] == m
    dEm = np.abs(E[k] - Em_cat[k])
    dE = np.abs(Emap[k] - ref[k])
    rel = dE / np.maximum(ref[k], 1e-3)
    print(f"{m:12s} {k.sum():3d} {same.sum():6d} {np.nanmax(dEm):10.2e} {np.nanmax(dE):11.2e} {np.nanmax(rel):13.2e}")
    for j in np.flatnonzero(k)[~same | (rel > 1e-3)][:4]:
        print(f"   sid {cat['source_id'][ix[j]]} cat {dm[ix[j]]} recomputed {src[j]} d {dd[j]:.0f} E_m {Em_cat[j]:.4f} -> {E[j]:.4f}, "
              f"E_map {ref[j]:.4f} -> {Emap[j]:.4f}")
dE = np.abs(Emap - ref)
print(f"\nall {n}: chain agrees {np.sum(src == dm[ix])}/{n}; max |E_map diff| {np.nanmax(dE):.2e}, "
      f"median {np.nanmedian(dE):.2e}; max relative {np.nanmax(dE / np.maximum(ref, 1e-3)):.2e}")
