"""
Step 16 (and 17) on a synthetic 12-star table: cuts, flag bits, Teff join, lower limits, below-ZAMS ages and the
log-age upper-limit rule, the release and the internal column sets, the full table, overwrite refusal, and the
Zenodo package (CPU, no data needed; the MIST mass/age grid is built in a temporary directory, ~10 s).

    python tests/test_postfit.py
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# rows: (label, c0, E_fit, E_map, mg0, gof, plx_snr, sfd, E_from_fit, hot, label Teff)
ROWS = [
    ("main B", -0.20, 1.0, 0.9, -1.5, 0.5, 20, False, True, False, np.nan),
    ("A star", 0.10, 0.5, 0.5, 1.0, 0.5, 20, False, True, False, np.nan),
    ("poor fit", -0.20, 1.0, 0.9, -1.5, 1e-4, 20, False, True, False, np.nan),
    ("low S/N", -0.20, 1.0, 0.9, -1.5, 0.5, 1.5, False, True, False, np.nan),
    ("SFD only", -0.20, 1.0, 0.9, -1.5, 0.5, 20, True, True, False, np.nan),
    ("E pocket", -0.20, 1.0, 0.3, -1.5, 0.5, 20, False, True, False, np.nan),
    ("hot O", -0.40, 0.5, 0.5, -4.5, 0.5, 20, False, True, True, 3.5e4),
    ("lower limit", -0.40, 1.5, 1.4, -2.5, 0.5, 20, False, True, False, np.nan),
    ("no E", -0.20, 1.0, 1.0, -1.5, 0.5, 20, False, False, False, np.nan),
    ("below ZAMS", -0.20, 1.0, 0.9, 1.2, 0.5, 20, False, True, False, np.nan),
    ("S/N 3", -0.10, 0.8, 0.8, -1.0, 0.5, 3, False, True, False, np.nan),
    ("hot blend", -0.33, 0.6, 0.6, -2.0, 0.5, 20, False, True, True, 2.1e4),
]


def write_inputs(d):
    from astropy.table import Table
    n = len(ROWS)
    ids = np.arange(1, n + 1, dtype=np.int64) * 1000
    col = {k: np.array([r[i] for r in ROWS]) for i, k in enumerate(
        ("label", "c0", "E", "Em", "mg0", "gof", "snr", "sfd", "efit", "hot", "Th"))}
    plx = np.full(n, 0.5)
    fit = Table({"source_id": ids, "parallax": plx, "parallax_error": plx / col["snr"].astype(float),
                 "s_u": np.full(n, 0.1), "dust_map": np.where(col["sfd"].astype(bool), "SFD", "Bayestar19"),
                 "E_map": col["Em"].astype(float), "sigma_E_map": np.full(n, 0.1), "ms_dE_sd": np.full(n, 0.03),
                 "ms_teff_marg": np.where(col["hot"].astype(bool), col["Th"].astype(float), 1.2e4),
                 "ms_teff_sd": np.full(n, 1500.0), "ms_chi2": np.full(n, 60.0), "ms_neff": np.full(n, 3.0),
                 "hot_pass": col["hot"].astype(bool), "ms_iacob_marg": np.where(col["hot"].astype(bool), 0.9, 0.0),
                 "ms_iacob_sg_marg": np.zeros(n)})
    E = col["E"].astype(float)
    c0 = col["c0"].astype(float)
    sel = Table({"source_id": ids, "gof_p_emp": col["gof"].astype(float), "E_from_fit": col["efit"].astype(bool),
                 "E_fit": E, "A_G_fit": 2.4 * E, "bp_rp": c0 + 1.32 * E, "bp_rp0": c0, "bp_rp0_fit": c0,
                 "mg0_fit": col["mg0"].astype(float), "d_kpc": np.full(n, 2.0), "cstar_ok": np.ones(n, bool),
                 "sfd_only": col["sfd"].astype(bool), "flag_E_unvalidated": np.zeros(n, bool),
                 "flag_hiE_decaps": np.zeros(n, bool), "flag_red_edge": np.zeros(n, bool),
                 "detected_msms": np.arange(n) == 0, "candidate_msms": np.arange(n) == 10,
                 "P_msms": np.linspace(0, 1, n), "log10_odds_msms": np.linspace(-3, 3, n)})
    fit.write(d / "fit.fits")
    sel.write(d / "select.fits")
    Table({"source_id": ids, "ra": np.linspace(0, 300, n), "dec": np.linspace(-60, 60, n),
           "phot_g_mean_mag": np.linspace(8, 16, n),
           "ruwe": np.where(col["label"] == "low S/N", 2.0, 1.0)}).write(d / "meta.h5", path="__astropy_table__")
    Table({"source_id": ids, "r_lo": np.full(n, 1800.0), "r_hi": np.full(n, 2200.0)}).write(
        d / "dist.h5", path="__astropy_table__")
    Table({"source_id": ids, "E_param_step6": E * 1.1}).write(d / "ext.h5", path="__astropy_table__")
    np.save(d / "extra.npy", ids[[0, 10]])
    return ids, col


def read(path):
    """FITS table with NaN (not masked) floats."""
    from astropy.table import Table
    t = Table.read(path)
    for c in t.colnames:
        if hasattr(t[c], "filled") and t[c].dtype.kind == "f":
            t[c] = np.asarray(t[c].filled(np.nan))
    return t


def run(d, *args, check=True):
    cmd = [sys.executable, "-W", "ignore", str(ROOT / "pipeline/16_postfit.py"), "--release", "test",
           "--fit", str(d / "fit.fits"), "--select", str(d / "select.fits"), "--metadata", str(d / "meta.h5"),
           "--distances", str(d / "dist.h5"), "--ext-params", str(d / "ext.h5"), "--mist-cache", str(d / "cache"),
           "--mass-mc", "100", *args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if check:
        assert r.returncode == 0, r.stderr[-3000:]
    return r


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        ids, col = write_inputs(d)
        # release schema, main + full, r3.4 options
        run(d, "--out", str(d / "main.fits"), "--full-out", str(d / "full.fits"), "--keep-sfd", "--e-pocket", "2",
            "--extra-ids", str(d / "extra.npy"), "--o-veto-zams", "--sys-hot", "0.06")
        t = read(d / "main.fits")
        full = read(d / "full.fits")
        lab = dict(zip(ids, col["label"]))
        got = sorted(lab[i] for i in t["source_id"])
        want = sorted(["main B", "SFD only", "hot O", "lower limit", "below ZAMS", "S/N 3", "hot blend"])
        assert got == want, (got, want)
        # the main table has the core columns only (in MAIN_COLUMNS order), each identical to the full table's main rows
        spec = importlib.util.spec_from_file_location("step16", ROOT / "pipeline/16_postfit.py")
        s16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s16)
        assert t.colnames == [c for c in s16.MAIN_COLUMNS if c in full.colnames], t.colnames
        fm = full[np.asarray(full["in_main"], bool)]
        assert np.array_equal(fm["source_id"], t["source_id"])
        for c in t.colnames:
            x, y = np.asarray(fm[c]), np.asarray(t[c])
            assert np.all((x == y) | ((x != x) & (y != y))) if x.dtype.kind == "f" else np.all(x == y), c
        r = {lab[i]: row for i, row in zip(fm["source_id"], fm)}       # every column of the main rows
        f = {k: int(v["flags"]) for k, v in r.items()}
        assert f["SFD only"] & 1 and r["SFD only"]["sfd_only"]
        assert f["main B"] & 16 and r["main B"]["flag_binary"] == 1 and f["main B"] & 32768 and r["main B"]["flag_presel"]
        assert f["S/N 3"] & 256 and f["S/N 3"] & 1024 and r["S/N 3"]["cand_binary"] == 1
        assert f["lower limit"] & 32 and r["lower limit"]["Teff_lowerlimit"] and r["lower limit"]["Teff_method"] == "colour_lim"
        assert np.isnan(r["lower limit"]["P_O"]) and np.isnan(r["lower limit"]["logAge"]) and np.isnan(r["lower limit"]["e_logL"])
        assert abs(r["lower limit"]["Teff"] - 17.8e3) < 100
        assert f["hot O"] & 64 and r["hot O"]["Teff_method"] == "IACOB" and abs(r["hot O"]["Teff"] - 3.5e4) < 1
        assert f["hot O"] & 8192 and r["hot O"]["flag_iacob_fit"]
        assert f["hot blend"] & 128 and r["hot blend"]["Teff_method"] == "blend"
        assert f["below ZAMS"] & 2048 and r["below ZAMS"]["below_ZAMS"] and np.isnan(r["below ZAMS"]["logAge"])
        assert np.isnan(r["below ZAMS"]["b_logAge"]), "upper-limit rule: b_logAge empty below the ZAMS"
        b = r["main B"]
        assert np.isfinite(b["logAge"]) and b["b_logAge"] <= b["logAge"] <= b["B_logAge"]
        assert b["b_Mass"] < b["Mass"] < b["B_Mass"] and b["b_dist"] < b["dist"] < b["B_dist"]
        assert abs(b["AV"] - 2.779 * b["E_fit"]) < 1e-5 and abs(b["p_OB"] - 1) < 0.05
        assert "RV" not in full.colnames and "e_logL_RV" not in full.colnames    # no --rv-table
        # O veto: an O label below the ZAMS loses P_O (row "hot O" is luminous, so it keeps it here)
        assert np.isfinite(r["hot O"]["P_O"]) and r["hot O"]["P_O"] > 0.5
        assert len(full) == len(ids) and full["in_main"].sum() == len(t)
        fr = {lab[i]: row for i, row in zip(full["source_id"], full)}
        assert fr["no E"]["OB"] == -1 and fr["no E"]["flag_noMS"] and fr["A star"]["OB"] == 0
        assert fr["poor fit"]["flag_poorMS"] and not fr["poor fit"]["in_main"]
        for c in ("Teff", "Mass", "b_Mass", "b_logAge", "flags"):         # main rows identical in both tables
            x, y = np.asarray(fr["main B"][c]), np.asarray(r["main B"][c])
            assert (x == y) or (np.isnan(x) and np.isnan(y)), c
        print(f"release schema: {len(t)} main rows, {len(t.colnames)} columns, full table {len(full)} rows")
        # internal names and the default cuts (no SFD, no pocket)
        run(d, "--out", str(d / "int.fits"), "--internal-names")
        ti = read(d / "int.fits")
        assert ti.colnames == ["source_id", "ra", "dec", "G", "Teff", "Teff_err", "A_V", "d", "logL", "logL_err",
                               "mass", "logAge", "mass_p16", "mass_p84", "logAge_p16", "logAge_p84", "p_OB", "P_O",
                               "p_iacob", "p_iacob_sg", "flags", "bp_rp0_fit", "e_bp_rp0_fit", "plx_snr"], ti.colnames
        assert sorted(lab[i] for i in ti["source_id"]) == sorted(
            ["main B", "E pocket", "hot O", "lower limit", "below ZAMS", "S/N 3", "hot blend"])
        assert (d / "int.counts.txt").exists() and (d / "int.json").exists()
        r2 = run(d, "--out", str(d / "int.fits"), "--internal-names", check=False)
        assert r2.returncode != 0 and "exists" in (r2.stderr + r2.stdout), "must refuse to overwrite"
        # --snr-error selection (the reverted rule: no RUWE > 1.4 factor): the RUWE = 2 "low S/N" row (S/N 1.5 on
        # the inflated error) enters; by default (above) it stays out
        run(d, "--out", str(d / "sel.fits"), "--internal-names", "--snr-error", "selection")
        ts = read(d / "sel.fits")
        assert sorted(lab[i] for i in ts["source_id"]) == sorted(
            ["main B", "E pocket", "hot O", "lower limit", "below ZAMS", "S/N 3", "hot blend", "low S/N"])
        k = list(ts["source_id"]).index(ids[list(col["label"]).index("low S/N")])
        assert 2 < ts["plx_snr"][k] < 5 and ts["flags"][k] & 256
        print("internal names, default cuts, overwrite refusal, selection-error S/N: ok")
        # step 17 on the synthetic tables
        z = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "pipeline/17_zenodo_package.py"),
                            "--release", "test", "--catalogue", str(d / "main.fits"), "--full", str(d / "full.fits"),
                            "--select", str(d / "select.fits"), "--out", str(d / "zen"), "--no-templates"],
                           cwd=ROOT, capture_output=True, text=True)
        assert z.returncode == 0, z.stderr[-3000:]
        zm = read(d / "zen/xpob3_main.fits")
        assert len(zm) == len(t) and "in_main" not in zm.colnames
        assert (d / "zen/README.txt").read_text().count("flag_presel") >= 1
        rdl = (d / "zen/README.txt").read_text()
        assert "CC BY-NC 3.0 IGO" in rdl and "source_id" in rdl.split("CC BY-NC")[0].split("Gaia DR3 content")[1]
        assert (d / "zen/columns.txt").read_text().count("flag_presel") >= 1
        # --readme-only: README names the version and run; data files stay byte for byte
        h0 = {nm: (d / "zen" / nm).read_bytes() for nm in ("xpob3_main.fits", "xpob3_full.fits")}
        z = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "pipeline/17_zenodo_package.py"),
                            "--release", "test", "--catalogue", str(d / "main.fits"), "--full", str(d / "full.fits"),
                            "--select", str(d / "select.fits"), "--out", str(d / "zen"), "--no-templates",
                            "--readme-only", "--run", "t1", "--overwrite",
                            "--glue-coeff", str(ROOT / "calibration/glue_coeff_g2.json")],
                           cwd=ROOT, capture_output=True, text=True)
        assert z.returncode == 0, z.stderr[-3000:]
        assert all((d / "zen" / nm).read_bytes() == b for nm, b in h0.items())
        rd = (d / "zen/README.txt").read_text()
        assert "Catalogue version test (run t1);" in rd and "dust_glue_coefficients.csv" in rd
        gl = (d / "zen/dust_glue_coefficients.csv").read_text().split("\n\n")
        assert gl[0].splitlines()[1].startswith("Bayestar19,0.986,1.24,") and gl[1].splitlines()[0] == "map,cE_knot_E,cE"
        assert "dust_glue_coefficients.csv" in (d / "zen/MANIFEST.txt").read_text()
        assert "DOI XPOB_DOI" in (d / "zen/MANIFEST.txt").read_text().splitlines()[0]
        # --doi and --code-archive (a git archive: its commit goes into the README; needs a git checkout)
        if (ROOT / ".git").exists():
            arc = d / "code_test.tar.gz"
            subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(arc), "HEAD", "xpob/templates.py"],
                           cwd=ROOT, check=True)
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            z = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "pipeline/17_zenodo_package.py"),
                                "--release", "test", "--catalogue", str(d / "main.fits"), "--full", str(d / "full.fits"),
                                "--select", str(d / "select.fits"), "--out", str(d / "zen"), "--no-templates",
                                "--readme-only", "--run", "t1", "--overwrite", "--doi", "10.5281/zenodo.1",
                                "--code-archive", str(arc), "--code-tag", "v0-test"],
                               cwd=ROOT, capture_output=True, text=True)
            assert z.returncode == 0, z.stderr[-3000:]
            assert all((d / "zen" / nm).read_bytes() == b for nm, b in h0.items())
            rd = (d / "zen/README.txt").read_text()
            assert "DOI: 10.5281/zenodo.1 (https://doi.org/10.5281/zenodo.1)" in rd and f"(commit {head})" in rd
            mf = (d / "zen/MANIFEST.txt").read_text()
            assert "DOI 10.5281/zenodo.1" in mf.splitlines()[0] and "code_test.tar.gz" in mf
            assert (d / "zen/code_test.tar.gz").read_bytes() == arc.read_bytes()
        print("step 17 package: ok")
        # cool-giant drop: --hot-misfit 0 0 takes every hot-pass row out of the main table, bit 65536 in the full table
        run(d, "--out", str(d / "mg.fits"), "--full-out", str(d / "fg.fits"), "--keep-sfd", "--e-pocket", "2",
            "--extra-ids", str(d / "extra.npy"), "--o-veto-zams", "--sys-hot", "0.06", "--hot-misfit", "0", "0")
        tg, fg = read(d / "mg.fits"), read(d / "fg.fits")
        assert sorted(lab[i] for i in tg["source_id"]) == sorted(w for w in want if w not in ("hot O", "hot blend"))
        gr = {lab[i]: row for i, row in zip(fg["source_id"], fg)}
        for k in ("hot O", "hot blend"):
            assert gr[k]["flags"] & 65536 and gr[k]["flag_hot_misfit"] and not gr[k]["in_main"], k
        assert not np.any(np.asarray(fg["flag_hot_misfit"]) & ~np.asarray(fg["hot_pass"], bool))
        assert not gr["main B"]["flag_hot_misfit"] and "flag_hot_misfit" not in tg.colnames
        z = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "pipeline/17_zenodo_package.py"),
                            "--release", "test", "--catalogue", str(d / "mg.fits"), "--full", str(d / "fg.fits"),
                            "--select", str(d / "select.fits"), "--out", str(d / "zg"), "--no-templates"],
                           cwd=ROOT, capture_output=True, text=True)
        assert z.returncode == 0, z.stderr[-3000:]
        txt = (d / "zg/README.txt").read_text()
        assert "65536  likely cool giant: hot pass with E_fit >= 0.0" in txt and "Likely cool giants are excluded" in txt
        assert "65536" in (d / "zg/columns.txt").read_text() and "65536  " not in (d / "zen/README.txt").read_text()
        print("cool-giant drop: ok")
        # base-grid flag: --base-misfit 0.9 1 flags non-hot rows with E_fit >= 0.9 and first-pass chi2_best/52 >= 1;
        # they stay in the main table (flag only)
        from astropy.table import Table
        p1 = Table.read(d / "select.fits")
        p1["chi2_best"] = np.full(len(p1), 60.0)
        p1.write(d / "p1.fits")
        run(d, "--out", str(d / "mb.fits"), "--full-out", str(d / "fb.fits"), "--keep-sfd", "--e-pocket", "2",
            "--extra-ids", str(d / "extra.npy"), "--o-veto-zams", "--sys-hot", "0.06", "--base-misfit", "0.9", "1",
            "--first-select", str(d / "p1.fits"))
        tb, fb = read(d / "mb.fits"), read(d / "fb.fits")
        assert sorted(lab[i] for i in tb["source_id"]) == want, "flag only: main rows unchanged"
        br = {lab[i]: row for i, row in zip(fb["source_id"], fb)}
        for k, v in br.items():
            exp = (not col["hot"][list(col["label"]).index(k)]) and v["E_fit"] >= 0.9
            assert bool(v["flags"] & 131072) == exp and bool(v["flag_highE_misfit"]) == exp, k
        assert br["main B"]["in_main"] and br["main B"]["flags"] & 131072 and not br["hot O"]["flags"] & 131072
        z = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "pipeline/17_zenodo_package.py"),
                            "--release", "test", "--catalogue", str(d / "mb.fits"), "--full", str(d / "fb.fits"),
                            "--select", str(d / "select.fits"), "--out", str(d / "zb"), "--no-templates"],
                           cwd=ROOT, capture_output=True, text=True)
        assert z.returncode == 0, z.stderr[-3000:]
        txt = (d / "zb/README.txt").read_text()
        assert "131072  possibly cool giant: base-grid fit" in txt and "are KEPT and flagged" in txt
        assert "131072" in (d / "zb/columns.txt").read_text()
        # --base-misfit-drop: the same rows leave the main table at write time; the others are unchanged
        run(d, "--out", str(d / "mbd.fits"), "--full-out", str(d / "fbd.fits"), "--keep-sfd", "--e-pocket", "2",
            "--extra-ids", str(d / "extra.npy"), "--o-veto-zams", "--sys-hot", "0.06", "--base-misfit", "0.9", "1",
            "--first-select", str(d / "p1.fits"), "--base-misfit-drop")
        tbd, fbd = read(d / "mbd.fits"), read(d / "fbd.fits")
        flagged = sorted(lab[i] for i, f_ in zip(tb["source_id"], tb["flags"]) if f_ & 131072)
        assert flagged and sorted(lab[i] for i in tbd["source_id"]) == sorted(w for w in want if w not in flagged)
        assert "flag_highE_misfit" not in tbd.colnames and "flag_highE_misfit" in fbd.colnames
        assert fits.getheader(d / "mbd.fits", 1)["BMISDROP"] is True
        bd = {lab[i]: row for i, row in zip(fbd["source_id"], fbd)}
        assert all(not bd[k]["in_main"] and bd[k]["flags"] & 131072 for k in flagged)
        for k in sorted(lab[i] for i in tbd["source_id"]):
            r0, r1 = tb[[lab[i] for i in tb["source_id"]].index(k)], tbd[[lab[i] for i in tbd["source_id"]].index(k)]
            assert all(np.array_equal(r0[c], r1[c], equal_nan=True) for c in tbd.colnames), k
        z = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "pipeline/17_zenodo_package.py"),
                            "--release", "test", "--catalogue", str(d / "mbd.fits"), "--full", str(d / "fbd.fits"),
                            "--select", str(d / "select.fits"), "--out", str(d / "zbd"), "--no-templates"],
                           cwd=ROOT, capture_output=True, text=True)
        assert z.returncode == 0, z.stderr[-3000:]
        txt = (d / "zbd/README.txt").read_text()
        assert "are excluded; they are in the full table with flag bit 131072" in txt
        assert "kept in the main table" not in txt.split("131072  ")[1].split("\n")[0]
        r5 = run(d, "--out", str(d / "x5.fits"), "--base-misfit-drop", check=False)
        assert r5.returncode != 0 and "--base-misfit" in r5.stderr
        print("--base-misfit-drop: ok")
        r3 = run(d, "--out", str(d / "x.fits"), "--base-misfit", "0.9", "1", check=False)
        assert r3.returncode != 0 and "--first-select" in r3.stderr
        print("base-grid flag: ok")
        # --e-pocket-3d-nobase: an SFD-only row in the E pocket stays with --e-pocket-3d, but not when it has bit 131072
        fk = Table.read(d / "fit.fits")
        fk["E_map"][list(col["label"]).index("SFD only")] = 0.3
        fk.write(d / "fit_pk.fits")
        pk = ("--fit", str(d / "fit_pk.fits"), "--keep-sfd", "--e-pocket", "2", "--e-pocket-3d", "--sys-hot", "0.06",
              "--base-misfit", "0.9", "1", "--first-select", str(d / "p1.fits"))
        run(d, "--out", str(d / "m3.fits"), *pk)
        assert "SFD only" in [lab[i] for i in read(d / "m3.fits")["source_id"]], "--e-pocket-3d exempts SFD-only rows"
        run(d, "--out", str(d / "m3n.fits"), "--full-out", str(d / "f3n.fits"), *pk, "--e-pocket-3d-nobase")
        t3 = read(d / "m3n.fits")
        assert sorted(lab[i] for i in t3["source_id"]) == sorted(w for w in want if w != "SFD only")
        assert fits.getheader(d / "m3n.fits", 1)["EPK3DNB"] is True
        f3 = {lab[i]: row for i, row in zip(read(d / "f3n.fits")["source_id"], read(d / "f3n.fits"))}
        assert not f3["SFD only"]["in_main"] and f3["SFD only"]["flags"] & 131072
        r4 = run(d, "--out", str(d / "x4.fits"), "--fit", str(d / "fit_pk.fits"), "--e-pocket", "2", "--e-pocket-3d",
                 "--e-pocket-3d-nobase", check=False)
        assert r4.returncode != 0 and "--base-misfit" in r4.stderr
        print("--e-pocket-3d-nobase: ok")
        # --cool-drop T: the coolest main row (final Teff < T) leaves the main table, bit 262144 in the full table
        tm = read(d / "main.fits")
        tc = float(np.nanmin(tm["Teff"])) + 1.0
        coolest = lab[tm["source_id"][int(np.nanargmin(tm["Teff"]))]]
        run(d, "--out", str(d / "mc.fits"), "--full-out", str(d / "fc.fits"), "--keep-sfd", "--e-pocket", "2",
            "--extra-ids", str(d / "extra.npy"), "--o-veto-zams", "--sys-hot", "0.06", "--cool-drop", str(tc))
        tcm = read(d / "mc.fits")
        assert sorted(lab[i] for i in tcm["source_id"]) == sorted(w for w in want if w != coolest), coolest
        fcr = {lab[i]: row for i, row in zip(read(d / "fc.fits")["source_id"], read(d / "fc.fits"))}
        assert fcr[coolest]["flags"] & 262144 and fcr[coolest]["flag_cool_refit"] and not fcr[coolest]["in_main"]
        assert "flag_cool_refit" not in tcm.colnames and fits.getheader(d / "mc.fits", 1)["COOLDROP"] == tc
        for k in want:                        # the other rows are unchanged, Monte Carlo columns included
            if k != coolest:
                r0, r1 = tm[[lab[i] for i in tm["source_id"]].index(k)], tcm[[lab[i] for i in tcm["source_id"]].index(k)]
                assert all(np.array_equal(r0[c], r1[c], equal_nan=True) for c in tm.colnames if c != "flags"), k
        z = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "pipeline/17_zenodo_package.py"),
                            "--release", "test", "--catalogue", str(d / "mc.fits"), "--full", str(d / "fc.fits"),
                            "--select", str(d / "select.fits"), "--out", str(d / "zc"), "--no-templates"],
                           cwd=ROOT, capture_output=True, text=True)
        assert z.returncode == 0, z.stderr[-3000:]
        txt = (d / "zc/README.txt").read_text()
        assert "262144  flag_cool_refit: final Teff <" in txt and "(flag_cool_refit)." in txt
        print("--cool-drop: ok")
    print("postfit test passed")


if __name__ == "__main__":
    main()
