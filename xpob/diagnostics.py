"""
Health checks and summary for a fit run.

    python -m xpob.diagnostics runs/<run>.fits

Screen health (k large enough, refinement converged), amplitude and dE
summaries, dE/E_map split by dust map, and the model preferred by evidence.
Only the models the run fitted are summarised (header MODELS).
"""

import argparse

import numpy as np

MODELS = ("ms", "msms")


def col(t, name):
    """Plain float array with NaN for masked entries."""
    c = t[name]
    if hasattr(c, "filled"):
        c = c.filled(np.nan) if c.dtype.kind == "f" else c.filled(-1)
    return np.asarray(c)


def run_models(t):
    """The models this run fitted: header MODELS, else those of MODELS with a _rank column."""
    if "MODELS" in t.meta:
        return tuple(m for m in str(t.meta["MODELS"]).split(",") if m)
    return tuple(m for m in MODELS if f"{m}_rank" in t.colnames)


def best_model(t, models=MODELS):
    """Index into models maximising lnZ_model (uniform template prior within a
    model, equal prior across models). -1 if no model has a fit."""
    Z = np.vstack([col(t, f"{m}_lnZ_model") for m in models])
    Z = np.where(np.isfinite(Z), Z, -np.inf)
    best = np.argmax(Z, axis=0)
    return np.where(np.isfinite(Z.max(0)), best, -1)


def pct(x, q):
    return np.nanpercentile(x, q) if np.isfinite(x).any() else np.nan


def summarize(t):
    models = run_models(t)
    k = {m: t.meta["K" + m.upper()] for m in models}
    print(f"{len(t):,} stars   MS grid {t.meta.get('MSGRID', '?')}"
          f"   XP {t.meta.get('XPFILE', '?')}   template cov {t.meta.get('TCOV', '?')}"
          f"   git {t.meta['GITHASH'][:10]}"
          f"{' (dirty)' if t.meta['GITDIRTY'] else ''}   models {','.join(models)}")
    print(f"y2: median {np.nanmedian(col(t, 'y2')):.3g}, non-finite {np.sum(~np.isfinite(col(t, 'y2')))}")

    print("\nscreen / refinement health")
    print(f"  {'model':5s} {'no fit':>6s} {'nfail':>6s} {'rank>=k/2':>9s} {'rank=k-1':>8s}"
          f" {'mass_out p99':>12s} {'step p99':>9s} {'chi2 med':>9s} {'prior med':>9s}")
    for m in models:
        r = col(t, f"{m}_rank")
        ok = r >= 0
        print(f"  {m:5s} {np.sum(~ok):6d} {np.sum(col(t, f'{m}_nfail') > 0):6d}"
              f" {np.mean(r[ok] >= k[m] / 2):9.3f} {np.mean(r[ok] == k[m] - 1):8.3f}"
              f" {pct(col(t, f'{m}_mass_out'), 99):12.2e} {pct(col(t, f'{m}_step'), 99):9.1e}"
              f" {np.nanmedian(col(t, f'{m}_chi2')):9.1f} {np.nanmedian(col(t, f'{m}_chi2_prior')):9.2f}")

    print("\nlnZ_offset (refined - screen evidence of the screen's best; ~0 without "
          "template covariance), median [16, 84]:")
    for m in models:
        if f"{m}_lnZ_offset" in t.colnames:
            x = col(t, f"{m}_lnZ_offset")
            print(f"  {m:5s} {np.nanmedian(x):+8.2f} [{pct(x, 16):+.2f}, {pct(x, 84):+.2f}]")

    # s_u is the prior sd of u = ln k; s_a is its log-normal equivalent
    s_a = np.sqrt(np.expm1(col(t, "s_u") ** 2))
    print(f"\namplitudes (median [16, 84]); prior s_a median {np.nanmedian(s_a):.3f}")
    for name in ("ms_a", "ms_a_free", "msms_a1", "msms_a2"):
        if name.split("_")[0] not in models or name not in t.colnames:
            continue
        x = col(t, name)
        print(f"  {name:10s} {np.nanmedian(x):6.3f} [{pct(x, 16):.3f}, {pct(x, 84):.3f}]")
    if "msms" in models and "msms_idx1" in t.colnames:
        print(f"  MS+MS twins (i == j): {np.mean(col(t, 'msms_idx1') == col(t, 'msms_idx2')):.3f}")

    print("\ndE / E_map by dust map (E_map > 0.1), median [16, 84]:")
    dm = np.asarray(t["dust_map"]).astype(str)
    E, sE = col(t, "E_map"), col(t, "sigma_E")
    for m in ("ms", "msms"):
        if m not in models or f"{m}_dE" not in t.colnames:
            continue
        dE = col(t, f"{m}_dE")
        for name in np.unique(dm):
            s = (dm == name) & (E > 0.1) & np.isfinite(dE)
            if s.sum() < 20:
                continue
            q = dE[s] / E[s]
            print(f"  {m:5s} {name:12s} n={s.sum():6d}  {np.median(q):+.3f} "
                  f"[{np.percentile(q, 16):+.3f}, {np.percentile(q, 84):+.3f}]"
                  f"   dE/sigma_E {np.median(dE[s] / sE[s]):+.2f}")

    b = best_model(t, models)
    counts = {m: int(np.sum(b == i)) for i, m in enumerate(models)}
    print(f"\nbest model by evidence: {counts}")


def main(argv=None):
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    a = ap.parse_args(argv)
    summarize(Table.read(a.run))


if __name__ == "__main__":
    main()
