"""Schematic of the r3.3 blended extinction prior (g2b) on one made-up sightline.

The map curves are invented (no map is read); the rules and coefficients are the release's:
calibration/glue_coeff_g2.json (Bayestar19 g2 glue: g1 rule times the seam factor c(E)), the
Edenhofer23 fractional floor 0.02 -> 0.10 over E 0.65-2 (06c), and the blend of pipeline/06d_blend_prior.py
(D0 = 1.0, D_S = 1.244, D1 = 1.4 kpc).

    PYTHONNOUSERSITE=1 python docs/figures/src/dust_blend_schematic.py
Output: docs/figures/dust_blend_schematic.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt     # noqa: E402
import numpy as np                  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/figures/dust_blend_schematic.png"
G = json.loads((ROOT / "calibration/glue_coeff_g2.json").read_text())
C = G["maps"]["Bayestar19"]
D0, D_S, D1 = 1.0, 1.244, 1.4     # kpc


def logd_interp(d, knots, vals):
    return np.interp(np.log10(d), np.log10(knots), vals)


def e_g2(E_raw, d):
    """Bayestar19 g2 prior (b term off: beta = 0 for Bayestar19)."""
    s = logd_interp(d, G["knots_d_kpc"], C["s"])
    g1 = s * E_raw / (1 + (E_raw / C["Ec"]) ** C["n"]) ** (1 / C["n"])
    cE = np.interp(np.log10(np.clip(g1, 1e-4, None)), np.log10(C["cE_knots"]), C["cE"])
    fade = np.interp(np.log10(d), np.log10(G["cE_fade_d_kpc"]), (1.0, 0.0))
    return g1 * (1 + (cE - 1) * fade), g1


def sig_glue(E, E_raw, s_raw):
    return np.hypot(E / E_raw * s_raw, C["frac"] * E)


def sig_eden(E, s_raw):
    f = 0.02 + np.clip((E - 0.65) / (2.0 - 0.65), 0, 1) * 0.08
    return np.hypot(s_raw, f * E)


# the made-up sightline: Edenhofer23 (to D_S) and Bayestar19 (converted to ZGR23 units, before the glue)
d = np.linspace(0.7, 1.8, 600)
E_eden = lambda x: 0.60 * (x / D_S) ** 1.1
E_b19 = lambda x: 0.60 * (x / D_S) ** 1.5
s_eden, s_b19 = 0.03, lambda x: 0.10 * E_b19(x)

Eg, Eg1 = e_g2(E_b19(d), d)
EgS, _ = e_g2(E_b19(D_S), D_S)
EA = E_eden(np.minimum(d, D_S)) + np.maximum(0.0, Eg - EgS)
sA = sig_eden(EA, s_eden)
sB = sig_glue(Eg, E_b19(d), s_b19(d))
w = np.clip((d - D0) / (D1 - D0), 0, 1)
E = (1 - w) * EA + w * Eg
sig = (1 - w) * sA + w * sB
# r3.2 (g1): hard switch at D_S
E_r32 = np.where(d <= D_S, E_eden(d), Eg1)

INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
for a in (ax, bx):
    a.axvspan(D0, D1, color="#f3f3f1", zorder=0)
    for x in (D0, D_S, D1):
        a.axvline(x, color=MUTED, lw=0.8, ls=":", zorder=1)
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)

ax.fill_between(d, E - sig, E + sig, color=INK, alpha=0.10, lw=0, label=r"blended $\pm\sigma_E$")
ax.plot(d, E_r32, color=MUTED, lw=1.5, ls="--", label="r3.2 (g1): hard switch at $D_S$")
k = d <= D_S
ax.plot(d[k], E_eden(d[k]), color=BLUE, lw=1.8, zorder=4, label=r"Edenhofer23 $E_{\rm Eden}$ (ends at $D_S$)")
ax.plot(d, Eg, color=ORANGE, lw=1.8, zorder=4, label=r"$E_B = E_g(d)$: glued Bayestar19 (g2)")
ax.plot(d[d >= D_S], EA[d >= D_S], color=AQUA, lw=1.8, ls=(0, (4, 2)), zorder=4,
        label=r"$E_A$ beyond $D_S$: Edenhofer at $D_S$ + deep-map increment")
ax.plot(d, E, color=INK, lw=4, zorder=3, label=r"r3.3 (g2b) prior $E=(1-w)E_A+wE_B$")
ax.set_ylabel(r"$E$ (ZGR23 units; $A_V = 2.779\,E$)")
ax.set_ylim(0.25, 1.25)
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
for x, lab in ((D0, r"$D_0$"), (D_S, r"$D_S$"), (D1, r"$D_1$")):
    ax.text(x, 0.27, lab, ha="center", va="bottom", color=INK, fontsize=9,
            bbox=dict(fc="white", ec="none", pad=1))
ax.set_title("Blended prior on one made-up sightline (real g2 coefficients)", fontsize=10, color=INK)

bx.plot(d, w, color=INK, lw=2)
bx.set_ylabel("blend weight $w$")
bx.set_ylim(-0.08, 1.08)
bx.set_yticks([0, 0.5, 1])
bx.set_xlabel("distance $d$ [kpc]")
bx.set_xlim(d[0], d[-1])
fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor="white")
print(OUT)
print("at D_S: E_eden %.3f  g1 %.3f  g2 %.3f" % (E_eden(D_S), e_g2(E_b19(D_S), D_S)[1], EgS))
