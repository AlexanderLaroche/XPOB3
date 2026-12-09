# The extinction prior

This note explains how XPOB3 sets the extinction prior of each star, from the 3D dust maps to the r3.3 blended prior ("g2b"), which the Paper I run (r3.4) also uses. It is a summary of Paper I (Section "Extinction prior from 3D dust maps" and the appendix "Dust map correction"), the research notes, and the code. Where they disagree, this note follows the code and says so.

**Units.** Extinction $`E`$ is in the dimensionless units of Zhang, Green & Rix (2023, ZGR23). A star with extinction $`E`$ is dimmed by $`A_\lambda = R(\lambda)\,E`$ mag, where $`R(\lambda)`$ is the ZGR23 curve. We tie $`E`$ to 540 nm: $`A_V \equiv R(540\,\mathrm{nm})\,E = 2.779\,E`$.

**Symbols.**

| Symbol | Meaning |
|---|---|
| $`d`$ | distance: median of the EDSD distance posterior (step 5) |
| $`b`$ | Galactic latitude |
| $`E_{\rm raw}`$, $`\sigma_{\rm raw}`$ | a map's value and uncertainty at $`(l, b, d)`$, converted to ZGR23 units (step 6) |
| $`E_{\rm map}`$, $`\sigma_E`$ | the prior mean and width that the fit uses (steps 6c / 6d) |
| $`s`$ | scale factor, $`E_{\rm map}/E_{\rm raw}`$ |
| $`f`$ | fractional floor of the prior width |
| $`D_S`$ | the switch from Edenhofer23 to the deeper maps, 1244 pc |

## 1. Why a prior

XP spectra alone constrain $`E`$ poorly, because $`E`$ is degenerate with temperature: a hot star behind dust and a cooler star with less dust have similar slopes. So the fit does not search $`E`$ freely. It starts from the dust-map value $`E_{\rm map}`$ and fits a correction $`\Delta E`$ with a Gaussian prior:

```math
E = E_{\rm map} + \Delta E, \qquad \Delta E \sim \mathcal{N}(0, \sigma_E^2).
```

$`\Delta E`$ is fitted per star and per model (single MS, MS+MS) with the exact $`\exp(-A\,\Delta E)`$ model (`xpob/fit.py`). The fit uses $`\sigma_E`$ from the prior table directly, floored at $`10^{-3}`$.

The prior therefore matters in two ways. Its mean sets where the fit starts. Its width sets how far the spectrum can move $`E`$. If the maps disagree with each other, stars at similar distances behind the same dust get different priors. This note is mostly about removing those disagreements.

The prior is built in three steps:

- **Step 6** (`pipeline/06_query_extinction.py`): query one map per star.
- **Step 6c** (`pipeline/06c_extinction_prior.py`): per-map rules for scale and width. In r3.2 this includes the "glue" (g1) that puts Bayestar19 and DECaPS on the Edenhofer23 scale.
- **Step 6d** (`pipeline/06d_blend_prior.py`, r3.3; r3.4 reads r3.3's prior tables): an extinction-dependent seam correction and a smooth blend across the Edenhofer23 edge (g2b).

## 2. Step 6: one map per star

Each star takes its map from the first rule that applies:

| Order | Map | Where | Conversion to ZGR23 |
|---|---|---|---|
| 1 | ZeroNearby | $`d < 69`$ pc | $`E = 0`$, $`\sigma = 0.01`$ |
| 2 | Edenhofer23 | 69 pc $`\le d \le`$ 1.25 kpc | already in ZGR23 units |
| 3 | Bayestar19 | if `reliable_dist` and `converged` | $`E = 0.986\,E_{\rm B19}`$ |
| 4 | DECaPS | in footprint, reliable, converged, not infilled | $`E = 1.195\,E_{\rm DC}`$ |
| 5 | SFD | everything else (no 3D map) | $`E = 0.986\,E_{\rm SFD}`$, $`\sigma = 0.01`$ |

The conversions go through $`A_V`$: $`A_V = 2.74\,E_{\rm B19} = 3.32\,E_{\rm DC} = 2.74\,E_{\rm SFD}`$ and $`A_V = 2.779\,E`$. DECaPS is used only where Bayestar19 is unavailable, mostly south of declination $`-30°`$, the limit of Bayestar19.

**Edenhofer edge.** The code queries Edenhofer23 to $`d \le 1250`$ pc. The map is only defined to its last radial cell centre, 1244.6 pc, and `dustmaps` returns NaN beyond it. So about 108,000 stars at 1244.6–1250 pc fell through to Bayestar19, DECaPS or SFD. The paper says "within 1.25 kpc"; the effective switch is $`D_S = 1244`$ pc, and r3.3 uses that value.

**Value and uncertainty.**

- Edenhofer23: mean and standard deviation over its posterior samples.
- Bayestar19 and DECaPS: $`E_{\rm raw}`$ is the median of the released posterior samples. $`\sigma_{\rm raw}`$ is their standard deviation (ddof = 1).
- In the research code (`xp-ob`), $`\sigma_{\rm raw}`$ was half the 16–84% range for part of the stars. With 5 samples per pixel and distance, that is about 27% too low. It affected 735,039 Bayestar19 fit stars (22.8%). This is review finding 4. The release code uses the standard deviation for every star. On 20,000 random Bayestar19 stars, new/old $`\sigma_{\rm raw}`$ has median 1.27 (16–84%: 1.10–1.68). $`E_{\rm raw}`$ and the flags are unchanged. The r3.3 and r3.4 (Paper I) runs read the r3.3 prior tables built by the research code with the old convention (`RELEASES["r34"]` inherits r33's extinction tables), so their $`\sigma_E`$ differs from what the release code produces on the affected rows.

Figure: which map each queried source uses (median converted $`E`$ per HEALPix pixel, before the glue).

![Sky coverage of the dust maps](figures/p1_dust_maps.png)

## 3. Step 6c: per-map rules

Each map gets a scale $`s`$ and a fractional floor $`f`$:

```math
E_{\rm map} = s\,E_{\rm raw}, \qquad
\sigma_E = \sqrt{(s\,\sigma_{\rm raw})^2 + (f\,E_{\rm map})^2} .
```

The first term propagates the map's own uncertainty. The second is the scatter of real stars about the map, which the map's uncertainty does not include. The release settings (r3.2 to r3.4, `xpob/io.py`, keys `ext_prior_scale` and `ext_prior_frac`) are:

| Map | Scale $`s`$ | Floor $`f`$ |
|---|---|---|
| Edenhofer23 | 1 | 0.02 at $`E_{\rm map} \le 0.65`$, rising linearly to 0.10 at $`E_{\rm map} \ge 2`$ |
| Bayestar19 | glue (Section 4) | 0.15 |
| DECaPS | glue (Section 4) | 0.18 |
| SFD | saturation rule `satd` (below) | 0.35 |
| ZeroNearby | unchanged ($`E = 0`$, $`\sigma = 0.01`$) | none |

**SFD saturation (`satd`).** SFD integrates the whole sightline, so it is only an upper bound on a star's extinction. We let it saturate:

```math
E_{\rm map} = E_c(d)\left[1 - \exp\!\left(-\frac{E_{\rm raw}}{E_c(d)}\right)\right],
```

with $`E_c`$ = 0.75, 1.20, 1.35, 1.50, 1.80 at $`d`$ = 1.45, 1.90, 2.60, 3.50, 4.70 kpc, linear in $`\log d`$ between these knots and constant outside. Stars whose only prior is SFD are fitted. Up to r3.2 they were left out of the main table; from r3.3 they are kept with flag bit 1 (`sfd_only`; 101,091 stars in the r3.4 catalogue) and, within 5 kpc, are exempt from the E-pocket rule ([catalogue.md](catalogue.md) Section 2.2). Paper I gives the SFD floor as 35% of $`E_{\rm map}`$ (limitations, item g).

## 4. The glue (r3.2, "g1")

**The problem.** Converted to ZGR23 units, the maps do not agree. At the Edenhofer23 edge, on the same sightlines, Bayestar19 is 9–12% lower and DECaPS 16% higher. A star at 1.3 kpc would get a different prior from a star at 1.2 kpc behind the same dust.

**The fix.** We put Bayestar19 and DECaPS on the Edenhofer23 scale, map by map:

```math
E_{\rm map} = s_m(d)\,\bigl[1 + \beta_m\,(\min(|b|, 8°) - 2°)\bigr]\,
\frac{E_{\rm raw}}{\bigl[1 + (E_{\rm raw}/E_{c,m})^{n_m}\bigr]^{1/n_m}} .
```

- $`s_m(d)`$: a scale, linear in $`\log d`$ through knots at 1.25, 2.0 and 4.5 kpc, constant outside.
- $`\beta_m`$: a latitude term (per degree).
- $`E_{c,m}`$, $`n_m`$: a saturation at high extinction. A high map value is a noisy estimate, so the true extinction of such stars is lower on average. Also, a star behind $`E \gtrsim 2`$ is too faint for an XP spectrum unless it is very luminous.

Coefficients (`calibration/glue_coeff_g1.json`; they match the paper's table):

| Coefficient | Bayestar19 | DECaPS |
|---|---|---|
| $`s_m`$ at 1.25 / 2.0 / 4.5 kpc | 1.24 / 1.35 / 1.35 | 0.88 / 0.88 / 1.04 |
| $`E_{c,m}`$ | 4.8 | 2.0 |
| $`n_m`$ | 1 (gradual turnover) | 6 (follows the map to $`E_{\rm raw} \approx 1.5`$, flat near 2 above 2.5) |
| $`\beta_m`$ [deg$`^{-1}`$] | 0 | 0.018 |
| $`f_m`$ | 0.15 | 0.18 |

**How they were measured** (paper appendix):

- *Scale at 1.25 and 2.0 kpc:* the median ratio of Edenhofer23 to each map on 52,169 sightlines at 21 distances (0.15–8 kpc), using $`E_{\rm raw} < 0.8`$ only. Beyond 1.25 kpc, Edenhofer's lower-resolution 2 kpc reconstruction is the reference; it agrees with the main map to 1% where they overlap.
- *DECaPS beyond 2 kpc:* from its overlap with the glued Bayestar19 ($`l = 239°`$–$`270°`$ and near the Galactic centre), where the DECaPS scale rises by $`1.21 \pm 0.09`$ from 2.2 to 4 kpc.
- *Shape in $`d`$ and $`E`$:* from two external references, each tied to Edenhofer23 with its own objects inside 1.25 kpc: isochrone extinctions of 4,030 open clusters (Hunt & Reffert 2023) and spectroscopic $`A_V`$ of 40,484 hot stars (Rix et al. 2026, SDSS-V). Each has a free normalization. These come out at 1.02–1.03 for Bayestar19 and 0.99–1.00 for DECaPS, so the glued scale and the references agree to 3%.
- *Floors $`f_m`$:* clusters scatter by 5–10% (Bayestar19) and 10–16% (DECaPS) beyond their own errors; single hot stars by 14–17% and 17–20%. Clusters are a lower limit for single stars and hot stars an upper limit, so $`f = 0.15`$ and 0.18.

**Result.** With g1 the seam at 1.25 kpc closed to within 3% at the map level. With the r3.3 blend g2b (Section 5), which panels a and b below show, the step at the seam exceeds the steps between neighbouring distance shells by at most 1% (Paper I). The fitted extinctions of the r3.4 OB stars follow the prior on every map without jumps (panels c, d). In the r3.2 quick look, $`E_{\rm fit}/E_{\rm map}`$ for Bayestar19 stars fell from 1.13–1.19 (r3.1, before the glue) to 1.06–1.10. The OB count changed by +0.4% (r3.1 test batch; the number Paper I quotes).

![The dust maps put on one scale](figures/p1_dust_glue.png)

*The Paper I version of this figure (run r34d): panels a and b show the g2b prior at the map level, panels c and d the OB stars of the r3.4 run, against the converted maps (c) and the prior of the fit (d).*

## 5. The r3.3 blended prior ("g2b")

### Why: the 1.24 kpc seam

The g1 glue fixes the seam **on average**. A closer look (research note `2026-12-02_dust_seam.md`) found:

1. **An $`E`$-dependent residual.** At Edenhofer $`E`$ of 0.5–1.5, glued Bayestar19 is 0.92–0.95 of Edenhofer. At $`E < 0.2`$ it is 1.24–1.32 (less than 0.05 in $`E`$). One scale per distance cannot remove this.
2. **A step on high-$`E`$ OB sightlines.** $`E_{\rm map}`$ jumps by +0.27 across the switch, against +0.03–0.06 for control shells. The fitted $`E`$ follows part of it: +0.12 (Bayestar19) and +0.24 (DECaPS).
3. **Temperatures are not biased.** For stars with LAMOST or Rix et al. temperatures at 7–18 kK, the fitted colour agrees with the colour from the temperature relation to 0.02 mag on both sides of the seam. The free $`\Delta E`$ absorbs the step.
4. **The step in OB fraction is a selection effect.** OB star counts are smooth across the switch at every $`E_{\rm map}`$. Non-OB stars jump (×1.46 at $`E_{\rm map}`$ 0.8–1.5, ×7 at 1.5–3), because the map-based pre-selection admits reddened cool stars on high-$`E`$ sightlines of the deep maps. So the OB *fraction* steps down by about 6%, but OB completeness is not hurt. The cost is fit time.

r3.3 makes two changes, both at the switch.

### Change 1: an extinction-dependent seam factor ("g2")

For Bayestar19 and DECaPS, the g1 value is multiplied by a factor $`c_m`$ that depends on the glued extinction itself:

```math
E_{g}(d) = \bigl[1 + (c_m(E_{g1}) - 1)\,\phi(d)\bigr]\,E_{g1}(d),
```

- $`E_{g1}`$: the g1 prior of Section 4.
- $`c_m(E)`$: linear in $`\log E`$ through the knots below, constant outside.
- $`\phi(d)`$: 1 at $`d \le 1.25`$ kpc, falling linearly in $`\log d`$ to 0 at 2.0 kpc. So the correction acts at the seam and is gone where g1 was calibrated independently of the seam.

The width keeps the form of Section 3, with $`s = E_g/E_{\rm raw}`$ and the same $`f_m`$.

Coefficients (`calibration/glue_coeff_g2.json`, identical to the research copy):

| | knots in $`E`$ | $`c_m`$ |
|---|---|---|
| Bayestar19 | 0.075, 0.157, 0.274, 0.416, 0.603, 0.837, 1.102 | 0.735, 0.866, 0.957, 0.997, 1.028, 1.053, 1.052 |
| DECaPS | 0.087, 0.150, 0.262, 0.409, 0.590, 0.831 | 0.816, 0.917, 1.069, 1.047, 0.990, 0.948 |

They were fitted on the r3.1 stars at 1.0–1.244 kpc, where both Edenhofer23 and the deep map can be queried at the star's distance: 2.72 M stars in 34,287 HEALPix level-7 pixels for Bayestar19, 1.38 M in 10,694 for DECaPS. The fit uses per-pixel medians (at least 15 stars), binned by the geometric mean of the two pixel medians, in two passes. Knots below $`E = 0.05`$ are dropped as noise and $`c`$ is clipped to 0.6–1.3.

### Change 2: a blend across the edge

Instead of a hard switch at $`D_S = 1244`$ pc, the prior moves from Edenhofer23 to the deep map over $`D_0 = 1.0`$ kpc to $`D_1 = 1.4`$ kpc:

```math
w = \mathrm{clip}\!\left(\frac{d - D_0}{D_1 - D_0},\, 0,\, 1\right),
```

```math
E_A(d) = E_{\rm Eden}\bigl(\min(d, D_S)\bigr) + \max\bigl(0,\; E_g(d) - E_g(D_S)\bigr), \qquad
E_B(d) = E_g(d),
```

```math
E_{\rm map} = (1 - w)\,E_A + w\,E_B, \qquad
\sigma_E = (1 - w)\,\sigma_A + w\,\sigma_B .
```

- $`E_A`$ is Edenhofer23, continued beyond its edge by the deep map's *increment* from $`D_S`$ to $`d`$. Each term is continuous along a sightline, so their sum is too.
- $`E_B`$ is the g2 prior of the deep map, with width $`\sigma_B`$ from Section 3.
- $`\sigma_A`$ is the Edenhofer23 rule of Section 3 (floor 0.02 → 0.10) applied to $`E_A`$, with Edenhofer's own $`\sigma`$ at $`\min(d, D_S)`$. It does not include the uncertainty of the deep-map increment.
- $`w = 0`$ inside 1.0 kpc and $`w = 1`$ beyond 1.4 kpc, so the blend only changes stars in that shell.

**Which deep map.** It follows step 6's chain: reliable and converged Bayestar19, else DECaPS (in footprint, reliable, converged, not infilled), else SFD. Stars beyond $`D_S`$ keep step 6's map. Stars inside $`D_S`$ get the map the chain would choose at $`D_S`$. The deep-map values at $`d`$ and at $`D_S`$ are then used whatever their flags (they need only be finite and $`\ge 0`$).

**Missing values.**

- No deep-map value at $`D_S`$: zero increment.
- No deep-map value at $`d`$: use the value at $`D_S`$.
- No Edenhofer value at $`D_S`$: the deep map alone ($`w = 1`$).
- No deep map at all: Edenhofer alone ($`w = 0`$).
- Stars inside $`D_S`$ that have no Edenhofer value (step 6 fell back to a deep map) are not blended.

The `dust_map` column stays step 6's. Two new columns record the blend: `blend_w` ($`w`$; NaN outside the shell) and `dust_map_deep` (the deep map used).

**Edenhofer23 at $`D_S`$.** Reading Edenhofer23 at its edge through `dustmaps` loads all posterior samples into memory (about 60 GB). Instead, an edge table is built once by streaming the samples file in pixel chunks (about 12 GB, 2 minutes). It holds the integrated $`E`$ per pixel and sample at the last two radial centres (1237.6 and 1244.6 pc). It reproduces step 6's stored $`E`$ and $`\sigma`$ to $`10^{-5}`$ on 6,925 test stars.

The figure below shows the blend on one made-up sightline. The map curves are invented, but the rules and the Bayestar19 g2 coefficients are the real ones. On this sightline, glued Bayestar19 is 14% above Edenhofer23 at $`D_S`$. The r3.2 prior (grey dashed) jumps there. The r3.3 prior (black) moves smoothly from Edenhofer23 at 1.0 kpc to the glued map at 1.4 kpc.

![Blend schematic](figures/dust_blend_schematic.png)

*Script: `docs/figures/src/dust_blend_schematic.py`.*

### What it changes

All numbers are from the research run (`xp-ob`, research note `2026-12-02_dust_seam.md`).

- **Stars affected.** The blend shell holds 7,650,923 rows of the r3.1 tables, plus 83,445 and 61,305 rows of the two re-query tables. In 75-pc distance shells, the median of $`E_{\rm g2b}/E_{\rm g2}`$ is 0.995–1.001, so the blend adds no net bias.
- **Fit stars.** Over the r3.1 fit stars, $`E_{\rm r3.3}/E_{\rm r3.2}`$ has median 1.0000. It changes by more than 5% for 1.5% of them and by more than 10% for 0.7%.
- **Re-query pre-selection.** With g2b instead of g1, the re-query would select 5,782,829 targets instead of 5,782,849: 63 new (no spectra, not added) and 83 dropped. The g1 pre-selection is kept.

### Validation

**Shell ratios.** For each level-7 pixel, the median of $`E(\text{shell } i{+}1)/E(\text{shell } i)`$ in 80-pc shells. A smooth prior gives the same ratio across $`D_S`$ as in neighbouring shells. Columns are the pixel's $`E`$ at 1.16–1.24 kpc.

| Step across 1.24 kpc | $`E<0.2`$ | 0.2–0.5 | 0.5–1 | 1–1.5 |
|---|---|---|---|---|
| Bayestar19, r3.2 g1 | 1.299 | 1.046 | 0.959 | 0.928 |
| Bayestar19, r3.3 g2b | 1.075 | 1.029 | 1.013 | 1.025 |
| Bayestar19, neighbouring shells (r3.3) | 1.074–1.077 | 1.027–1.033 | 1.015–1.022 | 1.021–1.029 |
| DECaPS, r3.2 g1 | 1.228 | 0.992 | 1.014 | 0.941 |
| DECaPS, r3.3 g2b | 1.072 | 1.039 | 1.031 | 1.019 |
| DECaPS, neighbouring shells (r3.3) | 1.060–1.069 | 1.031–1.043 | 1.029–1.062 | 1.005–1.094 |

With g2b, the step at the switch cannot be told apart from its neighbours in any $`E`$ bin.

**Deep map against continued Edenhofer inside the shell** ($`E_B/E_A`$):

- Bayestar19: 1.00–1.08 at $`E < 0.2`$; 0.98–1.04 at 0.2–1; 0.94–0.99 at 1–1.5.
- DECaPS: 1.10–1.16 at $`E < 0.2`$; 1.00–1.07 at 0.2–0.5; 0.97–0.99 at 0.5–1; 0.86–0.96 at 1–1.5.
- SFD: much larger, from 0.62 at $`E`$ 1–1.5 to 1.15–1.21 at $`E < 0.2`$ (the SFD saturation rule against Edenhofer). The blend now spreads this difference over 400 pc instead of a step.

**Paired OB sightlines.** r3.2 OB stars with parallax S/N > 5, in level-5 pixels, with shells in the prior's own distance. Step in $`E_{\rm map}`$ across the switch:

| | r3.2 g1 | r3.3 g2b | control shells |
|---|---|---|---|
| Bayestar19 | $`+0.156 \pm 0.050`$ | $`+0.125 \pm 0.039`$ | +0.141 (2 pixels), +0.074 |
| DECaPS | $`+0.094 \pm 0.024`$ | $`+0.067 \pm 0.013`$ | +0.107, +0.042 |

(The +0.27 under "Why" used shells in $`1/\varpi`$ and the star's `dust_map` label. That set-up is biased: a Bayestar19-labelled star must have $`d > 1.244`$ kpc, so it sits farther along its sightline at the same $`1/\varpi`$.)

**Known residual.** About 500 Bayestar19 pixels with $`E < 0.05`$ still differ (Edenhofer/map ≈ 1.7). This is under 0.03 mag in absolute terms.

## 6. Status and differences between sources

- **Code status.** `pipeline/06d_blend_prior.py` is ported (commit 5898285; `xpob/io.py` lists 6d among r33's ported steps). It was checked against the research g2b tables on all rows and columns: the r33ext and r33extfar tables are identical; the r31 table is identical with the research $`\sigma_{\rm raw}`$, and with the release $`\sigma_{\rm raw}`$ only $`\sigma_E`$ on the seam rows differs (review finding 4). The release `r33` entry, and `r34` which inherits it, read the two g2b prior tables built by the research code (`extinction_params_r31_g2b.h5`, `extinction_params_r33ext_g2b.h5`).
- **$`\sigma_{\rm raw}`$ convention.** The research blend code takes the deep-map $`\sigma`$ as half the 16–84% range of the samples (step 6's old convention). The release 6d uses the standard deviation, as the release step 6 does (review finding 4). So, at fixed $`E_{\rm map}`$, the release $`\sigma_E`$ is somewhat wider than in the r3.3 and r3.4 runs, for Bayestar19 and DECaPS stars and in the blend shell.
- **Edenhofer edge.** The paper says 1.25 kpc. The code switches at 1244 pc in r3.3 and, in effect, at 1244.6 pc in step 6 (see Section 2).
- **SFD floor.** The code uses $`f = 0.35`$ for SFD; Paper I gives it (35% of $`E_{\rm map}`$).
- **Paper figure.** The glue figure is the Paper I version (r34d): panels c and d show the r3.4 OB stars.

## Sources

- Paper I: `data.tex` (Section "Extinction prior from 3D dust maps", Table "Dust-map extinction priors") and `appendix.tex` (Appendix "Dust map correction", Table of glue coefficients).
- Code: `pipeline/06_query_extinction.py`, `pipeline/06c_extinction_prior.py`, `pipeline/06d_blend_prior.py`, `xpob/io.py` (`RELEASES`), `xpob/fit.py` (`prior_sigma_E`).
- Coefficients: `calibration/glue_coeff_g1.json`, `calibration/glue_coeff_g2.json`.
