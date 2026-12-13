# The per-star likelihood and evidence

This note states the statistical model that XPOB3 fits to every star: the likelihood, the priors, how the
fit is searched, how the evidence of each model is computed, and how the binary flag is calibrated. It follows
the code in `xpob/` (fitter 1.3.1, the version of the Paper I run r3.4). Where the Paper I text says something
different, the code is followed and the difference is noted.

Code: `xpob/fit.py` (driver), `xpob/screen.py` (closed-form screen), `xpob/refine.py` (Gauss–Newton and
Laplace evidence), `xpob/select.py` (model posteriors, flags), `xpob/gof.py` and `xpob/holdout.py` (calibration),
`pipeline/09b_kappa_calibration.py`, `pipeline/09r_reject_grid.py`, `pipeline/11`–`14_*.py`.

![The method](figures/p1_method.png)

## 1. Data

- **Spectrum.** Each Gaia XP spectrum is sampled on $`L=60`$ pixels from 392 to 982 nm with GaiaXPy. Flux unit:
  $`10^{-18}`$ W m⁻² nm⁻¹. The 60×60 covariance $`\mathbf{C}_{\rm obs}`$ is propagated from the full BP/RP coefficient
  covariance, plus calibration floors as fractions of the flux: 0.1% correlated within BP and within RP, 0.5%
  correlated across the spectrum, and 0.5% per pixel.
- **Parallax** $`\varpi`$ (mas) and its error $`\sigma_\varpi`$.
- **Extinction prior** $`E_{\rm map} \pm \sigma_E`$ from 3D dust maps at the star's distance. $`E`$ is in the units of
  Zhang, Green & Rix (2023); $`A_V = 2.779\,E`$. $`\sigma_E`$ combines the map's own uncertainty with a fractional
  map-to-map scatter (0.15 $`E_{\rm map}`$ for Bayestar19, 0.18 for DECaPS, 0.35 for SFD; 0.02–0.10 $`E_{\rm map}`$ for
  Edenhofer23, rising with $`E_{\rm map}`$; [dust_prior.md](dust_prior.md) Section 3).
- **Extinction curve** $`\mathbf{A}`$: $`A_\lambda`$ per unit $`E`$ on the 60 pixels, in magnitudes.

## 2. The model for one template

**Data at 10 pc.** The spectrum is scaled to 10 pc with the inverse parallax and dereddened with the prior:

```math
\mathbf{f}_{10} = \mathbf{f}_{\rm obs}\,\left(\frac{100}{\varpi}\right)^{2} 10^{+0.4\,\mathbf{A}\,E_{\rm map}},
\qquad
\mathbf{C} = \mathbf{D}_g\,\mathbf{C}_{\rm obs}\,\mathbf{D}_g ,
```

with $`\mathbf{D}_g`$ the diagonal matrix of the same per-pixel factors (`fit.prepare`).

**Templates.** A template $`\mathbf{t}_j`$ is the mean dereddened, 10 pc XP spectrum of the main-sequence "members"
in one cell of the dereddened CMD (0.012 mag in $`(BP-RP)_0`$ by 0.1 mag in $`M_{G,0}`$, merged until each cell
has ≥ 25 members, ≥ 10 bluer than $`-0.25`$). Members: between the MIST ZAMS and TAMS, RUWE < 1.4,
`non_single_star` = 0, parallax S/N > 10 (> 5 at $`M_{G,0}<-3`$), $`E_{\rm map}<0.65`$. Each template carries labels
$`(BP-RP)_0`$ and $`M_{G,0}`$ and a fractional covariance $`\mathbf{F}_j`$ (Section 3).

| run | grid file | templates | κ |
|---|---|---|---|
| r3.2 | `r3p1/ms_r3p1_a10b1c3_cal.h5` | 2,043 | 0.02 in all colour bands |
| r3.3 | `attr_fix/ms_af_rej3_cal.h5` | 2,021 | 0.0193–0.0264 in 7 colour bands, on S + M |
| r3.4 (Paper I) | `attr_fix/ms_af_rej3d8_cal.h5` (D8) | 2,021 | 0.0002–0.027 in 7 colour bands, on S only; M at full weight |

![Templates](figures/p1_cmd_templates.png)

**Single star (MS).** For template $`j`$,

```math
\mathbf{m}_j(\theta) = e^{-u}\,\alpha\,\mathbf{t}_j \odot \exp\!\left(-\tfrac{\ln 10}{2.5}\,\mathbf{A}\,\Delta E\right)
= e^{-u}\,\alpha\,\mathbf{t}_j\,10^{-0.4\,\mathbf{A}\,\Delta E},
\qquad \theta = (\alpha, \Delta E, u),
```

with $`\odot`$ the element-wise product. The exponential is exact; only the screen (Section 4) linearises it.
The three parameters and their Gaussian priors:

- $`u = \ln k`$, the distance correction. $`\mathbf{f}_{10}`$ uses distance $`1/\varpi`$. A star at true distance $`r`$
  appears fainter by $`k = (\varpi r)^2`$. The prior is $`u \sim \mathcal{N}(m_u, s_u^2)`$, with $`m_u, s_u`$ the mean
  and sd of $`\ln k`$ under the distance posterior
  $`p(r\mid\varpi) \propto r^2 e^{-r/L}\,\mathcal{N}(\varpi;\,1/r,\,\sigma_\varpi^2)`$, $`L = 1.35`$ kpc
  (exponentially decreasing space density; `xpob/distance.py`). $`\ln k`$ is close to Gaussian down to
  parallax S/N ≈ 2; $`k`$ itself is not. The prior on $`u`$ is how the parallax enters the likelihood.
- $`\Delta E \sim \mathcal{N}(0, \sigma_E^2)`$, so $`E_{\rm fit} = E_{\rm map} + \Delta E`$.
- $`\alpha \sim \mathcal{N}(1, 0.03^2)`$, the freedom of a star to be brighter or fainter than its template
  within one 0.1 mag cell.

The likelihood constrains only the product $`e^{-u}\alpha`$ and $`\Delta E`$. The priors separate $`u`$ from $`\alpha`$:
a template too bright for the parallax pays through the prior on $`u`$. This is how the template choice and the
parallax together separate luminosity from distance. For the degrees of freedom the code counts 2 fitted
parameters per single-star fit: $`\nu_{\rm MS} = 58`$.

**Pair of stars (MS+MS).** Two templates $`i \le j`$ (twins $`i=j`$ allowed), one distance and one extinction:

```math
\mathbf{m}_{ij} = e^{-u}\,(\alpha_1 \mathbf{t}_i + \alpha_2 \mathbf{t}_j)\,10^{-0.4\,\mathbf{A}\,\Delta E},
\qquad \theta = (\alpha_1, \alpha_2, \Delta E, u),
```

with independent priors $`\alpha_{1,2} \sim \mathcal{N}(1, 0.03^2)`$ and the same priors on $`u`$ and $`\Delta E`$.
Because templates are absolute 10 pc spectra and $`\alpha \approx 1`$, the companion's brightness is set by its
template, and the total light must agree with the parallax. The secondary light fraction is
$`\ell = \min(l_1, l_2)/(l_1+l_2)`$ with $`l = \alpha \sum_\lambda t_\lambda`$. Pairs with $`\ell < 0.1`$ are excluded.
$`\nu_{\rm MSMS} = 57`$.

Amplitudes are projected onto $`\alpha \ge 0`$ after every iteration.

## 3. Covariance

For a candidate with template components $`\mathbf{c}_i = e^{-u}\,\mathbf{t}_i\,10^{-0.4\mathbf{A}\Delta E}`$,

```math
\mathbf{C}_\theta = \mathbf{C} + \sum_i \kappa_i\,\alpha_i^2\,\mathbf{D}_i\,\mathbf{F}_i\,\mathbf{D}_i,
\qquad \mathbf{D}_i = \mathrm{diag}(\mathbf{c}_i),
```

r3.4 (D8; Paper I Sec. 3.2, App. B): the template term is $`\kappa_t\mathbf{S}_t + \mathbf{M}_t`$, i.e. κ scales only the
intrinsic shape scatter $`\mathbf{S}`$ and the uncertainty of the mean $`\mathbf{M}`$ enters at full weight (up to r3.3:
$`\kappa(\mathbf{S}+\mathbf{M})`$). The fitter is unchanged: it multiplies the stored $`\mathbf{F}`$ by
$`\kappa_0 = 0.02`$, and the D8 grid stores scatter_frac $`= \kappa_t\mathbf{S}_t/\kappa_0`$ and mean_cov_frac
$`= \mathbf{M}_t/\kappa_0`$ (header TCOVFORM).

i.e. a fractional covariance applied to the model, not to the data (`refine.py`). It is re-evaluated at the
current $`\theta`$ in every Gauss–Newton iteration. No term depends on the data, which avoids the bias of a
data-scaled fractional error (Peelle's pertinent puzzle).

$`\mathbf{F}_j`$ has two parts (`gridlib.raw_templates`, step 9):

1. **Intrinsic shape scatter** of the members about their mean, as a fraction of the mean flux, minus the
   members' own measurement covariance, with the grey and extinction directions projected out (those are
   fitted), clipped to be positive semi-definite, and shrunk toward the pool of all templates with weight
   $`(n-1)/(n-1+\nu_0)`$. It is capped at 3× the scatter of CMD neighbours.
2. **Uncertainty of the mean**: member covariance / $`n`$, as a fraction.

**Calibrating κ.** The raw scatter does not give $`\chi^2`$ of the right size. One scale per colour band is fitted:

- r3.1/r3.2 (step 9b): fit grid members at several κ; per $`(BP-RP)_0`$ band interpolate $`\ln\kappa`$ to the
  member median $`\chi^2_{\rm MS} = 57.3`$, the median of $`\chi^2_{58}`$. Result: 0.0200–0.0203 in every band, so
  κ = 0.02 flat. (An earlier draft said "57 degrees of freedom"; the code targets the median of $`\chi^2_{58}`$.)
- r3.3 (step 9r): members whose $`\chi^2`$ against their own template (leave-one-out corrected) exceeds 3× the
  median of their colour–$`E`$ bin are rejected, iteratively, and the templates rebuilt. κ per band (7 bands,
  log-interpolated in colour) is then set by damped multiplicative updates so that the kept members' median
  $`\chi^2`$ equals the median the same members have against the r3.1 grid at κ = 0.02. So the r3.3 target is
  anchored to the r3.1 calibration, not to 57.3 directly.
- r3.4 (D8): the same per-band target, with κ applied to $`\mathbf{S}`$ only and $`\mathbf{M}`$ at full weight
  (grid header KAPCAL, KAPBANDS): κ_t = 0.0002 and 0.0026 in the two bluest bands, 0.015–0.027 elsewhere.

## 4. The objective and the search

For template (or pair) $`j`$, define

```math
\Phi_j(\theta) = \underbrace{(\mathbf{f}_{10}-\mathbf{m}_j)^{\!\top}\mathbf{C}_\theta^{-1}(\mathbf{f}_{10}-\mathbf{m}_j)}_{\chi^2_j}
+ \underbrace{(\theta-\mu)^{\!\top}\Lambda\,(\theta-\mu)}_{\chi^2_{{\rm prior},j}},
```

with $`\mu, \Lambda`$ the prior means and the diagonal prior precision ($`1/0.03^2`$, $`1/\sigma_E^2`$, $`1/s_u^2`$).

**Stage 1: closed-form screen** (float32, every template and every pair; `screen.py`). Whitening with
$`\mathbf{C}`$ and linearising the extinction, $`\mathbf{y} \approx a\mathbf{T} + c\,\mathbf{U}`$ with
$`\mathbf{T}=\mathbf{W}\mathbf{t}`$, $`\mathbf{U}=\mathbf{W}(\mathbf{A}\odot\mathbf{t})`$, $`c \approx -a\,\Delta E`$.
Distance and $`\alpha`$ are folded into one amplitude $`a = k\alpha`$ with an equivalent Gaussian prior,
$`\mathrm{var}(a) = (e^{s_u^2}-1) + 0.03^2`$ (for pairs, the distance part is shared, giving a 2×2 prior covariance).
The model is then linear-Gaussian, so the MAP is one 2×2 (single) or 3×3 (pair) solve and the evidence is exact
for the linear model:
$`\ln Z^{\rm lin} = -\Phi_{\min}/2 - \tfrac12\ln\det\mathbf{H} + \tfrac12\ln\det\Lambda`$, $`\mathbf{H} = \mathbf{M}^\top\mathbf{M}+\Lambda`$.
The single-star screen ranks with an approximate covariance $`\mathbf{C} + \kappa\,\mathbf{D}_m\mathbf{F}_{\rm pool}\mathbf{D}_m`$
($`\mathbf{D}_m`$ from the best screened template; $`\mathbf{F}_{\rm pool}`$ the member-weighted mean $`\mathbf{F}`$);
the pair screen ranks with $`\mathbf{C}`$ alone. Near-singular $`\mathbf{H}`$ (in float32) are kept for ranking but
left out of evidence sums.

**Stage 2: Gauss–Newton refinement** (`refine.py`) of the screen's best candidates with the exact model and
$`\mathbf{C}_\theta`$: iteratively reweighted Gauss–Newton, up to 10 iterations, steps in $`\Delta E`$ and $`u`$ capped at 2
per iteration. In the code all candidates are iterated in float32 and the 2 best per star (by $`\Phi`$) are then
polished for 2 iterations in float64; reported values of the best candidate are float64.

**Extinction search.** Temperature and extinction are nearly degenerate in XP: a hot star behind much dust
looks like a cooler star behind less (figure: [figures/p1_tseq.png](figures/p1_tseq.png)). Each model searches
$`E`$ in two stages, from its own candidates only. Neither model seeds or constrains the other.

- **MS.** Stage 1: dereddening at $`E_s = sE_{\rm map}`$ for $`s \in \{0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25\}`$
  (prior still centred on $`E_{\rm map}`$), screen, refine 12 candidates per start. $`E^*`$ = the $`E`$ of the refined
  solution with the highest $`\ln Z_j`$. Seeds: the 4 best refined templates per start, de-duplicated (each
  template keeps its best $`E`$), at most 16. Stage 2: deredden at $`E^*`$, screen, refine the top 64 plus the seeds
  (each seed from its own $`E`$).
- **MS+MS.** Stage 1: pair screens at $`s \in \{0.35, 0.6, 0.85, 1.1\}`$, best 8 pairs each refined once from
  their own start. The best refined pair sets $`E^*_{\rm MSMS}`$; its 16 best refined pairs are seeds. Stage 2:
  pair screen at $`E^*_{\rm MSMS}`$ (top 128) plus the seeds, refined once.

Paper I describes the search as "nine trial extinctions from 0.2 to 1.25 times $`E_{\rm map}`$"; the two-stage
structure and the separate four-start pair search are code details.

## 5. Evidence and model posteriors

**Per candidate (Laplace).** At the refined optimum $`\hat\theta`$ (`refine.py`):

```math
\ln Z_j = -\tfrac12\Phi_j(\hat\theta) - \tfrac12\ln\det\!\left(\mathbf{J}^\top\mathbf{C}_{\hat\theta}^{-1}\mathbf{J} + \Lambda\right)
+ \tfrac12\ln\det\Lambda - \tfrac12\left[\ln\det\mathbf{C}_{\hat\theta} - \ln\det\mathbf{C}\right],
```

with $`\mathbf{J} = \partial\mathbf{m}/\partial\theta`$. The Hessian is the Gauss–Newton one. The constant
$`-\tfrac12\ln\det(2\pi\mathbf{C})`$ is common to every candidate and model of a star and is dropped; the
$`(2\pi)^{P/2}`$ factors of prior and Laplace integral cancel. So $`\ln Z_j`$ is comparable between MS ($`P=3`$) and
MS+MS ($`P=4`$).

**Per model.** With a uniform prior over the $`M`$ templates (MS) or the $`M(M+1)/2`$ unordered pairs (MS+MS):

```math
\ln Z_{\rm model} = \ln\!\Big[\sum_{j\in\mathcal{R}} e^{\ln Z_j}
+ e^{\delta}\!\!\sum_{j\notin\mathcal{R}} e^{\ln Z^{\rm lin}_j}\Big] - \ln N_{\rm model},
\qquad N_{\rm MS} = M,\; N_{\rm MSMS} = \tfrac{M(M+1)}{2}.
```

$`\mathcal{R}`$ is the set of refined candidates of stage 2 (screen top-$`k`$ plus seeds), counted exactly; every
other template or pair enters through the linear screen evidence ("tail"), each counted once. The tail is put on
the refined scale with a per-star offset $`\delta`$ = refined minus screen evidence of the screen's best candidate.
For MS+MS the tail matters: a faint secondary spreads its evidence over many pairs. Column
`<model>_lnZ_model`; `<model>_lnZ` is the best candidate alone.

**Model posteriors** (`select.py`), with equal model priors by default:

```math
P_{\rm MSMS} = \frac{Z_{\rm MSMS}}{Z_{\rm MS}+Z_{\rm MSMS}}, \qquad P_{\rm MS} = 1 - P_{\rm MSMS},
\qquad \texttt{log10\_odds\_msms} = \log_{10}\frac{Z_{\rm MSMS}}{Z_{\rm MS}} .
```

With $`M = 2021`$ (r3.4; 2,043 for r3.2), the uniform pair prior costs $`\ln[(M+1)/2] \approx 6.9`$ nats ($`\approx 3.0`$ dex) per pair
relative to one template, before the sum over pairs.

## 6. Template choice and labels (tempered pick, r3.2–r3.4)

The reported best template is the refined candidate with the lowest score. Without tempering the score is
$`\Phi_j`$. With `pick_temper` (r3.2 to r3.4):

```math
\mathrm{score}_j = \frac{\chi^2_j}{T} + \chi^2_{{\rm prior},j},
\qquad T = \mathrm{clip}\!\left(\min_{j\in\mathcal{R}}\frac{\chi^2_j}{\nu},\;1,\;3\right),
\qquad \nu = 58\ (\mathrm{MS}),\ 57\ (\mathrm{MS{+}MS}).
```

Reason: where no template fits well ($`\chi^2/\nu \approx`$ 1.5–3.5, mostly $`E_{\rm map}>0.65`$), $`\chi^2`$
differences between templates of one colour (10–30) outweigh a 2–3σ parallax pull (4–9). $`T=1`$ where the model
fits. The cap at 3 keeps the spectrum relevant for stars no template describes.

The evidence-weighted labels (`ms_bp_rp_marg`, `ms_mg_marg`, `ms_dE_marg`, mass, …) are means over the refined
candidates with weights $`w_j \propto \exp[\ln Z_j + \tfrac12\chi^2_j(1-1/T)]`$, i.e. the data term tempered by $`T`$.
$`E_{\rm fit} = E_{\rm map}`$ + `ms_dE_marg`, so the released $`E_{\rm fit}`$ uses the tempered weights.

Tempering is **not** used in the MS stage-1 $`E`$ search, in MS+MS stage 1, or in any evidence: the candidates,
their $`\chi^2`$, priors, $`\ln Z_j`$ and $`\ln Z_{\rm model}`$ are those of the untempered fit. The model
comparison is therefore unchanged. Column `<model>_T`.

## 7. Goodness of fit

- `gof_p`: $`\chi^2`$ survival probability of the best model's best candidate, with $`\nu = 60 - n_{\rm par}`$,
  $`n_{\rm par} = 2`$ (MS) or 3 (MS+MS).
- `gof_p_emp`: the members' $`\chi^2_{\rm MS}`$ is not $`\chi^2_{58}`$ (too large at $`G<10`$, narrow core and heavy
  tail at $`G`$ = 10–12, close only at $`G>14`$). So each star is ranked against held-out members (step 11, half B,
  fitted with a grid built from half A) in its cell of map-dereddened $`(BP-RP)_0`$ × $`G`$:

```math
p_{\rm emp} = \frac{\#\{\chi^2_{\rm ref} \ge \chi^2 + n_{\rm par} - 2\} + 1}{n_{\rm ref} + 1},
```

  cells widened (in $`G`$, then colour) to $`n_{\rm ref} \ge 2000`$. Stars with $`p_{\rm emp} < 10^{-3}`$ are flagged as
  poor fits and left out of the main table.

## 8. Binary detection

**Statistic and rule** (`holdout.detected`). A star is detected as MS+MS if $`P_{\rm MSMS} > P_{\rm MS}`$,
$`\log_{10}(Z_{\rm MSMS}/Z_{\rm MS}) > T^*_b`$, $`p_{\rm emp} \ge 10^{-3}`$ and $`\ell \ge 0.1`$. The threshold $`T^*_b`$
depends on the bin $`b`$ of $`(BP-RP)_{0,\rm fit}`$ (10 bins, edges −0.6, −0.35, −0.25, −0.15, −0.1, −0.058, 0, 0.1,
0.3, 0.6, 1.0; end bins open).

**Null** (step 11). Members are split into halves A/B by a hash of `source_id`, stratified by CMD cell. A grid
is built from A, with the full grid's κ (r3.3 and r3.4: step 9r builds the A grid with its own rejection and κ;
r3.4's held-out run is `holdout_r34rej3d8_s0`). Up to 400,000 B members are fitted exactly as science stars. In each
bin, $`\mathrm{FP}_b(T)`$ = fraction of B members detected at threshold $`T`$.

**Threshold** (step 13). $`T^*_b`$ = the smallest $`T`$ on a grid from −1 to 60 whose one-sided 95% Clopper–Pearson
upper limit on $`\mathrm{FP}_b`$ is ≤ 1%. The GOF used here is computed out of sample (each null star ranked
against the half of B that excludes it).

**Completeness** (step 12). 100,000 injections: a B member's real spectrum plus a companion, an A-grid template
0–4 mag fainter in $`M_G`$ (uniform), perturbed by its own template scatter, sharing the base fit's distance and
$`\Delta E`$, with approximate added photon noise. Fitted like a real star. $`C_b(T^*)`$ = fraction detected.

**Candidate tier** (r3.3, r3.4). The same rule at a looser $`T^{\rm cand}_b`$: 95% upper limit on FP ≤ 10%, only in bins
with lower edge ≥ −0.1 (late B and A). About one single member in ten passes it.

**Caveat.** The null members include unresolved binaries (RUWE and `non_single_star` remove only some). FP is
therefore an upper bound on the single-star false-positive rate, the thresholds are conservative, and the
detected fraction cannot be turned into a binary fraction. Injection base stars may themselves be binaries,
which biases completeness low.

Paper I values (r3.4 held-out run): for mass ratio $`q \ge 0.5`$ the strict flag recovers 3–4% of injected pairs
(O/B and late B/A), and the candidate tier 47% of the late-B/A pairs. Held-out late-B/A members reach
$`\Delta\chi^2 \approx 59`$ at their 99th percentile, while injected pairs ($`q \ge 0.3`$) have a median of 4–7: the
template floor, not noise, limits detection there. With perfect templates and a perfect parallax, no pair with a
primary hotter than 14 kK reaches $`\Delta\chi^2 = 10`$ (at most 6 above 15 kK).

![Binaries](figures/p1_binary_physics.png)

## 9. Points worth a statistician's scrutiny

1. **Uniform template prior.** Every template (and every pair) gets equal prior mass, whatever its member count
   or the true occupancy of the CMD. The pair prior is uniform over template pairs, not over mass ratio. Both
   affect $`\ln Z_{\rm model}`$ and so the odds; the threshold calibration absorbs the overall offset only per
   colour bin.
2. **Laplace accuracy.** The Hessian is Gauss–Newton and ignores the $`\theta`$-dependence of $`\mathbf{C}_\theta`$;
   the $`\alpha\ge0`$ bound and the non-linear $`\exp(-A\Delta E)`$ are not treated. Each candidate is integrated
   around one mode, so a template whose $`\Delta E`$ posterior is bimodal (the hot/dusty vs cool/clear
   degeneracy) contributes one mode only. The tail comes from a linearised screen with a single per-star offset.
3. **Tempering is ad hoc.** $`T`$ is a heuristic, capped at 3. It changes the reported template and the weighted
   labels (including $`E_{\rm fit}`$) but not the evidence, so labels and model posteriors come from different
   weightings.
4. **κ calibration on members.** κ is set so that the members' median $`\chi^2`$ matches a target; only the median,
   not the shape. In 9b the members are fitted with templates they helped build (in sample). Members are
   nearby ($`E<0.65`$, high parallax S/N); science stars at high $`E`$ are not represented, and their $`\chi^2/\nu`$ of
   1.5–3.5 suggests missing covariance (extinction-curve variations) there.
5. **Contaminated null.** The false-positive calibration uses members that contain real binaries. The null
   also has the members' distribution in $`E`$, $`G`$ and parallax S/N, not that of the science sample; thresholds
   depend on colour only.
6. **Distance prior.** The exponential space-density prior ($`L=1.35`$ kpc) is generic, not specific to OB stars,
   and matters at low parallax S/N, where it shapes the prior on $`u`$ and so the luminosity.
7. **Model posteriors** $`P_{\rm MS}`$, $`P_{\rm MSMS}`$ use equal model priors and are not calibrated
   probabilities; the calibrated quantity is the detection rule at $`T^*_b`$.
