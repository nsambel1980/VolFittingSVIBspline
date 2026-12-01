# VolFittingSVIBspline

An arbitrage-free implied-volatility surface for listed equity and index options, fitted to **bid and ask vols
only** (no trades). Each expiry is a parametric smile in the spirit of Klassen's C-curves, from a nested ladder
of families; all expiries are fitted jointly with hard no-arbitrage constraints. Every size — the family of
each expiry, the bump scale, the term-structure smoothness — is chosen by Bayesian evidence.

- **Parametric slices, no local vol, no PDE:** an SPX day (2,750 quotes, 9 expiries) fits in 1–2 minutes on
  one core.
- **Exact ATF quantities:** in every family the at-the-forward vol σ₀, skew s₂ and curvature c₂ are parameters,
  so their term structures can be smoothed directly.
- **Bid/ask as error bars:** a quote is the interval [σ_bid, σ_ask] (ask-only [0, σ_ask], bid-only
  [σ_bid, ∞)), with blurred edges and a mild pull to the mid.
- **No static arbitrage:** Durrleman's butterfly condition and Lee's wing bound per expiry, total variance rising
  in T at every strike between expiries, all as hard constraints; between and beyond the expiries the surface is
  built from prices so that the guarantees carry over.
- **Error bars on the output:** the Laplace posterior gives the uncertainty of every fitted vol.

The local-volatility model this repository started with (SSVI × local-variance B-splines, Dupire PDE) is kept on
branch [`localvol-v1`](../../tree/localvol-v1).

## The model

**Coordinates.** k = ln(K/F), z = k / (σ₀√T). Every curve is written as

  σ²(z) = σ₀² f(z),   f(0) = 1,  f′(0) = s₂,  f″(0) = c₂,  f(z) ≈ C± |z| as z → ±∞,

so σ₀√T·C± are the total-variance wing slopes (Lee: ≤ 2).

**The ladder S3 ⊂ C5 ⊂ C8 ⊂ C12 ⊂ C16** (the number is the parameter count):

| family | parameters | shape |
|---|---|---|
| S3 | σ₀, s₂, c₂ | the S3/SSVI hyperbola f = ½(1 + s₂z) + √(¼(1 + s₂z)² + ½c₂z²) |
| C5 | + C₊, C₋ | an SVI hyperbola with independent wing slopes, written in (s₂, c₂, C₊, C₋) |
| C8, C12, C16 | + 3, 7, 11 bumps | C5 + Σ γⱼ Bⱼ(u(z)), cubic B-splines in u = a·asinh(z/a) |

The bumps vanish beyond the bump range [z_L, z_R] (by default all quotes of the day), so the wings stay the
backbone's; they are restricted to zero value, slope and curvature at z = 0, so σ₀, s₂, c₂ stay exact. The
levels are nested by knot insertion: 9 uniform intervals in u, then the 4 midpoints nearest the money, then the
next 4. With a = 0.75 the knots are about 0.35 ATM standard deviations apart at the money and wide in the deep
wings (SPX puts are quoted to z ≈ −80 at one month).

**Likelihood.** For a quote with interval [lo, hi] and half-width h (one-sided quotes borrow h from the nearest
two-sided quote),

  −ln Lᵢ = −ln[Φ((hi − σ)/b) − Φ((lo − σ)/b)] + ½((σ − mid)/(2.5 h))²,   b = 0.25 h,

flat inside a wide spread, quadratic outside it, censored for one-sided quotes, convex in σ. Errors are in vol,
where the far wings carry wide error bars instead of the near-zero vegas that break price-space fits.

**Priors.**
- per expiry: weak priors on σ₀, s₂, ln c₂; for C5 and up, ln(C±) around the S3 wings of the same (s₂, c₂);
  bumps γ ~ N(0, τ²), τ chosen per expiry by evidence;
- term structure: a heavy-tailed (Cauchy) random walk in ln T on y = (ln σ₀, s₂, ln c₂, ln C₊, ln C₋, γ), the
  bumps compared in the finest level so expiries of different families line up. The heavy tail lets a real
  break through (an event) and smooths everything else. Its scale λ is chosen by evidence.

**Constraints (hard).**
- per expiry: Durrleman's g ≥ 0 (written in f) on a grid uniform in u that reaches three times the bump range,
  f > 0, Lee σ₀√T·C± ≤ 1.95, a valid backbone;
- between neighbouring expiries: w_{i+1}(k) ≥ w_i(k) on the union of both slices' grids, and non-decreasing
  wing slopes.

Small margins (g ≥ 10⁻³, w_{i+1} ≥ (1 + 10⁻⁵) w_i) keep the conditions true between grid points.

**Fit.** A Gauss–Newton SQP: each step solves a QP with the linearized constraints (quadprog on a working set
of nearly active rows; OSQP as fallback) with Levenberg–Marquardt damping and an ℓ₁ merit function. The
Hessian couples only neighbouring expiries. The procedure:
1. each expiry alone, every family, the bump scale τ by evidence → the start and a family per expiry;
2. the joint fit for each λ in a grid, λ by evidence;
3. each expiry one family up and down (where plausible), kept when the joint evidence improves;
4. the Laplace covariance and the complete surface.

**The complete surface** (`surface.Surface`):
- at an expiry: the fitted curve;
- between expiries: call prices interpolated linearly in T, which keeps convexity in strike and monotonicity
  in T exactly;
- before the first expiry: the first smile kept in z (butterfly-free as σ₀²T falls; calendar-free where
  f − z f′/2 ≥ 0, which is checked, otherwise prices mixed with intrinsic value);
- after the last expiry: the last terminal distribution times an independent lognormal martingale increment
  (Gauss–Hermite), arbitrage-free by construction.

## Results

### SPX

Three Cboe snapshots (13, 17 and 19 November 2026), the nine monthly expiries, every quote:

| day | quotes | families (by expiry) | λ | inside bid–ask | price RMS (half-spreads) | band misses | arbitrage-free | minutes |
|---|---|---|---|---|---|---|---|---|
| 13 Nov | 2,750 | C12 C12 C8 C8 C8 C8 C8 C8 C12 | 0.125 | 99.64% | 0.37 | 7 | yes | 1.0 |
| 17 Nov | 2,750 | C16 C16 C16 C16 C12 C12 C12 C12 C12 | 0.25 | 99.82% | 0.25 | 5 | yes | 1.8 |
| 19 Nov | 2,768 | C16 C16 C16 C16 C16 C16 C16 C8 C8 | 0.25 | 99.67% | 0.29 | 7 | yes | 2.0 |

The local-vol model on the same quotes: 88.0 / 90.9 / 92.8% inside, price RMS 1.09 / 0.91 / 0.89 half-spreads,
12–19 minutes. S3 and C5 alone cannot fit SPX (free energies 10³–10⁵ times larger); the evidence wants 12–16
parameters per expiry, as Klassen reports. Posterior error bars on the ATF vol are 0.005–0.07 vol points.
Figures per day in `results/days/<day>/`: `fit_vs_bidask.png`, `smiles.png`, `surface_3d.png`.

### Single-name stress test

`exp/07_single_name.py`: a synthetic single name with 16 expiries (weeklies to 2 years), an earnings jump,
dollar strikes, tick-rounded spreads and ask-only wings, 1,270 rows, fitted on every row.

| | parametric (this) | local vol (`localvol-v1`) |
|---|---|---|
| price RMS (half-spreads) | 0.37 | 0.35 |
| band misses / ask breaches | 5 / 0 | 10 / 1 |
| IV error vs truth, RMS / max (vol pts) | 0.38 / 3.05 | 0.58 / 5.95 |
| refit after ±0.1 half-spread shocks, RMS implied-vol move (vol pts) | 0.21 / 0.25 (max 1.4) | — (local vol moved 0.36–0.46) |
| arbitrage-free | yes | yes |
| seconds | 447 | 739 |

Evidence picks S3 for the three weeklies before the event, C12 and C8 across it and C5 for the long expiries
(term-structure scale λ = 0.0625, the low end of the grid). 16 expiries take longer than SPX's 9 because the
family refinement re-fits the whole surface for each candidate change.

### Known limitations

- **c₂ > 0.** An ATF vol maximum (a W smile before an event) is outside every family; the post-event expiries
  of the synthetic book sit at small c₂ and carry the largest vol errors. The Klassen answer — an event as a
  jump on a clean background — is the next step.
- **Implied vol between expiries** comes from prices interpolated linearly in T: arbitrage-free, but its slope
  in T changes at each expiry (visible as faint ridges in `surface_3d.png`).
- **Laplace error bars** ignore active constraints and the family choice: they are tight conditional
  uncertainties, not a full model average.

## Quick start

```bash
pip install -r requirements.txt
python data/fetch.py                        # today's Cboe SPX snapshot into data/ (see data/README.md)
PYTHONPATH=src python -m volsurf fit data/SPX_*.json --out results/mine --spx-study
```

```python
from volsurf import run_day, parameters
from volsurf.config import SPX_STUDY
res = run_day("data/SPX_20261119_1522.json", SPX_STUDY)   # Config() would fit every expiry in the chain
s = res["surface"]
s.iv_slice(3, k)               # implied vol of expiry 3 at log-moneyness k = ln(K/F)
s.iv(k, 0.4)                   # anywhere: implied vol at T = 0.4 (complete surface)
s.calls(k, 0.4)                # normalized call prices C / (D F)
s.iv_error(3, k)               # posterior sd of the fitted vol
res["checks"]                  # coverage, price score, arbitrage, error bars
parameters(res)                # per expiry: family, sigma0, s2, c2, C+, C-, bumps
```

### Your own chain

- **prices:** `build_market_from_rows(rows, spot, quote_time, cfg)`, rows of `root, ymd, cp, K, bid, ask`;
  a bid of 0 means ask-only;
- **implied vols:** `fit_vols(...)`:

```python
from volsurf import Config, fit_vols
res = fit_vols([
    dict(T=0.0838, strike=[6000, 6100, ...], forward=6712.4, iv_bid=[...], iv_ask=[...], label="2026-12-18"),
    dict(T=0.1603, k=[-0.31, -0.29, ...], iv_bid=[...], iv_ask=[...]),   # NaN for a missing side
], Config())
```

Vols are decimals; a missing bid or ask (NaN) makes the quote one-sided; with mid vols only, give
`half_spread`. From a CSV with one row per strike: `python -m volsurf fit-vols vols.csv --out DIR`.

Tests: `pytest -q` (about 2 minutes; `-m "not slow"` skips the end-to-end fits). `./reproduce.sh` rebuilds
`results/`.

## Repository

| | |
|---|---|
| `src/volsurf/` | the package; modules below |
| `tests/` | unit tests and end-to-end fits of a known surface |
| `exp/` | `01_fit_days.py` (SPX), `02_warp.py` (warp and bump range by evidence), `07_single_name.py` (stress book) |
| `results/` | outputs for the reference snapshots and the synthetic single-name book |
| `data/` | how to get the chains (not redistributed), plus checksums |
| `AGENTS.md` | invariants and conventions for contributors |

| module | contents |
|---|---|
| `market` | chain → forwards, discounts and normalized prices by put–call parity; or implied vols directly |
| `quotes` | bid/ask → vol intervals |
| `likelihood` | the interval likelihood in vol |
| `curves` | the ladder S3 ⊂ C5 ⊂ C8 ⊂ C12 ⊂ C16, bump grids |
| `arbitrage` | butterfly, positivity, Lee and backbone constraints |
| `slicefit` | one expiry: every family, evidence |
| `fit` | the joint fit, term-structure prior, calendar constraints, the whole procedure |
| `sqp` | Gauss–Newton SQP with hard inequality constraints |
| `surface` | the complete arbitrage-free surface and error bars |
| `diagnostics` | coverage, price score, arbitrage checks |
| `synthetic` | single-name books with a known truth |
| `plotting`, `pipeline` | figures; one day end to end |

## References

- G. Klassen, *Arbitrage-free parametric volatility surfaces and real-time fitting*, Global Derivatives,
  Chicago (2017).
- J. Gatheral, A. Jacquier, *Arbitrage-free SVI volatility surfaces*, Quantitative Finance 14 (2014).
- B. Dupire / S. Durrleman: the butterfly condition g(k) ≥ 0 on total implied variance.
- R. Lee, *The moment formula for implied volatility at extreme strikes*, Mathematical Finance 14 (2004).
- D. MacKay, *Bayesian interpolation*, Neural Computation 4 (1992).
- D. Goldfarb, A. Idnani, *A numerically stable dual method for solving strictly convex quadratic programs*,
  Mathematical Programming 27 (1983).

## License

See [LICENSE](LICENSE).
