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
- **Events as jumps on a clean background:** an earnings date is found from the term structure (no calendar of
  dates needed) and modelled as a bimodal or Gaussian jump, so the expiries after it keep simple, smooth
  backgrounds and the W smile comes out of the jump.
- **Stable under small changes of the quotes:** the delivered surface is the evidence-weighted average of the
  best model and its neighbours, so a family choice that flips moves weights, not the surface.
- **Error bars on the output:** the Laplace posterior plus the spread between averaged models.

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

**Priors.** Each parameter has exactly one prior factor, so the joint prior is a normalized density for any
assignment of families and the evidence can compare them:
- the first expiry: weak priors on σ₀, s₂, ln c₂; for C5 and up, ln(C±) around the S3 wings of the same
  (s₂, c₂); bumps γ ~ N(0, τ²), τ per expiry by evidence;
- every later expiry: a heavy-tailed (Cauchy) random-walk step in ln T from its predecessor for each quantity
  the two share — (ln σ₀, s₂, ln c₂) always, ln C± if neither is S3, the bumps in the coarser family's space —
  and its own slice prior for the rest (the bump directions its predecessor lacks; wings after an S3). The
  heavy tail lets a real break through and smooths everything else; the scale λ is chosen by evidence.

(A first version compared quantities one side did not have — the bumps of an S3 slice, identically zero — which
puts a density on an identity and rewarded λ → 0 without end. The one-factor-per-parameter rule removes that.)

**Events** (`events.py`). An event between T_{j−1} and T_j multiplies every later expiry's price by an
independent martingale jump e^Y: c_i(k) = E[e^Y c_bg,i(k − Y)] for i ≥ j, where c_bg,i is the fitted curve, now a
background. Two laws: Gaussian (one parameter) and bimodal, ½N(a + μ, b²) + ½N(−a + μ, b²) (two parameters),
the one that makes a W smile. Prices are computed by Gauss–Hermite quadrature of out-of-the-money options (puts
below the forward, calls above, so the deep wings keep full precision) and inverted to vols. No arbitrage
carries over: a mixture of independent martingale jumps keeps call curves convex, and
E[e^Y c(k − Y)] ≥ c(k) (Jensen) while convolution preserves the order of call curves, so the background
calendar constraints suffice. Candidates are the intervals whose forward ATF variance exceeds twice the median;
an event is kept if it lowers the free energy, and the expiries after it then re-choose their families as
backgrounds.

**Constraints (hard).**
- per expiry: Durrleman's g ≥ 0 (written in f) on a grid uniform in u that reaches three times the bump range,
  f > 0, Lee σ₀√T·C± ≤ 1.95, a valid backbone;
- between neighbouring expiries: w_{i+1}(k) ≥ w_i(k) on the union of both slices' grids, and non-decreasing
  wing slopes.

Small margins (g ≥ 10⁻³, w_{i+1} ≥ (1 + 10⁻⁵) w_i) keep the conditions true between grid points.

**Fit.** A Gauss–Newton SQP: each step solves a QP with the linearized constraints (quadprog on a working set
of nearly active rows, scaled to unit diagonal and unit-norm rows; OSQP as fallback) with Levenberg–Marquardt
damping and an ℓ₁ merit function. The Hessian couples only neighbouring expiries. The procedure:
1. each expiry alone, every family, the bump scale τ by evidence → the start and a family per expiry;
2. the joint fit for each λ in a grid, λ by evidence;
3. events, as above;
4. families by sweeps of conditional moves: each expiry (and each pair of neighbours sharing a family) one
   family up or down, scored by its conditional free energy — a fit of a window of three or four expiries with
   the rest held, whose differences approximate those of the full free energy — and taken if it gains more than
   one nat; then one full joint fit checks the result, and λ is refined by halving / doubling;
5. **the model average:** every fit within 10 nats of the best, and every one-move neighbour of the best (scored
   conditionally), weighted by exp(−F). Prices are averaged, which keeps the surface free of arbitrage (a convex
   combination of arbitrage-free call surfaces is one) and makes it continuous in the quotes. Error bars are the
   within-model Laplace variance plus the spread between models.

**The complete surface** (`surface.Surface`, averaged by `surface.MixtureSurface`):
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
| 13 Nov | 2,750 | C12 C12 C12 C12 C8 C8 C8 C8 C16 | 0.25 | 99.82% | 0.28 | 4 | yes | 1.3 |
| 17 Nov | 2,750 | C12 C16 C16 C16 C12 C12 C12 C12 C8 | 0.125 | 99.78% | 0.25 | 5 | yes | 1.9 |
| 19 Nov | 2,768 | C16 × 9 | 0.25 | 99.60% | 0.28 | 10 | yes | 2.0 |

(Families of the best model; the delivered surface averages 2–9 models.) No event is found on SPX. The local-vol
model on the same quotes: 88.0 / 90.9 / 92.8% inside, price RMS 1.09 / 0.91 / 0.89 half-spreads, 12–19
minutes. S3 and C5 alone cannot fit SPX; the evidence wants 12–16 parameters per expiry, as Klassen reports.

Stability (19 Nov, every two-sided quote moved by ±0.1 half-width at random, refitted): the at-the-money core
(−4 to +2.5 ATM standard deviations) moves 0.004–0.017 vol points RMS per expiry, at most 0.04 of a half-width;
the largest move anywhere is 0.4 vol points, in the far put wing where half-widths are several vol points.
Figures per day in `results/days/<day>/`: `fit_vs_bidask.png`, `smiles.png`, `surface_3d.png`.

### Single-name stress test

`exp/07_single_name.py`: a synthetic single name with 16 expiries (weeklies to 2 years), an earnings jump,
dollar strikes, tick-rounded spreads and ask-only wings, 1,270 rows, fitted on every row.

| | parametric with events (this) | parametric, no events (previous) | local vol (`localvol-v1`) |
|---|---|---|---|
| price RMS (half-spreads) | 0.32 | 0.37 | 0.35 |
| band misses / ask breaches | 1 / 0 | 5 / 0 | 10 / 1 |
| IV error vs truth, RMS / max (vol pts) | 0.40 / 2.67 | 0.38 / 3.05 | 0.58 / 5.95 |
| refit after ±0.1 half-spread shocks: RMS / max implied-vol move (vol pts) | 0.04–0.09 / 0.36 | 0.21–0.25 / 1.4 | (local vol moved 0.36–0.46) |
| arbitrage-free | yes | yes | yes |
| seconds | 518 | 447 | 739 |

The event is found where the truth has it (between the 11 and 18 December expiries), bimodal, a = 0.149 and
b = 0.031 against the truth's ±0.15 log-moves blurred by 0.025. The backgrounds then need C5 before the event,
C8/C12 for the next eight expiries and C5 after; the same families, λ and event are chosen in the base and both
shocked fits. Every error against the truth is inside the quotes' half-widths (RMS 0.2–0.5 of a half-width per
expiry, never more than 0.93): the book's spreads, not the model, set the accuracy. The previous version's shock
moves were concentrated in the post-event expiries, where C12 bumps were imitating the event's W shape.

### Known limitations

- **Speed on single names:** a 16-expiry book takes about 8 minutes (an SPX day 1–2); most of it is the family
  sweeps after an event, where every price needs a Gauss–Hermite convolution and an implied-vol inversion.
- **Local optima:** the joint problem is not convex. The search fits from several starts (per-expiry ladders,
  background re-choice, warm starts) and keeps the best, but a different start can still land in a different
  optimum; the model average hides small switches, not large ones.
- **Event candidates** come from the forward ATF variance (twice the median); a small event spread over a long
  interval would not be tried.
- **Implied vol between expiries** comes from prices interpolated linearly in T: arbitrage-free, but its slope
  in T changes at each expiry (faint ridges in `surface_3d.png`).
- **Error bars** are Laplace (active constraints ignored) plus the spread over the averaged models; on the
  synthetic book the shock moves are 0.1–0.7 of them, so they are not too tight.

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

Tests: `pytest -q` (about 1 minute; `-m "not slow"` skips the end-to-end fits). `./reproduce.sh` rebuilds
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
| `fit` | the joint fit, term-structure prior, calendar constraints, family search, model average |
| `events` | events as jumps on the background: laws, convolution, detection inputs |
| `sqp` | Gauss–Newton SQP with hard inequality constraints |
| `surface` | the complete arbitrage-free surface, the model average, error bars |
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
