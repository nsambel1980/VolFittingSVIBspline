# Notes for agents and contributors

## What this is

An arbitrage-free implied-volatility surface from bid/ask vol quotes:
- each expiry is a parametric smile from the nested ladder S3 ⊂ C5 ⊂ C8 ⊂ C12 ⊂ C16 (`curves.py`), with the
  ATF vol σ₀, skew s₂ and curvature c₂ exact in every family;
- all expiries are fitted jointly (`fit.py`) to vol intervals (`likelihood.py`) with a heavy-tailed
  term-structure prior and hard butterfly / Lee / calendar constraints, by a Gauss–Newton SQP (`sqp.py`);
- family per expiry, bump scale and term-structure scale are chosen by Laplace evidence;
- events (`events.py`) are jumps on the background found from the forward ATF variance and kept by evidence;
- the delivered surface (`surface.MixtureSurface`) averages prices over the best model and its neighbours,
  weighted by evidence; `surface.Surface` completes each model between and beyond the expiries from prices.

The local-vol model (SSVI × local-variance B-splines, Dupire) lives on branch `localvol-v1`.

## Layout

| path | contents |
|---|---|
| `src/volsurf/` | the library (module map in README.md) |
| `tests/` | `pytest -q`: unit tests plus end-to-end fits (`-m "not slow"` skips those) |
| `exp/` | numbered scripts, each writing only to `results/<study>/`; `07_single_name.py` is the stress harness |
| `results/` | committed outputs from the reference snapshots and the synthetic single-name book |
| `data/` | `README.md` and `fetch.py` only; the chains are gitignored |

## Invariants: do not break these

1. **Never commit market data.** `data/*.json` stays out of git (Cboe redistribution terms). Check
   `git status` before every commit.
2. **Bid and ask only.** The likelihood sees vol intervals; no trades, no mids as data (the mid enters only as
   the mild pull inside the interval). Fit in vol with interval errors; never divide price errors by vega.
3. **σ₀, s₂, c₂ are exact in every family.** Bumps live in the null space of value, slope and curvature at
   z = 0 (`BumpGrid._null`); `test_atf_vol_skew_curvature_are_the_parameters` must pass. Levels must stay
   nested (`test_levels_are_nested_by_knot_insertion`).
4. **Bumps vanish outside [z_L, z_R].** The wings are the backbone's, so C± keep their meaning and Lee is a
   bound on two numbers.
5. **No arbitrage is a hard constraint**, never a penalty: `arbitrage.slice_constraints` per expiry and
   `JointPosterior.calendar` between expiries, with the margins `G_MIN` and `CAL_REL` that keep them true
   between grid points. `Surface.check()` must stay ≥ −1e-9 on every reference day.
6. **The delivered surface is built from prices** between and beyond expiries (linear in T between, a
   martingale extension after the last). Do not interpolate vols or parameters across T for delivery.
7. **Model selection uses the free energy** (Laplace evidence), not χ² or coverage. Compare F only on the
   same quotes and the same bump grid.
8. **One prior factor per parameter.** The first expiry has its slice prior; a later one a random-walk step from
   its predecessor for what they share (`pair_maps`) and its slice prior for the rest (`_prior_spec`). Never
   put a prior on a quantity a slice does not have (e.g. the bumps of an S3 slice): a density on an identity
   rewards lam -> 0 without end, which is what the first version did.
9. **Events act on prices of later expiries only**, as independent martingale jumps; the calendar constraints
   stay on the backgrounds (sufficient by Jensen and convex order). Convolve out-of-the-money options
   (`convolve_otm`), never in-the-money calls, or the deep wings lose their precision.
10. **Average prices, never vols or parameters**, across models: that is what keeps the average arbitrage-free.
11. **Quote time comes from the file** (`last_trade_time`); SPX AM expiries settle at 09:30 ET, others at 16:00.

## Conventions

- `k = ln(K/F)`, `z = k / (σ₀√T)`, `w` = total implied variance; prices are normalized calls `c = C/(D F)`.
- Errors are reported in **half-widths** (vol), **half-spreads** (price) and **vol points** (×100).
- `Config()` fits every expiry and every row of a chain; `config.SPX_STUDY` is the published SPX setup.
  `Config` is frozen: change it with `cfg.with_(...)`, and save `config.json` next to every result.
- Optimization runs in free coordinates (`slicefit.to_free`), where every hyperbola is valid; priors are
  densities in the natural parameters.
- Figures use `plotting.STYLE` and its palette. Keep the bid–ask band visible.
- Keep the library free of I/O except `market.load_chain`, `market.load_vol_csv` and `pipeline.save_day`.
- Both inputs (prices via `build_market_from_rows`, vols via `build_market_from_vols`) must produce the same
  market dict; `test_vols_give_the_same_market_as_prices` guards this.

## Running

```bash
pip install -r requirements.txt
export PYTHONPATH=src
pytest -q                                   # ~1 min
python exp/07_single_name.py --shocks       # the single-name stress harness
python -m volsurf fit data/SPX_20261119_1522.json --out results/tmp --spx-study
./reproduce.sh                              # quick; ./reproduce.sh full adds the warp study
```

An SPX day (2,750 quotes on nine expiries) fits in 1–2 minutes on one core; the 16-expiry synthetic single
name with its earnings event in about 8.
