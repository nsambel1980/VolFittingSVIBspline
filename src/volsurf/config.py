"""All settings of the fit in one place."""
from dataclasses import dataclass, asdict, replace

# The nine SPX expiries of the SPX study (Cboe root, yymmdd): AM-settled standard monthlies / quarterlies.
# Config() itself fits every expiry in a chain; SPX_STUDY below reproduces the published SPX results.
DEFAULT_EXPIRIES = (("SPX", "261218"), ("SPX", "270115"), ("SPX", "270219"), ("SPX", "270319"),
                    ("SPX", "270617"), ("SPX", "270917"), ("SPX", "271217"), ("SPX", "280616"),
                    ("SPX", "281215"))


@dataclass(frozen=True)
class Config:
    # --- market data
    expiries: tuple = None            # (root, yymmdd) to fit; None = every expiry in the chain (>= min_days)
    min_days: float = 2.0             # expiries closer than this are skipped when expiries is None
    quote_x_lo: float = -float("inf") # quoted range used, in ATM standard deviations (default: all rows)
    quote_x_hi: float = float("inf")
    n_per_expiry: int = 0             # strikes per expiry used in the fit, evenly spaced; 0 = all
    one_sided: bool = True            # keep ask-only / bid-only quotes ([0, ask] / [bid, inf) in vol)
    min_half_spread: float = 1e-6     # floor on the half-spread in normalized price (market intake)
    parity_band: float = 0.08         # strikes within 8% of spot for the put-call-parity regression

    # --- quotes as vol intervals (quotes.py, likelihood.py)
    min_half_width: float = 2.5e-4    # floor on a quote's vol half-width (2.5 bp of vol)
    blur: float = 0.25                # interval edges blurred by blur * half-width
    mid_pull: float = 2.5             # mild pull to the mid: 1/2 ((sigma - mid) / (mid_pull h))^2; 0 = none

    # --- curves (curves.py)
    families: tuple = ("S3", "C5", "C8", "C12", "C16")   # the ladder each expiry chooses from (by evidence)
    z_range: tuple = None             # bump range in z = k / (sigma0 sqrt T); None = all quotes of the day x 1.02
    warp: float = 0.75                # knots uniform in u = warp asinh(z / warp)

    # --- joint fit (fit.py)
    lam_grid: tuple = (0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0)  # term-structure prior scales tried (evidence picks)
    refine_families: bool = True      # after the joint fit, try each expiry one level up / down (evidence)
    refine_window: float = 25.0       # ... only families within this many nats of the expiry's own best
    search_sweeps: int = 2            # sweeps of conditional family moves over the expiries
    search_min_gain: float = 1.0      # a family move is taken only if it gains this many nats (smaller gains
                                      # are left to the model average)
    max_iter: int = 150
    average_window: float = 10.0      # deliver the evidence-weighted average of every fit within this many nats
                                      # of the best (0 = the best fit alone)

    # --- events (events.py): jumps on a clean background where the forward ATF variance stands out
    max_events: int = 2               # 0 = no event search
    event_ratio: float = 2.0          # candidate intervals: forward ATF variance > event_ratio x the median
    event_candidates: int = 2         # at most this many candidate intervals per search round

    def with_(self, **kw):
        return replace(self, **kw)

    def to_dict(self):
        return asdict(self)


# The configuration of the published SPX results: nine monthly expiries, every quote on them.
SPX_STUDY = Config(expiries=DEFAULT_EXPIRIES)
