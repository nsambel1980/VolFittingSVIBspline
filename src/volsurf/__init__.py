"""volsurf: arbitrage-free implied-volatility surfaces from bid / ask quotes.

Each expiry is a parametric smile from a nested ladder S3 < C5 < C8 < C12 < C16 (ATF vol, skew, curvature, two
wing slopes, and B-spline bumps that keep those exact), fitted jointly across expiries to bid / ask vol intervals
with a heavy-tailed term-structure prior and hard butterfly / calendar / Lee constraints. Every size (family per
expiry, bump scale, term-structure scale) is chosen by the Laplace evidence.
"""
from .config import Config
from .market import build_market, build_market_from_vols, load_vol_csv
from .pipeline import run_day, fit_vols, save_day, parameters

__all__ = ["Config", "build_market", "build_market_from_vols", "load_vol_csv", "run_day", "fit_vols", "save_day",
           "parameters"]
__version__ = "0.2.0"
