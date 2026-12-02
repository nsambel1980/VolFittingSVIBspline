"""Shared test fixtures: a coarse configuration and synthetic quotes from a known SSVI truth."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volsurf.config import Config                     # noqa: E402
from volsurf.synthetic import ssvi_w, psi_law         # noqa: E402
from volsurf.market import build_market_from_vols     # noqa: E402

FAST = Config()
T_SYN = np.array([0.1, 0.25, 0.5, 1.0])
ETA, GAM, RHO = 1.2, 0.45, -0.7


def true_theta():
    return np.array([0.18, 0.19, 0.195, 0.20]) ** 2 * T_SYN


def true_iv(s, k):
    th = true_theta()[s]
    return np.sqrt(ssvi_w(k, th, psi_law(th, ETA, GAM), RHO) / T_SYN[s])


def synthetic_quotes(cfg=FAST, n_all=60, seed=0):
    """Bid / ask / mid vols on n_all strikes per expiry, in the form build_market_from_vols takes."""
    rng = np.random.default_rng(seed); expiries = []
    for s, T in enumerate(T_SYN):
        x_all = np.linspace(-3.5, 2.0, n_all); k_all = x_all * np.sqrt(true_theta()[s])
        iv_true = true_iv(s, k_all)
        hs = 0.0005 + 0.0002 * x_all ** 2                              # half spread in vol
        mid = iv_true + 0.4 * hs * rng.uniform(-1, 1, n_all)            # true vol always inside bid-ask
        expiries.append(dict(T=T, k=k_all, iv_bid=mid - hs, iv_ask=mid + hs, iv_mid=mid, label=f"syn{s}"))
    return expiries


def synthetic_market(cfg=FAST, n_fit=0, n_all=60, seed=0):
    mk = build_market_from_vols(synthetic_quotes(cfg, n_all, seed), cfg.with_(n_per_expiry=n_fit))
    for s, f in enumerate(mk["full"]):
        f["iv_true"] = true_iv(s, f["k"])
    return mk


@pytest.fixture(scope="session")
def synthetic():
    return synthetic_market()
