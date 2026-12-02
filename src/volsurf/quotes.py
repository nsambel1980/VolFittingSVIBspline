"""Bid / ask quotes as implied-vol intervals: the only market information the fit uses (no trades).

For every quote in range the fit sees an interval in implied vol:

    two-sided   [sigma_bid, sigma_ask]
    ask-only    [0, sigma_ask]           (the bid is zero or at intrinsic value)
    bid-only    [sigma_bid, inf)

with a half-width h = (sigma_ask - sigma_bid) / 2 for two-sided quotes. One-sided quotes borrow h from the
nearest two-sided quote on the same side of the forward; h sets the blur of the interval edges and the mid pull
(likelihood.py). Prices stay in the market dict for price-space scoring.
"""
import numpy as np


def _borrow(k, h, two):
    """h at every quote: its own for two-sided, the nearest two-sided one on the same side otherwise."""
    out = h.copy()
    kt, ht = k[two], h[two]
    for i in np.where(~two)[0]:
        same = np.sign(kt) == np.sign(k[i]) if k[i] != 0 else np.ones(len(kt), bool)
        cand = np.where(same)[0] if same.any() else np.arange(len(kt))
        out[i] = ht[cand[np.argmin(np.abs(kt[cand] - k[i]))]]
    return out


def slice_quotes(mk, s, min_half_width=2.5e-4, used_only=True):
    """Vol intervals of expiry s: dict of k, lo, hi, mid (nan for one-sided), h, two, plus T and the ATF vol
    estimate from the market intake (the nearest two-sided mids)."""
    f = mk["full"][s]
    sel = f["used"] if used_only else np.ones(len(f["k"]), bool)
    k = f["k"][sel]
    lo = np.nan_to_num(f["iv_bid"][sel], nan=0.0)
    hi = np.where(np.isnan(f["iv_ask"][sel]), np.inf, f["iv_ask"][sel])
    two = (~f["one_sided"][sel]) & np.isfinite(hi) & (lo > 0)
    mid = np.where(two, 0.5 * (lo + hi), np.nan)
    h = np.where(two, 0.5 * (hi - lo), np.nan)
    if not two.any():
        raise ValueError(f"expiry {s}: no two-sided quotes")
    h = np.maximum(_borrow(k, np.nan_to_num(h, nan=1.0), two), min_half_width)
    T = float(mk["T"][s])
    return dict(k=k, lo=lo, hi=hi, mid=mid, h=h, two=two, T=T, sigma0=float(mk["info"][s]["atm_vol"]),
                c_bid=f["c_bid"][sel], c_ask=f["c_ask"][sel], label=mk["info"][s]["label"])


def all_quotes(mk, **kw):
    return [slice_quotes(mk, s, **kw) for s in range(mk["nT"])]


def initial_atf(q):
    """sigma0, s2, c2 from a weighted quadratic in z through the mids within |z| < 2 (falls back to a flat smile)."""
    sig0 = q["sigma0"]; z = q["k"] / (sig0 * np.sqrt(q["T"]))
    m = q["two"] & (np.abs(z) < 2.0)
    if m.sum() >= 5:
        A = np.c_[z[m], 0.5 * z[m] ** 2]
        y = (q["mid"][m] / sig0) ** 2 - 1
        wgt = 1 / q["h"][m]
        s2, c2 = np.linalg.lstsq(A * wgt[:, None], y * wgt, rcond=None)[0]
    else:
        s2, c2 = 0.0, 1.0
    return sig0, float(np.clip(s2, -3, 3)), float(np.clip(c2, 0.05, 20))
