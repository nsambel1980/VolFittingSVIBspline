"""Interval likelihood of bid / ask vol quotes.

A quote says the fair vol sigma lies in [lo, hi]. Quotes are not exact: the edges are blurred by a Gaussian of
width b = blur * h (h = the quote's half-width), so

    -ln L_i = -ln( Phi((hi - sigma) / b) - Phi((lo - sigma) / b) )  +  1/2 ((sigma - mid) / (pull * h))^2

where the second term (two-sided quotes only, pull ~ 2-3) is a mild preference for the middle of the spread.
Inside a wide spread the first term is ~0; outside it grows like 1/2 (distance / b)^2. One-sided quotes are
censored: an ask-only quote only bounds sigma from above. Both terms are convex in sigma.
"""
import numpy as np
from scipy.special import log_ndtr

_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _log_dPhi(a, b):
    """ln(Phi(b) - Phi(a)) for a < b, stable in both tails."""
    up = a > 0                                           # both edges above 0: use the upper tail
    la = np.where(up, log_ndtr(-a), log_ndtr(a)); lb = np.where(up, log_ndtr(-b), log_ndtr(b))
    big, small = np.where(up, la, lb), np.where(up, lb, la)
    with np.errstate(divide="ignore", invalid="ignore"):
        return big + np.log1p(-np.exp(small - big))


def _phi_ratio(x, logL):
    """phi(x) / L and x phi(x) / L, zero at x = +-inf."""
    fin = np.isfinite(x); xf = np.where(fin, x, 0.0)
    r = np.where(fin, np.exp(np.where(fin, -0.5 * xf ** 2 - _LOG_SQRT_2PI - logL, -np.inf)), 0.0)
    return r, xf * r


class VolLikelihood:
    def __init__(self, q, blur=0.25, pull=2.5):
        self.lo, self.hi, self.mid, self.h, self.two = q["lo"], q["hi"], q["mid"], q["h"], q["two"]
        self.b = blur * self.h
        self.pull = pull
        self.wp = np.where(self.two, 1 / (pull * self.h) ** 2, 0.0) if pull else np.zeros(len(self.h))
        self.n = len(self.h)

    def terms(self, sigma):
        """Per-quote -ln L, its first and second derivative in sigma."""
        a = (self.lo - sigma) / self.b; b = (self.hi - sigma) / self.b
        logL = _log_dPhi(a, b)
        ra, ara = _phi_ratio(a, logL); rb, brb = _phi_ratio(b, logL)
        r = rb - ra                                       # (phi(b) - phi(a)) / L
        v = -logL; d1 = r / self.b; d2 = ((brb - ara) + r ** 2) / self.b ** 2
        dm = np.nan_to_num(sigma - self.mid)
        return v + 0.5 * self.wp * dm ** 2, d1 + self.wp * dm, d2 + self.wp

    def __call__(self, sigma):
        return float(np.sum(self.terms(sigma)[0]))
