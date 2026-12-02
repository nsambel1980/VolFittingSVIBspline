"""Events (earnings, announcements) as jumps on a clean background, after Klassen.

An event between expiries T_{j-1} and T_j multiplies the price at every later expiry by an independent
martingale jump e^Y, so for i >= j the delivered smile is

    c_i(k) = E[ e^Y c_bg,i(k - Y) ]          (normalized calls, k = ln K/F)

where c_bg,i is the fitted curve of expiry i, now a *background* whose term structure stays smooth through the
event. Two jump laws (the evidence picks):

    gauss     Y ~ N(-b^2/2, b^2)                                            one parameter, b
    bimodal   Y ~ 1/2 N(a + mu, b^2) + 1/2 N(-a + mu, b^2),  mu = -b^2/2 - ln cosh a     a, b

The bimodal law is what makes a W smile (an ATF vol maximum) after an earnings date. Several events compose by
convolution: the mixtures multiply out.

No arbitrage carries over: a mixture of independent martingale jumps keeps a call curve convex with the right
limits (butterfly), and E[e^Y c(k - Y)] >= c(k) by Jensen while convolution preserves the order of call curves,
so background calendar constraints give calendar-free delivered prices across and after the event.
"""
import numpy as np

from .black import call, otm, implied_w_otm

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(32)
GH_W = GH_W / GH_W.sum()

KINDS = {"gauss": 1, "bimodal": 2}
PRIOR = {"a": (np.log(0.05), 1.0), "b": (np.log(0.03), 1.0)}       # ln a, ln b ~ N(mean, sd^2)


class Event:
    def __init__(self, j, kind="bimodal"):
        if kind not in KINDS:
            raise ValueError(f"event kind must be one of {list(KINDS)}")
        self.j, self.kind, self.n = int(j), kind, KINDS[kind]

    def natural(self, xi):
        """(a, b) from free coordinates (ln a, ln b) / (ln b)."""
        return (0.0, float(np.exp(xi[0]))) if self.kind == "gauss" else (float(np.exp(xi[0])), float(np.exp(xi[1])))

    def components(self, xi):
        a, b = self.natural(xi)
        if self.kind == "gauss":
            return [(1.0, -0.5 * b * b, b * b)]
        mu = -0.5 * b * b - np.log(np.cosh(a))
        return [(0.5, a + mu, b * b), (0.5, -a + mu, b * b)]

    def prior(self, xi):
        """-ln prior density in (a, b) (a lognormal each), and its gradient / Hessian in xi (exact: Gaussian in
        xi plus the Jacobian term ln a + ln b, linear in xi)."""
        names = ["b"] if self.kind == "gauss" else ["a", "b"]
        v, g, H = 0.0, np.zeros(self.n), np.zeros((self.n, self.n))
        for m, nm in enumerate(names):
            mean, sd = PRIOR[nm]
            r = (xi[m] - mean) / sd
            v += 0.5 * r * r + np.log(sd) + 0.5 * np.log(2 * np.pi) + xi[m]
            g[m] = r / sd + 1.0; H[m, m] = 1 / sd ** 2
        return v, g, H

    def start(self, excess_variance):
        """Free coordinates for an event carrying `excess_variance` of log-return variance."""
        s = np.sqrt(max(excess_variance, 1e-6))
        return np.r_[np.log(s)] if self.kind == "gauss" else np.r_[np.log(0.8 * s), np.log(0.6 * s)]

    def variance(self, xi):
        a, b = self.natural(xi)
        return a * a + b * b


def mixture(events, xis, i):
    """The combined jump law (weights, means, variances) acting on expiry i, or None if no event precedes it."""
    comps = [(1.0, 0.0, 0.0)]; any_ = False
    for ev, xi in zip(events, xis):
        if i >= ev.j:
            any_ = True
            comps = [(w1 * w2, m1 + m2, v1 + v2) for w1, m1, v1 in comps for w2, m2, v2 in ev.components(xi)]
    return comps if any_ else None


def convolve(fun, k, comps):
    """E[e^Y fun(k - Y)] for Y a Gaussian mixture (fun: normalized call or put prices of the background)."""
    k = np.asarray(k, float); out = np.zeros_like(k)
    for w, m, v in comps:
        Y = m + np.sqrt(v) * GH_X
        kk = k[:, None] - Y[None, :]
        c = fun(kk.ravel()).reshape(kk.shape)
        out += w * (c * np.exp(Y)[None, :]) @ GH_W
    return out


def convolve_calls(cfun, k, comps):
    return convolve(cfun, k, comps)


def convolve_otm(wfun, k, comps):
    """Out-of-the-money prices (puts for k < 0, calls for k >= 0) after the jumps, each convolved as its own
    option type so that deep wings keep full relative precision. wfun(k): background total variance."""
    k = np.asarray(k, float); out = np.empty_like(k)
    put = k < 0
    def p_fun(kk):
        return _put(kk, wfun(kk))
    def c_fun(kk):
        return _call(kk, wfun(kk))
    if put.any():
        out[put] = convolve(p_fun, k[put], comps)
    if (~put).any():
        out[~put] = convolve(c_fun, k[~put], comps)
    return out


def _put(k, w):
    from scipy.special import ndtr
    sw = np.sqrt(np.maximum(w, 1e-300)); d1 = -k / sw + sw / 2
    return np.maximum(np.exp(k) * ndtr(-(d1 - sw)) - ndtr(-d1), 0.0)


def _call(k, w):
    from scipy.special import ndtr
    sw = np.sqrt(np.maximum(w, 1e-300)); d1 = -k / sw + sw / 2
    return np.maximum(ndtr(d1) - np.exp(k) * ndtr(d1 - sw), 0.0)


def event_otm(curve, p, k, comps):
    """Out-of-the-money prices at k after the jumps, for the background curve with parameters p."""
    return convolve_otm(lambda kk: curve.total_variance(kk, p), k, comps)


def event_vols(curve, p, k, T, comps):
    """Implied vols of expiry T after the jumps: background curve convolved, then inverted."""
    o = convolve_otm(lambda kk: curve.total_variance(kk, p), k, comps)
    return np.sqrt(implied_w_otm(k, np.maximum(o, 1e-300)) / T)
