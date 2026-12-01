"""The complete surface from the fitted expiries, free of static arbitrage at every (k, T).

At an expiry T_i the smile is the fitted curve. Elsewhere the surface is built from call prices
(normalized c = C / (D F) at log-moneyness k = ln(K/F)), so that no-arbitrage carries over exactly:

  T_i < T < T_{i+1}   c(k, T) = (1 - a) c_i(k) + a c_{i+1}(k),   a = (T - T_i) / (T_{i+1} - T_i).
                      A convex combination of convex call curves with the right limits is a call curve
                      (butterfly-free), and c_i <= c_{i+1} at every k (the fit's calendar constraint) makes
                      c increase with T.
  T < T_1             the first smile kept in normalized strike: w(k, T) = sigma0^2 T f_1(k / (sigma0 sqrt T)).
                      Butterfly-free (Durrleman's g in f only improves as sigma0^2 T falls); calendar-free where
                      f - z f' / 2 >= 0, which is checked; where it fails, prices mix with intrinsic value instead
                      (c = a c_1 + (1 - a) intrinsic, a = T / T_1).
  T > T_n             the last expiry's terminal distribution times an independent lognormal martingale
                      increment with variance v = r (T - T_n), r the last forward ATF variance rate:
                      c(k, T) = E[ e^(Y - v/2) c_n(k - Y + v/2) ],  Y ~ N(0, v)  (Gauss-Hermite).
                      A martingale extension, so free of arbitrage by construction.

Error bars come from the Laplace posterior of the joint fit (H^-1 in free coordinates), propagated to vols.
"""
import numpy as np

from .black import call, implied_w
from .slicefit import from_free

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(48)
_GH_W = _GH_W / _GH_W.sum()


class Surface:
    def __init__(self, jp, x, cov=None, info=None):
        self.jp, self.x = jp, np.asarray(x, float)
        self.T = jp.T.copy(); self.nT = len(self.T)
        self.curves = [s.curve for s in jp.sl]
        self.p = jp.params(self.x)
        self.cov = cov                    # posterior covariance in free coordinates (or None)
        self.info = info or [{} for _ in range(self.nT)]
        th = np.array([c.total_variance(np.array([0.0]), p)[0] for c, p in zip(self.curves, self.p)])
        self.theta = th
        self.rate_after = max((th[-1] - th[-2]) / (self.T[-1] - self.T[-2]), 0.25 * th[-1] / self.T[-1]) \
            if self.nT > 1 else th[-1] / self.T[-1]
        self.short_ok = self._short_ok()

    # ---------------------------------------------------------------- at the expiries
    def w_slice(self, i, k, p=None):
        return self.curves[i].total_variance(np.asarray(k, float), self.p[i] if p is None else p)

    def iv_slice(self, i, k, p=None):
        return np.sqrt(np.maximum(self.w_slice(i, k, p), 0) / self.T[i])

    def c_slice(self, i, k, p=None):
        k = np.asarray(k, float)
        return call(k, self.w_slice(i, k, p))

    def _short_ok(self, zmax=60.0):
        c, p = self.curves[0], self.p[0]
        z = np.linspace(-zmax, zmax, 4001)
        f0, f1, _ = c.f(z, p)
        return bool(np.all(f0 - z * f1 / 2 >= -1e-12))

    # ---------------------------------------------------------------- anywhere
    def calls(self, k, T, ps=None):
        k = np.asarray(k, float); ps = self.p if ps is None else ps
        Ti = self.T
        if T <= 0:
            return np.maximum(1 - np.exp(k), 0.0)
        j = np.searchsorted(Ti, T)
        if j < self.nT and np.isclose(T, Ti[j], rtol=0, atol=1e-12):
            return self.c_slice(j, k, ps[j])
        if j == 0:
            if self.short_ok:
                c0, p0 = self.curves[0], ps[0]
                s0 = p0[0]; z = k / (s0 * np.sqrt(T))
                return call(k, s0 ** 2 * T * c0.f(z, p0)[0])
            a = T / Ti[0]
            return a * self.c_slice(0, k, ps[0]) + (1 - a) * np.maximum(1 - np.exp(k), 0.0)
        if j == self.nT:
            v = self.rate_after * (T - Ti[-1])
            Y = np.sqrt(v) * _GH_X
            kk = k[:, None] - Y[None, :] + v / 2
            cn = self.c_slice(self.nT - 1, kk.ravel(), ps[-1]).reshape(kk.shape)
            return (cn * np.exp(Y - v / 2)[None, :]) @ _GH_W
        a = (T - Ti[j - 1]) / (Ti[j] - Ti[j - 1])
        return (1 - a) * self.c_slice(j - 1, k, ps[j - 1]) + a * self.c_slice(j, k, ps[j])

    def w(self, k, T):
        k = np.asarray(k, float)
        j = np.searchsorted(self.T, T)
        if j < self.nT and np.isclose(T, self.T[j], rtol=0, atol=1e-12):
            return self.w_slice(j, k)
        if j == 0 and self.short_ok and T > 0:
            p0 = self.p[0]; z = k / (p0[0] * np.sqrt(T))
            return p0[0] ** 2 * T * self.curves[0].f(z, p0)[0]
        return implied_w(k, self.calls(k, T), hi=50.0)

    def iv(self, k, T):
        return np.sqrt(self.w(k, T) / T)

    # ---------------------------------------------------------------- error bars
    def iv_error(self, i, k):
        """Posterior standard deviation of the implied vol of expiry i at log-moneyness k (Laplace)."""
        if self.cov is None:
            raise ValueError("no posterior covariance: build the Surface with cov")
        jp = self.jp; sl = slice(jp.off[i], jp.off[i + 1]); xi = self.x[sl]
        fam = jp.sl[i].family; v0 = self.iv_slice(i, k)
        G = np.empty((len(np.atleast_1d(k)), len(xi)))
        for j in range(len(xi)):
            h = 1e-6 * max(1.0, abs(xi[j])); e = np.zeros(len(xi)); e[j] = h
            G[:, j] = (self.iv_slice(i, k, from_free(fam, xi + e)) - v0) / h
        C = self.cov[sl, sl]
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", G, C, G), 0.0))

    # ---------------------------------------------------------------- checks
    def check(self, n_k=801, x_range=(-12.0, 6.0), n_between=4):
        """Static-arbitrage checks of the delivered prices on a strike grid and between expiries:
        butterfly in K (C(K-) - 2 C(K) + C(K+), relative to the ATM call) and calendar (c(T') - c(T) >= 0)."""
        sd = np.sqrt(self.theta[-1])
        k = np.linspace(x_range[0] * sd, x_range[1] * sd, n_k); K = np.exp(k)
        times = [self.T[0] * f for f in (0.25, 0.5, 0.75)]
        for i in range(self.nT):
            times.append(self.T[i])
            if i < self.nT - 1:
                times += list(self.T[i] + (self.T[i + 1] - self.T[i]) * np.arange(1, n_between + 1) / (n_between + 1))
        times += [self.T[-1] * f for f in (1.25, 1.5, 2.0)]
        bf, cal, prev, where = np.inf, np.inf, None, {}
        for T in times:
            c = self.calls(k, T); atm = float(self.calls(np.array([0.0]), T)[0])
            slope = np.diff(c) / np.diff(K)
            b = np.diff(slope) * np.diff(K)[:-1] / atm
            if b.min() < bf:
                bf = float(b.min()); where["butterfly"] = dict(T=float(T), k=float(k[1 + np.argmin(b)]))
            if prev is not None and (c - prev).min() < cal:
                cal = float((c - prev).min()); where["calendar"] = dict(T=float(T), k=float(k[np.argmin(c - prev)]))
            prev = c
        return dict(min_butterfly=bf, min_calendar=cal, short_end="z-scaled" if self.short_ok else "price-mixed",
                    worst_at=where)
