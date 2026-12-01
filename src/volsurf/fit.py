"""The joint fit: every expiry at once, with a term-structure prior and hard no-arbitrage constraints.

Unknowns: each expiry's curve parameters in its family (free coordinates xi_i, see slicefit.to_free).

    -ln p = sum_i [ -ln L_i  +  slice prior_i ]                               (slicefit.SlicePosterior)
            + sum_i sum_g  ln(1 + (d_ig / lam_g)^2) + ln(pi lam_g)              term structure (Cauchy)

with d_ig = (y_g(T_{i+1}) - y_g(T_i)) / sqrt(ln T_{i+1} - ln T_i): a heavy-tailed random walk in ln T for
    y = (ln sigma0, s2, ln c2, ln C+, ln C-, gamma_1..11)
where gamma are the bump coefficients written in the finest level (C16), so expiries of different families are
compared on the same functions. A heavy tail lets a real term-structure break (an event) through and smooths
everything else; lam = lam_scale * LAM_BASE, with lam_scale chosen by evidence.

Hard constraints (sequential QPs, sqp.py):
    every slice: butterfly g >= 0, f > 0, Lee, a valid backbone        (arbitrage.slice_constraints)
    every neighbouring pair: w_{i+1}(k) >= w_i(k) on a k grid covering both slices' check grids, and wing
    slopes sigma0 sqrt(T) C+- non-decreasing (the asymptotic form of the same condition).
The Hessian is block-tridiagonal (each prior term couples two neighbours), the constraint Jacobian sparse.
"""
import numpy as np
import scipy.sparse as sp

from .curves import SliceCurve, N_BUMP_FREE
from .slicefit import SlicePosterior, to_free, from_free, fit_ladder
from . import sqp

N_Y = 5 + N_BUMP_FREE["C16"]
LAM_BASE = np.r_[0.15, 0.5, 0.5, 0.5, 0.5, np.full(N_BUMP_FREE["C16"], 0.1)]
CAL_REL = 1e-5      # calendar margin: w_{i+1} >= (1 + CAL_REL) w_i on the grid keeps w_{i+1} >= w_i between points


def _embedding(grid, family):
    """Linear map from a family's bump coefficients to C16 coefficients (exact: the spaces are nested)."""
    if N_BUMP_FREE[family] == 0:
        return np.zeros((N_BUMP_FREE["C16"], 0))
    zz = np.linspace(grid.z_lo, grid.z_hi, 800)
    B16 = grid.basis("C16", zz)[0]; BF = grid.basis(family, zz)[0]
    return np.linalg.lstsq(B16, BF, rcond=None)[0]


class JointPosterior:
    def __init__(self, quotes, families, taus, grid, lam_scale=1.0, blur=0.25, pull=2.5, cal_points=1):
        self.grid = grid
        self.sl = [SlicePosterior(q, f, t or 0.1, grid, blur, pull) for q, f, t in zip(quotes, families, taus)]
        self.nT = len(self.sl)
        self.T = np.array([q["T"] for q in quotes])
        self.sizes = [s.curve.n for s in self.sl]
        self.off = np.r_[0, np.cumsum(self.sizes)]
        self.E = [_embedding(grid, f) for f in families]
        self.lam = lam_scale * LAM_BASE
        self.lam_scale = lam_scale
        self.dt = np.diff(np.log(self.T))
        self.cal_k = []                                  # k grid of each neighbouring pair (set by set_cal_grid)
        self.cal_points = cal_points

    # ---------------------------------------------------------------- pieces
    def split(self, x):
        return [x[self.off[i]:self.off[i + 1]] for i in range(self.nT)]

    def params(self, x):
        return [from_free(s.family, xi) for s, xi in zip(self.sl, self.split(x))]

    def y(self, i, p):
        s = self.sl[i]
        sig0, s2, c2, Cp, Cm, g = s.curve.split(p)
        return np.r_[np.log(sig0), s2, np.log(c2), np.log(Cp), np.log(Cm), self.E[i] @ g]

    def set_cal_grid(self, x):
        """Calendar check strikes for each pair: both slices' check grids (every cal_points-th point) in k."""
        ps = self.params(x); self.cal_k = []
        for i in range(self.nT - 1):
            ks = []
            for j in (i, i + 1):
                zc = self.sl[j].zc[::self.cal_points]
                ks.append(zc * ps[j][0] * np.sqrt(self.T[j]))
            self.cal_k.append(np.unique(np.r_[ks[0], ks[1], 0.0]))

    def _wings(self, i, p):
        return np.array(self.sl[i].curve.wings(p))

    def calendar(self, ps):
        out = []
        for i in range(self.nT - 1):
            k = self.cal_k[i]
            w0 = self.sl[i].curve.total_variance(k, ps[i]); w1 = self.sl[i + 1].curve.total_variance(k, ps[i + 1])
            out.append(w1 - (1 + CAL_REL) * w0)
            out.append(self._wings(i + 1, ps[i + 1]) - self._wings(i, ps[i]))
        return np.concatenate(out) if out else np.zeros(0)

    def ts_prior(self, ys):
        """Cauchy random-walk prior: value, and per pair the d vector (for derivatives)."""
        v = 0.0; ds = []
        for i in range(self.nT - 1):
            d = (ys[i + 1] - ys[i]) / np.sqrt(self.dt[i])
            ds.append(d)
            v += np.sum(np.log1p((d / self.lam) ** 2) + np.log(np.pi * self.lam) + 0.5 * np.log(self.dt[i]))
        return v, ds

    # ---------------------------------------------------------------- objective
    def value(self, x):
        ps = self.params(x)
        f = 0.0; cs = []
        for s, p in zip(self.sl, ps):
            f += float(s.lik.terms(s.vols(p))[0].sum() + s.prior(p)[0])
            cs.append(s.constraints(p))
        f += self.ts_prior([self.y(i, p) for i, p in enumerate(ps)])[0]
        cs.append(self.calendar(ps))
        return f, np.concatenate(cs)

    def linearize(self, x, need=True, exact_hessian_ts=False):
        if not need:
            f, c = self.value(x)
            return dict(f=f, c=c)
        n = len(x); xs = self.split(x); ps = self.params(x)
        f = 0.0; g = np.zeros(n); H = np.zeros((n, n))
        c_rows, A_blocks = [], []                        # slice constraints (block diagonal)
        Y, DY = [], []                                   # term-structure vectors and their xi-derivatives
        W, DW, WG, DWG = [], [], [], []                  # calendar pieces: w on the pair grids, wings
        for i, (s, xi) in enumerate(zip(self.sl, xs)):
            p, v0, c0, J, P, A = s._derivs(xi)
            lv, l1, l2 = s.lik.terms(v0)
            pv, pg, pH = s.prior(p)
            sl = slice(self.off[i], self.off[i + 1])
            f += float(lv.sum() + pv)
            g[sl] += J.T @ l1 + P.T @ pg
            H[sl, sl] += J.T @ (l2[:, None] * J) + P.T @ pH @ P
            c_rows.append(c0); A_blocks.append(A)
            y0 = self.y(i, p); dy = np.empty((N_Y, len(xi)))
            # w at the grids this slice takes part in, and the wings
            ks = ([self.cal_k[i - 1]] if i > 0 else []) + ([self.cal_k[i]] if i < self.nT - 1 else [])
            w0 = [s.curve.total_variance(k, p) for k in ks]; wg0 = self._wings(i, p)
            dw = [np.empty((len(k), len(xi))) for k in ks]; dwg = np.empty((2, len(xi)))
            for j in range(len(xi)):
                h = 1e-7 * max(1.0, abs(xi[j])); e = np.zeros(len(xi)); e[j] = h
                pj = from_free(s.family, xi + e)
                dy[:, j] = (self.y(i, pj) - y0) / h
                for m, k in enumerate(ks):
                    dw[m][:, j] = (s.curve.total_variance(k, pj) - w0[m]) / h
                dwg[:, j] = (self._wings(i, pj) - wg0) / h
            Y.append(y0); DY.append(dy); W.append((w0, dw)); WG.append(wg0); DWG.append(dwg)
        # term structure: value, gradient, Gauss-Newton (majorizing) Hessian of the Cauchy terms
        tv, ds = self.ts_prior(Y)
        f += tv
        for i, d in enumerate(ds):
            sa, sb = slice(self.off[i], self.off[i + 1]), slice(self.off[i + 1], self.off[i + 2])
            Dd_a, Dd_b = -DY[i] / np.sqrt(self.dt[i]), DY[i + 1] / np.sqrt(self.dt[i])
            r = 2 * d / (self.lam ** 2 + d ** 2)                    # d/dd of ln(1 + (d/lam)^2)
            wgt = 2 / (self.lam ** 2 + d ** 2)                      # majorizer curvature
            g[sa] += Dd_a.T @ r; g[sb] += Dd_b.T @ r
            H[sa, sa] += Dd_a.T @ (wgt[:, None] * Dd_a); H[sb, sb] += Dd_b.T @ (wgt[:, None] * Dd_b)
            H[sa, sb] += Dd_a.T @ (wgt[:, None] * Dd_b); H[sb, sa] += Dd_b.T @ (wgt[:, None] * Dd_a)
        # constraints: slices, then per pair (calendar grid, wings)
        rows = [sp.block_diag([sp.csr_matrix(b) for b in A_blocks], format="csr")] if A_blocks else []
        cs = [np.concatenate(c_rows)]
        for i in range(self.nT - 1):
            (w0a, dwa), (w0b, dwb) = W[i], W[i + 1]
            ia = 1 if i > 0 else 0                                   # index of the pair grid inside slice i's list
            wa, Da = w0a[ia], dwa[ia]; wb, Db = w0b[0], dwb[0]
            m = len(wa)
            blk = sp.lil_matrix((m + 2, n))
            blk[:m, self.off[i]:self.off[i + 1]] = -(1 + CAL_REL) * Da; blk[:m, self.off[i + 1]:self.off[i + 2]] = Db
            blk[m:, self.off[i]:self.off[i + 1]] = -DWG[i]; blk[m:, self.off[i + 1]:self.off[i + 2]] = DWG[i + 1]
            rows.append(blk.tocsr())
            cs.append(np.r_[wb - (1 + CAL_REL) * wa, WG[i + 1] - WG[i]])
        return dict(f=float(f), g=g, H=sp.csc_matrix(H), c=np.concatenate(cs), A=sp.vstack(rows, format="csc"))

    # ---------------------------------------------------------------- fit, evidence, error bars
    def fit(self, x0, max_iter=100, verbose=False):
        if not self.cal_k:
            self.set_cal_grid(x0)
        x, info = sqp.minimize(self.linearize, x0, max_iter=max_iter, verbose=verbose)
        return x, info

    def laplace(self, x):
        L = self.linearize(x)
        H = L["H"].toarray()
        sign, logdet = np.linalg.slogdet(H)
        F = L["f"] - 0.5 * len(x) * np.log(2 * np.pi) + 0.5 * logdet if sign > 0 else np.inf
        return dict(free_energy=float(F), f=L["f"], H=H, min_c=float(L["c"].min()))


def initial_from_slices(quotes, grid, families=None, verbose=False):
    """Independent fits per expiry: the start of the joint fit and the per-expiry family choice."""
    fams, taus, x, ladders = [], [], [], []
    for q in quotes:
        lad = fit_ladder(q, families=families or ("S3", "C5", "C8", "C12", "C16"), grid=grid)
        best = min(lad, key=lambda f: lad[f]["free_energy"])
        fams.append(best); taus.append(lad[best]["tau"]); x.append(to_free(best, lad[best]["p"]))
        ladders.append(lad)
        if verbose:
            print(f"  {q['label']}: {best} tau={lad[best]['tau']}")
    return fams, taus, np.concatenate(x), ladders


def repair_calendar(jp, x):
    """Make the start calendar-feasible where it is not: raise the later slice's sigma0 just enough.
    (The SQP handles mild infeasibility, but a feasible start is cheaper.)"""
    ps = jp.params(x)
    for i in range(jp.nT - 1):
        for _ in range(60):
            k = jp.cal_k[i]
            gap = jp.sl[i + 1].curve.total_variance(k, ps[i + 1]) - jp.sl[i].curve.total_variance(k, ps[i])
            if gap.min() >= 0:
                break
            ps[i + 1] = ps[i + 1].copy(); ps[i + 1][0] *= 1.005
    return np.concatenate([to_free(s.family, p) for s, p in zip(jp.sl, ps)])


# ---------------------------------------------------------------- the whole procedure
def fit_surface(mk, cfg, log=print):
    """Market dict -> fitted Surface plus a record of every choice made by evidence.

    1. quotes as vol intervals; the bump range from all quotes of the day (or cfg.z_range);
    2. each expiry alone: every family of the ladder, family and bump scale by evidence (the start);
    3. the joint fit for each term-structure scale in cfg.lam_grid, the scale by evidence;
    4. optionally, each expiry one family up / down (when that family's own-expiry free energy is within
       cfg.refine_window of the chosen one), kept when the joint evidence improves;
    5. Laplace covariance and the complete surface."""
    import time
    from .quotes import all_quotes
    from .curves import BumpGrid
    from .surface import Surface
    t0 = time.time()
    qs = all_quotes(mk, min_half_width=cfg.min_half_width)
    if cfg.z_range is None:
        zs = np.concatenate([q["k"] / (q["sigma0"] * np.sqrt(q["T"])) for q in qs])
        z_range = (1.02 * min(zs.min(), -3.0), 1.02 * max(zs.max(), 2.0))
    else:
        z_range = tuple(cfg.z_range)
    grid = BumpGrid(z_range[0], z_range[1], cfg.warp)
    kw = dict(blur=cfg.blur, pull=cfg.mid_pull)

    ladders = [fit_ladder(q, families=cfg.families, grid=grid, **kw) for q in qs]
    fams = [min(l, key=lambda f: l[f]["free_energy"]) for l in ladders]
    taus = [l[f]["tau"] for l, f in zip(ladders, fams)]
    x_start = np.concatenate([to_free(f, l[f]["p"]) for l, f in zip(ladders, fams)])
    log(f"  slices: {' '.join(fams)}  ({time.time() - t0:.0f}s)")

    def joint(fams_, taus_, lam, x0):
        jp = JointPosterior(qs, fams_, taus_, grid, lam_scale=lam, **kw)
        jp.set_cal_grid(x0)
        x, info = jp.fit(x0, max_iter=cfg.max_iter)
        lap = jp.laplace(x)
        return dict(jp=jp, x=x, info=info, F=lap["free_energy"], H=lap["H"], lam=lam, fams=list(fams_),
                    taus=list(taus_))

    runs = []
    for lam in cfg.lam_grid:
        r = joint(fams, taus, lam, x_start if not runs else runs[-1]["x"])
        runs.append(r)
        log(f"  lam {lam:g}: F = {r['F']:.1f}  ({r['info']['status']}, {r['info']['iterations']} it)")
    best = min(runs, key=lambda r: r["F"])
    lam_record = [dict(lam=r["lam"], free_energy=r["F"]) for r in runs]

    order = list(cfg.families)
    if cfg.refine_families:
        for i in range(len(qs)):
            for step in (+1, -1):
                j = order.index(best["fams"][i]) + step
                if not 0 <= j < len(order):
                    continue
                new = order[j]
                if ladders[i][new]["free_energy"] > ladders[i][best["fams"][i]]["free_energy"] + cfg.refine_window:
                    continue                                     # hopeless on its own expiry: not worth a joint fit
                fams2 = list(best["fams"]); fams2[i] = new
                taus2 = list(best["taus"]); taus2[i] = ladders[i][new]["tau"]
                xs = best["jp"].split(best["x"])
                p_cur = from_free(best["fams"][i], xs[i])
                if step > 0:
                    p_new = SliceCurve(best["fams"][i], qs[i]["T"], grid).embed(p_cur, new)
                else:
                    p_new = ladders[i][new]["p"]
                xs = list(xs); xs[i] = to_free(new, p_new)
                r = joint(fams2, taus2, best["lam"], np.concatenate(xs))
                if r["F"] < best["F"] - 1e-6:
                    log(f"  {qs[i]['label']}: {best['fams'][i]} -> {new}, F {best['F']:.1f} -> {r['F']:.1f}")
                    best = r
                    break
    jp, x = best["jp"], best["x"]
    try:
        cov = np.linalg.inv(best["H"])
    except np.linalg.LinAlgError:
        cov = None
    surf = Surface(jp, x, cov=cov, info=mk.get("info"))
    rec = dict(families=best["fams"], taus=best["taus"], lam=best["lam"], free_energy=best["F"],
               lam_scan=lam_record, z_range=list(z_range), warp=cfg.warp, seconds=time.time() - t0,
               status=best["info"]["status"], iterations=best["info"]["iterations"],
               slice_free_energy=[{f: l[f]["free_energy"] for f in l} for l in ladders])
    log(f"  final: {' '.join(best['fams'])}  lam {best['lam']:g}  F = {best['F']:.1f}  ({rec['seconds']:.0f}s)")
    return dict(surface=surf, quotes=qs, record=rec, grid=grid)
