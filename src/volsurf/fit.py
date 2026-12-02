"""The joint fit: every expiry at once, with a term-structure prior and hard no-arbitrage constraints.

Unknowns: each expiry's curve parameters in its family (free coordinates xi_i, see slicefit.to_free).

    -ln p = sum_i [ -ln L_i  +  slice prior_i ]                               (slicefit.SlicePosterior)
            + sum_i sum_g  ln(1 + (d_ig / lam_g)^2) + ln(pi lam_g)              term structure (Cauchy)

with d_ig = (y_g(T_{i+1}) - y_g(T_i)) / sqrt(ln T_{i+1} - ln T_i): a heavy-tailed random walk in ln T for
    y = (ln sigma0, s2, ln c2, ln C+, ln C-, bumps)
over the quantities both neighbours have as free parameters (pair_maps): the wings only between non-S3 slices,
the bumps in the coarser family's space. A heavy tail lets a real term-structure break (an event) through and smooths
everything else; lam = lam_scale * (LAM_ATF, LAM_WING, LAM_BUMP), with lam_scale chosen by evidence.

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
from .events import Event, mixture

LAM_ATF, LAM_WING, LAM_BUMP = np.r_[0.15, 0.5, 0.5], np.r_[0.5, 0.5], 0.1
CAL_REL = 1e-5      # calendar margin: w_{i+1} >= (1 + CAL_REL) w_i on the grid keeps w_{i+1} >= w_i between points


def _projection(grid, fine, coarse):
    """Least-squares map from the bump coefficients of `fine` to those of `coarse` (in function space; the
    identity when the families are equal; exact on the coarse subspace since the levels are nested)."""
    if fine == coarse:
        return np.eye(N_BUMP_FREE[fine])
    zz = np.linspace(grid.z_lo, grid.z_hi, 800)
    return np.linalg.lstsq(grid.basis(coarse, zz)[0], grid.basis(fine, zz)[0], rcond=None)[0]


def pair_maps(grid, fa, fb):
    """Which quantities two neighbouring expiries share, as selection / projection matrices Sa, Sb acting on each
    slice's vector y = (ln sigma0, s2, ln c2, ln C+, ln C-, bumps), and the prior scale of each shared quantity.
    Only free parameters of both slices are compared: the wings only if neither is S3 (whose wings follow from
    s2, c2), the bumps only in the coarser family's space. Comparing a quantity that one side does not have would
    put a density on an identity (a difference that is zero by construction) and reward lam -> 0 without end."""
    na, nb = 5 + N_BUMP_FREE[fa], 5 + N_BUMP_FREE[fb]
    rows_a, rows_b, lam = [], [], [LAM_ATF]
    Ia, Ib = np.eye(na), np.eye(nb)
    rows_a.append(Ia[:3]); rows_b.append(Ib[:3])
    if fa != "S3" and fb != "S3":
        rows_a.append(Ia[3:5]); rows_b.append(Ib[3:5]); lam.append(LAM_WING)
    ma, mb = N_BUMP_FREE[fa], N_BUMP_FREE[fb]
    if min(ma, mb) > 0:
        if ma <= mb:
            ra = Ia[5:]; rb = np.c_[np.zeros((ma, 5)), _projection(grid, fb, fa)]
        else:
            ra = np.c_[np.zeros((mb, 5)), _projection(grid, fa, fb)]; rb = Ib[5:]
        rows_a.append(ra); rows_b.append(rb); lam.append(np.full(min(ma, mb), LAM_BUMP))
    return np.vstack(rows_a), np.vstack(rows_b), np.concatenate(lam)


class JointPosterior:
    def __init__(self, quotes, families, taus, grid, lam_scale=1.0, blur=0.25, pull=2.5, cal_points=1,
                 events=()):
        self.grid = grid
        self.events = list(events)
        self.sl = [SlicePosterior(q, f, t or 0.1, grid, blur, pull) for q, f, t in zip(quotes, families, taus)]
        self.nT = len(self.sl)
        self.T = np.array([q["T"] for q in quotes])
        self.sizes = [s.curve.n for s in self.sl]
        self.off = np.r_[0, np.cumsum(self.sizes)]
        self.eoff = self.off[-1] + np.r_[0, np.cumsum([e.n for e in self.events])].astype(int)
        self.maps = [pair_maps(grid, families[i], families[i + 1]) for i in range(self.nT - 1)]
        self.lam = [lam_scale * m[2] for m in self.maps]
        self.spec = [self._prior_spec(grid, families, i) for i in range(self.nT)]
        self.lam_scale = lam_scale
        self.dt = np.diff(np.log(self.T))
        self.cal_k = []                                  # k grid of each neighbouring pair (set by set_cal_grid)
        self.cal_points = cal_points

    # ---------------------------------------------------------------- the prior, one factor per parameter
    @staticmethod
    def _prior_spec(grid, fams, i):
        """Which own-expiry prior pieces expiry i keeps. The first expiry has its full slice prior; a later one
        has a random-walk step from its predecessor for every quantity the two share (pair_maps) and its slice
        prior only for the rest, so each parameter has exactly one prior factor and the joint prior is a proper,
        normalized density for every assignment of families (the evidence can compare them)."""
        cur = fams[i]
        if i == 0:
            return dict(atf=True, wings=True, bumps=True, jac=(), const=0.0)
        prev = fams[i - 1]
        jac = ["sigma0", "c2"]                                   # the walk is in ln sigma0, ln c2 (, ln C+-)
        wings = cur != "S3" and prev == "S3"
        if cur != "S3" and prev != "S3":
            jac += ["Cp", "Cm"]
        mc, mp = N_BUMP_FREE[cur], N_BUMP_FREE[prev]
        const = 0.0
        if mc == 0 or mp == 0:
            bumps = True
        elif mp >= mc:
            bumps = False
        else:                                                    # the walk covers P gamma; the slice prior the rest
            P = _projection(grid, cur, prev)
            u, sv, vt = np.linalg.svd(P)
            N = vt[mp:].T
            bumps = N
            const = -np.log(abs(np.linalg.det(np.vstack([P, N.T]))))
        return dict(atf=False, wings=wings, bumps=bumps, jac=tuple(jac), const=const)

    def slice_prior(self, i, p):
        sp_ = self.spec[i]; s = self.sl[i]
        v, g, H = s.prior(p, atf=sp_["atf"], wings=sp_["wings"], bumps=sp_["bumps"])
        v += sp_["const"]
        idx = dict(sigma0=0, c2=2, Cp=3, Cm=4)
        for name in sp_["jac"]:                                  # density in p of a walk in the log
            j = idx[name]; v += np.log(p[j]); g[j] += 1 / p[j]
        return v, g, H

    # ---------------------------------------------------------------- pieces
    def split(self, x):
        return [x[self.off[i]:self.off[i + 1]] for i in range(self.nT)]

    def params(self, x):
        return [from_free(s.family, xi) for s, xi in zip(self.sl, self.split(x))]

    def event_x(self, x):
        return [x[self.eoff[e]:self.eoff[e + 1]] for e in range(len(self.events))]

    def set_comps(self, x):
        exs = self.event_x(x)
        for i, s in enumerate(self.sl):
            s.comps = mixture(self.events, exs, i)
        return exs

    def event_prior(self, x):
        v = 0.0; g = np.zeros(len(x)); H = np.zeros((len(x), len(x)))
        for e, (ev, xe) in enumerate(zip(self.events, self.event_x(x))):
            pv, pg, pH = ev.prior(xe)
            sl = slice(self.eoff[e], self.eoff[e + 1])
            v += pv; g[sl] += pg; H[sl, sl] += pH
        return v, g, H

    def y(self, i, p):
        s = self.sl[i]
        sig0, s2, c2, Cp, Cm, g = s.curve.split(p)
        return np.r_[np.log(sig0), s2, np.log(c2), np.log(Cp), np.log(Cm), g]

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
            Sa, Sb, _ = self.maps[i]; lam = self.lam[i]
            d = (Sb @ ys[i + 1] - Sa @ ys[i]) / np.sqrt(self.dt[i])
            ds.append(d)
            v += np.sum(np.log1p((d / lam) ** 2) + np.log(np.pi * lam) + 0.5 * np.log(self.dt[i]))
        return v, ds

    # ---------------------------------------------------------------- objective
    def value(self, x):
        ps = self.params(x); self.set_comps(x)
        f = self.event_prior(x)[0] if self.events else 0.0; cs = []
        for i, (s, p) in enumerate(zip(self.sl, ps)):
            f += float(s.lik.terms(s.vols(p))[0].sum() + self.slice_prior(i, p)[0])
            cs.append(s.constraints(p))
        f += self.ts_prior([self.y(i, p) for i, p in enumerate(ps)])[0]
        cs.append(self.calendar(ps))
        return f, np.concatenate(cs)

    def linearize(self, x, need=True, exact_hessian_ts=False):
        if not need:
            f, c = self.value(x)
            return dict(f=f, c=c)
        n = len(x); xs = self.split(x); ps = self.params(x); exs = self.set_comps(x)
        f = 0.0; g = np.zeros(n); H = np.zeros((n, n))
        if self.events:
            f, g, H = self.event_prior(x)
        c_rows, A_blocks = [], []                        # slice constraints (block diagonal)
        Y, DY = [], []                                   # term-structure vectors and their xi-derivatives
        W, DW, WG, DWG = [], [], [], []                  # calendar pieces: w on the pair grids, wings
        JE = {}                                          # vol derivatives in the event parameters
        for i, (s, xi) in enumerate(zip(self.sl, xs)):
            p, v0, c0, J, P, A = s._derivs(xi)
            lv, l1, l2 = s.lik.terms(v0)
            pv, pg, pH = self.slice_prior(i, p)
            sl = slice(self.off[i], self.off[i + 1])
            f += float(lv.sum() + pv)
            g[sl] += J.T @ l1 + P.T @ pg
            H[sl, sl] += J.T @ (l2[:, None] * J) + P.T @ pH @ P
            c_rows.append(c0); A_blocks.append(A)
            # event parameters move this expiry's vols through its jump mixture
            for e, ev in enumerate(self.events):
                if i < ev.j:
                    continue
                se = slice(self.eoff[e], self.eoff[e + 1]); Je = np.empty((len(v0), ev.n))
                for m in range(ev.n):
                    h = 1e-6; xe = [z.copy() for z in exs]; xe[e][m] += h
                    Je[:, m] = (s.vols(p, mixture(self.events, xe, i)) - v0) / h
                g[se] += Je.T @ l1
                H[se, se] += Je.T @ (l2[:, None] * Je)
                cross = J.T @ (l2[:, None] * Je)
                H[sl, se] += cross; H[se, sl] += cross.T
                for e2, ev2 in enumerate(self.events[:e]):             # event-event coupling on shared expiries
                    if i >= ev2.j:
                        se2 = slice(self.eoff[e2], self.eoff[e2 + 1]); Je2 = JE[(i, e2)]
                        c2 = Je2.T @ (l2[:, None] * Je); H[se2, se] += c2; H[se, se2] += c2.T
                JE[(i, e)] = Je
            y0 = self.y(i, p); dy = np.empty((len(y0), len(xi)))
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
            Sa, Sb, _ = self.maps[i]; lam = self.lam[i]
            Dd_a, Dd_b = -Sa @ DY[i] / np.sqrt(self.dt[i]), Sb @ DY[i + 1] / np.sqrt(self.dt[i])
            r = 2 * d / (lam ** 2 + d ** 2)                         # d/dd of ln(1 + (d/lam)^2)
            wgt = 2 / (lam ** 2 + d ** 2)                           # majorizer curvature
            g[sa] += Dd_a.T @ r; g[sb] += Dd_b.T @ r
            H[sa, sa] += Dd_a.T @ (wgt[:, None] * Dd_a); H[sb, sb] += Dd_b.T @ (wgt[:, None] * Dd_b)
            H[sa, sb] += Dd_a.T @ (wgt[:, None] * Dd_b); H[sb, sa] += Dd_b.T @ (wgt[:, None] * Dd_a)
        # constraints: slices, then per pair (calendar grid, wings)
        rows = [sp.block_diag([sp.csr_matrix(b) for b in A_blocks], format="csr")] if A_blocks else []
        if n > self.off[-1]:                                         # no constraint involves an event parameter
            rows = [sp.hstack([rows[0], sp.csr_matrix((rows[0].shape[0], n - self.off[-1]))], format="csr")]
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
    def fit(self, x0, max_iter=100, verbose=False, tol_abs=1e-4):
        if not self.cal_k:
            self.set_cal_grid(x0)
        x, info = sqp.minimize(self.linearize, x0, max_iter=max_iter, verbose=verbose, tol_abs=tol_abs)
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
    4. events: intervals whose forward ATF variance stands out are tried as a jump on the background
       (events.py), gauss and bimodal, kept when the joint evidence improves (at most cfg.max_events);
    5. families by local search on the joint evidence (single expiries and same-family neighbouring pairs one
       level up / down) until no move improves; then the term-structure scale x2 and /2;
    6. the delivered surface: the evidence-weighted average of every fit within cfg.average_window nats of the
       best (prices averaged, so still arbitrage-free), with Laplace error bars plus the spread between fits."""
    import time
    from .quotes import all_quotes
    from .curves import BumpGrid
    from .surface import Surface, MixtureSurface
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

    pool = []                                     # every joint fit made: the models the final average runs over

    def joint(fams_, taus_, lam, x0, events=(), quick=False):
        """One joint fit. quick: a screening fit for the search (looser stop, fewer iterations); a screened
        model that wins is refitted in full before it becomes the best."""
        jp = JointPosterior(qs, fams_, taus_, grid, lam_scale=lam, events=events, **kw)
        jp.set_cal_grid(x0)
        x, info = jp.fit(x0, max_iter=30 if quick else cfg.max_iter, tol_abs=0.02 if quick else 1e-4)
        lap = jp.laplace(x)
        r = dict(jp=jp, x=x, info=info, F=lap["free_energy"], H=lap["H"], lam=lam, fams=list(fams_),
                 taus=list(taus_), events=list(events), min_c=lap["min_c"])
        if info["status"] == "converged" or lap["min_c"] >= -1e-9:
            pool.append(r)
        return r

    runs = []
    for lam in cfg.lam_grid:
        r = joint(fams, taus, lam, x_start if not runs else runs[-1]["x"])
        runs.append(r)
        log(f"  lam {lam:g}: F = {r['F']:.1f}  ({r['info']['status']}, {r['info']['iterations']} it)")
    best = min(runs, key=lambda r: r["F"])
    lam_record = [dict(lam=r["lam"], free_energy=r["F"]) for r in runs]

    event_record = []
    for _ in range(cfg.max_events):
        found = _event_search(best, qs, cfg, joint, log)
        event_record += found["tried"]
        if found["best"] is None:
            break
        best = found["best"]
        # the expiries after an event: re-choose their families as backgrounds (ladders with the jumps fixed)
        jp_ = best["jp"]; exs = jp_.event_x(best["x"])
        fams2, taus2, xs2 = list(best["fams"]), list(best["taus"]), list(jp_.split(best["x"]))
        for i in range(len(qs)):
            comps = mixture(best["events"], exs, i)
            if comps is None:
                continue
            ladders[i] = fit_ladder(qs[i], families=cfg.families, grid=grid, comps=comps, **kw)
            f_ = min(ladders[i], key=lambda f: ladders[i][f]["free_energy"])
            fams2[i], taus2[i], xs2[i] = f_, ladders[i][f_]["tau"], to_free(f_, ladders[i][f_]["p"])
        if fams2 != best["fams"]:
            r = joint(fams2, taus2, best["lam"], np.concatenate(xs2 + exs), best["events"])
            log(f"  backgrounds re-chosen: {' '.join(fams2)}  F {r['F']:.1f} vs {best['F']:.1f}")
            if r["F"] < best["F"]:
                best = r

    if cfg.refine_families:
        best = _local_search(best, pool, qs, grid, ladders, joint, cfg, log, kw)
    if cfg.average_window > 0:
        best = _scale_neighbours(best, pool, joint, log)
    log(f"  search done ({time.time() - t0:.0f}s)")
    jp, x = best["jp"], best["x"]

    def surface_of(r):
        try:
            cov = np.linalg.inv(r["H"])
        except np.linalg.LinAlgError:
            cov = None
        return Surface(r["jp"], r["x"], cov=cov, info=mk.get("info"))

    # Bayesian model average over every fit within cfg.average_window nats of the best (feasible ones only)
    uniq = {}
    for r in pool:                                  # one fit per model (the best-converged one)
        if _key(r) not in uniq or r["F"] < uniq[_key(r)]["F"]:
            uniq[_key(r)] = r
    members = [r for r in uniq.values() if r["F"] <= best["F"] + cfg.average_window and r["min_c"] >= -1e-9]
    members = [r for r in members if _key(r) != _key(best)]
    members = [best] + members
    if cfg.average_window > 0:
        have = {_key(r) for r in members}
        for dF, st2 in _neighbours(best, qs, grid, ladders, cfg, kw):
            k2 = (tuple(st2["fams"]), float(st2["lam"]), _key(best)[2])
            if k2 in have:
                continue
            jp2 = JointPosterior(qs, st2["fams"], st2["taus"], grid, lam_scale=st2["lam"], events=st2["events"], **kw)
            x2 = np.concatenate(st2["xs"] + [st2["x_ev"]]); jp2.set_cal_grid(x2)
            lap2 = jp2.laplace(x2)
            if lap2["min_c"] < -1e-9:
                continue
            members.append(dict(jp=jp2, x=x2, F=best["F"] + dF, H=lap2["H"], lam=st2["lam"], fams=st2["fams"],
                                taus=st2["taus"], events=st2["events"], min_c=lap2["min_c"], info=best["info"]))
            have.add(k2)
    if cfg.average_window > 0 and len(members) > 1:
        Fs = np.array([r["F"] for r in members]); wts = np.exp(-(Fs - Fs.min()))
        surf = MixtureSurface([surface_of(r) for r in members], wts)
        average = [dict(families=r["fams"], lam=r["lam"], events=len(r["events"]), free_energy=r["F"],
                        weight=float(w)) for r, w in zip(members, wts / wts.sum())]
        average.sort(key=lambda a: -a["weight"])
    else:
        surf = surface_of(best); average = []
    rec = dict(families=best["fams"], taus=best["taus"], lam=best["lam"], free_energy=best["F"],
               lam_scan=lam_record, z_range=list(z_range), warp=cfg.warp, seconds=time.time() - t0,
               status=best["info"]["status"], iterations=best["info"]["iterations"],
               slice_free_energy=[{f: l[f]["free_energy"] for f in l} for l in ladders],
               events=[dict(after_expiry=qs[ev.j]["label"], between=[qs[ev.j - 1]["label"] if ev.j else "now",
                                                                       qs[ev.j]["label"]],
                            kind=ev.kind, a=ev.natural(xe)[0], b=ev.natural(xe)[1],
                            move_sd=float(np.sqrt(ev.variance(xe))))
                       for ev, xe in zip(jp.events, jp.event_x(x))],
               event_search=event_record, average=average,
               free_energy_average=float(-np.log(np.sum(np.exp(-(np.array([a["free_energy"] for a in average])
                                                                   - best["F"])))) + best["F"]) if average else best["F"])
    ev_txt = "".join(f", event before {e['after_expiry']} ({e['kind']}, sd {100 * e['move_sd']:.1f}%)" for e in rec["events"])
    avg_txt = f"; average of {len(average)} fits (best weight {average[0]['weight']:.2f})" if average else ""
    log(f"  final: {' '.join(best['fams'])}  lam {best['lam']:g}{ev_txt}  F = {best['F']:.1f}{avg_txt}  ({rec['seconds']:.0f}s)")
    return dict(surface=surf, quotes=qs, record=rec, grid=grid)


def forward_variances(jp, x):
    """Forward ATF variance per interval (0, T_1), (T_1, T_2), ... of the delivered smiles."""
    from .surface import Surface
    surf = Surface(jp, x)
    th = np.r_[0.0, surf.theta]; T = np.r_[0.0, jp.T]
    return np.diff(th) / np.diff(T), np.diff(T)


def _event_search(best, qs, cfg, joint, log):
    """Try one more event where the forward ATF variance stands out; return the best improving fit."""
    jp, x = best["jp"], best["x"]
    fv, dT = forward_variances(jp, x)
    base = np.median(fv)
    taken = {ev.j for ev in best["events"]}
    cands = [j for j in np.argsort(-fv) if fv[j] > cfg.event_ratio * base and j not in taken][:cfg.event_candidates]
    tried, winner = [], None
    for j in cands:
        excess = (fv[j] - base) * dT[j]
        for kind in ("gauss", "bimodal"):
            ev = Event(j, kind)
            ps = jp.params(x)
            xs = []
            for i, (s, p) in enumerate(zip(jp.sl, ps)):
                p = p.copy()
                if i >= j:                               # the background carries less variance after the event
                    p[0] = np.sqrt(max(p[0] ** 2 - excess / jp.T[i], 0.25 * p[0] ** 2))
                xs.append(to_free(s.family, p))
            x0 = np.concatenate(xs + [x[jp.off[-1]:], ev.start(excess)])
            r = joint(best["fams"], best["taus"], best["lam"], x0, best["events"] + [ev])
            tried.append(dict(before=qs[j]["label"], kind=kind, free_energy=r["F"], reference=best["F"]))
            log(f"  event before {qs[j]['label']} ({kind}): F {r['F']:.1f} vs {best['F']:.1f}")
            if r["F"] < (winner or best)["F"] - 1e-6:
                winner = r
    return dict(best=winner, tried=tried)


def _convert(fams, taus, xs, i, new, qs, grid, ladders):
    """Families / scales / blocks with expiry i (or each expiry in a tuple i) moved to family `new` (up: exact
    embedding; down: least-squares projection of the bumps)."""
    xs = list(xs); fams2 = list(fams); taus2 = list(taus)
    order = ["S3", "C5", "C8", "C12", "C16"]
    for ii in (i if isinstance(i, tuple) else (i,)):
        cur = fams[ii]
        p_cur = from_free(cur, xs[ii])
        if order.index(new) > order.index(cur):
            p_new = SliceCurve(cur, qs[ii]["T"], grid).embed(p_cur, new)
        elif new == "S3":
            p_new = p_cur[:3]
        else:
            g = p_cur[5:]
            if len(g) and N_BUMP_FREE[new]:
                zz = np.linspace(grid.z_lo, grid.z_hi, 600)
                Bn = grid.basis(new, zz)[0]; Bc = grid.basis(cur, zz)[0]
                g_new = np.linalg.lstsq(Bn, Bc @ g, rcond=None)[0]
            else:
                g_new = np.zeros(N_BUMP_FREE[new])
            p_new = np.r_[p_cur[:5], g_new]
        xs[ii] = to_free(new, p_new)
        fams2[ii] = new; taus2[ii] = ladders[ii][new]["tau"]
    return fams2, taus2, xs


def _refit_family(best, i, new, qs, grid, ladders, joint, quick=False):
    """The joint fit with expiry i (or the expiries in tuple i) moved to family `new`."""
    jp = best["jp"]
    fams2, taus2, xs = _convert(best["fams"], best["taus"], jp.split(best["x"]), i, new, qs, grid, ladders)
    x_ev = best["x"][jp.off[-1]:]
    return joint(fams2, taus2, best["lam"], np.concatenate(list(xs) + [x_ev]), best["events"], quick=quick)


def _conditional(st, free, qs, grid, kw):
    """Conditional free energy of the expiries in `free` (a tuple of neighbours) with every other expiry and the
    events held at their values: a joint fit on the window of the free expiries and their two neighbours, in the
    free blocks only, and the Laplace evidence of those blocks. Differences of this quantity between family
    choices for `free` approximate differences of the full free energy (terms of the fixed blocks cancel).
    Returns (F, new free blocks)."""
    n = len(qs); lo = max(0, min(free) - 1); hi = min(n, max(free) + 2)
    evs, xev = [], []
    eo = 0
    for ev in st["events"]:
        xe = st["x_ev"][eo:eo + ev.n]; eo += ev.n
        if ev.j < hi:
            evs.append(Event(max(ev.j - lo, 0), ev.kind)); xev.append(xe)
    jp = JointPosterior(qs[lo:hi], st["fams"][lo:hi], st["taus"][lo:hi], grid, lam_scale=st["lam"], events=evs, **kw)
    x_w = np.concatenate(list(st["xs"][lo:hi]) + xev)
    jp.set_cal_grid(x_w)
    cols = np.concatenate([np.arange(jp.off[i - lo], jp.off[i - lo + 1]) for i in free])

    # constraint rows that move with the free blocks (fixed at the start; the others are constant)
    L0 = jp.linearize(x_w, True); A0 = sp.csr_matrix(L0["A"])[:, cols]; rows0 = np.unique(A0.nonzero()[0])

    def lin_fixed(z, need=True):
        x = x_w.copy(); x[cols] = z
        if not need:
            L = jp.linearize(x, False); return dict(f=L["f"], c=L["c"][rows0])
        L = jp.linearize(x, True)
        return dict(f=L["f"], g=L["g"][cols], H=L["H"].toarray()[np.ix_(cols, cols)], c=L["c"][rows0],
                    A=sp.csr_matrix(L["A"])[rows0][:, cols])

    z, info = sqp.minimize(lin_fixed, x_w[cols], max_iter=40, tol_abs=0.01)
    L = lin_fixed(z, True)
    sign, logdet = np.linalg.slogdet(L["H"])
    F = L["f"] - 0.5 * len(cols) * np.log(2 * np.pi) + 0.5 * logdet if sign > 0 else np.inf
    out, o = [], 0
    for i in free:
        m = jp.off[i - lo + 1] - jp.off[i - lo]; out.append(z[o:o + m]); o += m
    return F, out


def _state(r):
    jp = r["jp"]
    return dict(fams=list(r["fams"]), taus=list(r["taus"]), xs=[b.copy() for b in jp.split(r["x"])],
                x_ev=r["x"][jp.off[-1]:].copy(), events=list(r["events"]), lam=r["lam"])


def _try_move(st, idx, new, qs, grid, ladders, kw, base_cache):
    """Conditional free-energy change of moving the expiries idx to `new`, and the moved state."""
    if idx not in base_cache:
        base_cache[idx] = _conditional(st, idx, qs, grid, kw)[0]
    fams2, taus2, xs2 = _convert(st["fams"], st["taus"], st["xs"], idx, new, qs, grid, ladders)
    st2 = dict(st, fams=fams2, taus=taus2, xs=xs2)
    F2, blocks = _conditional(st2, idx, qs, grid, kw)
    xs3 = list(xs2)
    for ii, b in zip(idx, blocks):
        xs3[ii] = b
    return F2 - base_cache[idx], dict(st2, xs=xs3)


def _moves(fams, order):
    """Family moves one step from `fams`: each expiry up / down, and each neighbouring pair that shares a family
    up / down together (the term-structure prior couples neighbours, so single moves can be stuck)."""
    out = []
    for i in range(len(fams)):
        for step in (-1, +1):
            j = order.index(fams[i]) + step
            if 0 <= j < len(order):
                out.append(((i,), order[j]))
    for i in range(len(fams) - 1):
        if fams[i] == fams[i + 1]:
            for step in (-1, +1):
                j = order.index(fams[i]) + step
                if 0 <= j < len(order):
                    out.append(((i, i + 1), order[j]))
    return out


def _key(r):
    return tuple(r["fams"]), float(r["lam"]), tuple((ev.j, ev.kind) for ev in r["events"])


def _local_search(best, pool, qs, grid, ladders, joint, cfg, log, kw):
    """Families by sweeps of conditional moves: for each expiry in turn, every move of _moves that touches it
    (the expiry one family up / down; with its next neighbour, if they share a family, both together) is scored
    by its conditional free-energy change (_conditional, cheap: a window of 3-4 expiries), and the best move is
    taken if it gains more than cfg.search_min_gain. After at most cfg.search_sweeps sweeps one full joint fit
    checks the result; it replaces the best only if its free energy is lower."""
    order = list(cfg.families)
    st = _state(best)
    for sweep in range(cfg.search_sweeps):
        changed = False
        for i in range(len(qs)):
            cache = {}
            moves = [(idx, new) for idx, new in _moves(st["fams"], order) if idx[0] == i]
            scored = [(_try_move(st, idx, new, qs, grid, ladders, kw, cache), idx, new) for idx, new in moves]
            if not scored:
                continue
            (dF, st2), idx, new = min(scored, key=lambda t: t[0][0])
            if dF < -cfg.search_min_gain:
                log(f"  {', '.join(qs[ii]['label'] for ii in idx)}: {st['fams'][idx[0]]} -> {new}  (dF {dF:+.1f})")
                st = st2; changed = True
        if not changed:
            break
    if st["fams"] != best["fams"]:
        r = joint(st["fams"], st["taus"], st["lam"], np.concatenate(st["xs"] + [st["x_ev"]]), st["events"])
        log(f"  families {' '.join(st['fams'])}: F {best['F']:.1f} -> {r['F']:.1f}")
        if r["F"] < best["F"]:
            best = r
    return best


def _neighbours(best, qs, grid, ladders, cfg, kw):
    """Every one-move neighbour of the best (as in _local_search) with its conditional free-energy change, as
    full states: candidates for the model average."""
    st = _state(best); out = []
    for i in range(len(qs)):
        cache = {}
        for idx, new in _moves(st["fams"], list(cfg.families)):
            if idx[0] != i:
                continue
            dF, st2 = _try_move(st, idx, new, qs, grid, ladders, kw, cache)
            if np.isfinite(dF) and dF < cfg.average_window:
                out.append((dF, st2))
    return out


def _scale_neighbours(best, pool, joint, log):
    """The term-structure scale by descent from the best: halve (then double) while the evidence improves; the
    first step each way is kept in the pool for the average either way."""
    seen = {_key(r) for r in pool}
    for f in (0.5, 2.0):
        cur = best
        while True:
            lam = cur["lam"] * f
            if (tuple(cur["fams"]), float(lam), _key(cur)[2]) in seen or not 1e-4 <= lam <= 64:
                break
            r = joint(cur["fams"], cur["taus"], lam, cur["x"], cur["events"], quick=True)
            seen.add(_key(r))
            if r["F"] < best["F"] - 0.5:
                r = joint(r["fams"], r["taus"], r["lam"], r["x"], r["events"])
                log(f"  lam {lam:g}: F {best['F']:.1f} -> {r['F']:.1f}")
                best = cur = r
            else:
                break
    return best
