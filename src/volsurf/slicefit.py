"""One expiry at a time: fit every family of the ladder, score each by its Laplace evidence.

Posterior for a slice in family F with bump scale tau:

    -ln p = sum_i -ln L_i(sigma_model(k_i))                        (likelihood.py)
            + prior(sigma0, s2, c2)                               shared by all families
            + 1/2 sum_+- (ln(C+- / C+-_S3) / w_C)^2 + ln C+-      C5 and up: wings around the S3 wings
            + 1/2 |gamma / tau|^2                                 bump families

subject to the hard constraints of arbitrage.py (an SQP: scipy's SLSQP). The evidence of (F, tau) is the
Laplace approximation with a Gauss-Newton Hessian; the family's evidence averages over a log-uniform tau grid.
Free energy = -ln evidence (lower is better); "Klassen's law" is that the right number of parameters grows with
the information in the quotes, and the evidence makes that choice per expiry.
"""
import numpy as np
from scipy.special import logsumexp

from .curves import SliceCurve, BumpGrid, FAMILIES, s3_wings, N_BUMP_FREE
from .likelihood import VolLikelihood
from .arbitrage import slice_constraints, check_grid, report
from .quotes import initial_atf
from . import sqp
from .events import event_vols, event_otm
from .black import implied_w_otm

TAU_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
W_SIG0, W_S2, W_LNC2, W_WING = 0.5, 2.0, 1.5, 0.5


def to_free(family, p):
    """Unconstrained coordinates xi of a valid parameter vector: S3 (ln sigma0, s2, ln c2);
    C5 and up (ln sigma0, ln c2, ln b, atanh rho, atanh d, gamma) with C+- = b (1 +- rho), s2 = b (rho + d)."""
    p = np.asarray(p, float)
    if family == "S3":
        return np.r_[np.log(p[0]), p[1], np.log(p[2])]
    s2, c2, Cp, Cm = p[1], p[2], p[3], p[4]
    b = 0.5 * (Cp + Cm); rho = (Cp - Cm) / (Cp + Cm); d = s2 / b - rho
    return np.r_[np.log(p[0]), np.log(c2), np.log(b), np.arctanh(rho), np.arctanh(d), p[5:]]


def from_free(family, xi):
    xi = np.asarray(xi, float)
    if family == "S3":
        return np.r_[np.exp(xi[0]), xi[1], np.exp(xi[2])]
    b, rho, d = np.exp(xi[2]), np.tanh(xi[3]), np.tanh(xi[4])
    return np.r_[np.exp(xi[0]), b * (rho + d), np.exp(xi[1]), b * (1 + rho), b * (1 - rho), xi[5:]]


class SlicePosterior:
    def __init__(self, q, family, tau=0.1, grid=None, blur=0.25, pull=2.5):
        self.q, self.family, self.tau = q, family, tau
        self.curve = SliceCurve(family, q["T"], grid)
        self.lik = VolLikelihood(q, blur=blur, pull=pull)
        self.zc = check_grid(self.curve.grid)
        self.sig_ref = q["sigma0"]
        self.comps = None          # jump mixture of the events before this expiry (set by the joint fit)

    # ---- model vols
    def vols(self, p, comps=None):
        comps = self.comps if comps is None else comps
        if comps:
            return event_vols(self.curve, p, self.q["k"], self.q["T"], comps)
        return self.curve.vol(self.q["k"], p)

    def jac(self, p, eps=1e-7):
        v0 = self.vols(p); J = np.empty((len(v0), len(p)))
        for j in range(len(p)):
            dp = np.zeros(len(p)); dp[j] = eps * max(1.0, abs(p[j]))
            J[:, j] = (self.vols(p + dp) - v0) / dp[j]
        return v0, J

    # ---- prior (value, gradient, Hessian; all analytic)
    def prior(self, p, atf=True, wings=True, bumps=True):
        """-ln prior density in p, its gradient and Hessian (analytic). The pieces can be switched off when the
        joint fit gives a quantity a term-structure prior instead (each parameter gets exactly one prior):
        atf: sigma0, s2, c2; wings: C+- (C5 and up); bumps: True (all), False (none), or a matrix N with
        orthonormal columns: the prior on N' gamma only (the directions the previous expiry does not share)."""
        sig0, s2, c2, Cp, Cm, g = self.curve.split(p)
        n = len(p); grad = np.zeros(n); H = np.zeros((n, n)); v = 0.0
        if atf:
            # ln sigma0 ~ N(ln sig_ref, W_SIG0^2), density in sigma0 (Jacobian 1/sigma0)
            a = np.log(sig0 / self.sig_ref)
            v += 0.5 * (a / W_SIG0) ** 2 + np.log(sig0)
            grad[0] = (a / W_SIG0 ** 2 + 1) / sig0
            H[0, 0] = (1 / W_SIG0 ** 2 - a / W_SIG0 ** 2 - 1) / sig0 ** 2
            v += 0.5 * (s2 / W_S2) ** 2; grad[1] = s2 / W_S2 ** 2; H[1, 1] = 1 / W_S2 ** 2
            b = np.log(c2)
            v += 0.5 * (b / W_LNC2) ** 2 + b
            grad[2] = (b / W_LNC2 ** 2 + 1) / c2; H[2, 2] = (1 / W_LNC2 ** 2 - b / W_LNC2 ** 2 - 1) / c2 ** 2
            v += 1.5 * np.log(2 * np.pi) + np.log(W_SIG0 * W_S2 * W_LNC2)
        if self.family != "S3" and wings:
            # wings around the S3 wings of the same (s2, c2): Gauss-Newton in (s2, c2, C+, C-)
            r0 = np.sqrt(s2 ** 2 + 2 * c2)
            for idx, C, C0, dC0 in ((3, Cp, 0.5 * (r0 + s2), np.array([0.5 * (s2 / r0 + 1), 0.5 / r0])),
                                    (4, Cm, 0.5 * (r0 - s2), np.array([0.5 * (s2 / r0 - 1), 0.5 / r0]))):
                e = np.log(C / C0)
                v += 0.5 * (e / W_WING) ** 2 + np.log(C)
                de = np.zeros(n); de[idx] = 1 / C; de[1:3] = -dC0 / C0
                grad += e / W_WING ** 2 * de; grad[idx] += 1 / C
                H += np.outer(de, de) / W_WING ** 2
            v += np.log(2 * np.pi) + 2 * np.log(W_WING)
        if len(g) and bumps is not False:
            N = np.eye(len(g)) if bumps is True else np.asarray(bumps)
            if N.shape[1]:
                h = N.T @ g; r = N.shape[1]
                v += 0.5 * np.sum((h / self.tau) ** 2) + r * np.log(self.tau) + 0.5 * r * np.log(2 * np.pi)
                grad[5:] += N @ h / self.tau ** 2; H[5:, 5:] += N @ N.T / self.tau ** 2
        return v, grad, H

    def _derivs(self, xi, eps=1e-7):
        fam = self.family; p = from_free(fam, xi); n = len(xi)
        c0 = self.constraints(p)
        P = np.empty((len(p), n)); A = np.empty((len(c0), n)); pjs, hs = [], []
        for j in range(n):
            dx = eps * max(1.0, abs(xi[j])); e = np.zeros(n); e[j] = dx
            pj = from_free(fam, xi + e); pjs.append(pj); hs.append(dx)
            P[:, j] = (pj - p) / dx; A[:, j] = (self.constraints(pj) - c0) / dx
        if self.comps:                     # after an event: one batched implied-vol inversion for all columns
            k = self.q["k"]; T = self.q["T"]
            o = np.concatenate([event_otm(self.curve, pp, k, self.comps) for pp in [p] + pjs])
            v = np.sqrt(implied_w_otm(np.tile(k, n + 1), np.maximum(o, 1e-300)) / T).reshape(n + 1, len(k))
            v0 = v[0]; J = ((v[1:] - v0) / np.array(hs)[:, None]).T
        else:
            v0 = self.vols(p); J = np.empty((len(v0), n))
            for j in range(n):
                J[:, j] = (self.vols(pjs[j]) - v0) / hs[j]
        return p, v0, c0, J, P, A

    def linearize(self, xi, need=True):
        """-ln posterior (a density in p) with Gauss-Newton derivatives in the free coordinates xi."""
        if not need:
            p = from_free(self.family, xi)
            return dict(f=float(self.lik.terms(self.vols(p))[0].sum() + self.prior(p)[0]), c=self.constraints(p))
        p, v0, c0, J, P, A = self._derivs(xi)
        lv, l1, l2 = self.lik.terms(v0)
        pv, pg, pH = self.prior(p)
        return dict(f=float(lv.sum() + pv), g=J.T @ l1 + P.T @ pg, H=J.T @ (l2[:, None] * J) + P.T @ pH @ P,
                    c=c0, A=A)

    def constraints(self, p):
        return slice_constraints(self.curve, p, self.zc)

    # ---- fit and evidence
    def fit(self, p0, max_iter=200, verbose=False):
        xi, info = sqp.minimize(self.linearize, to_free(self.family, p0), max_iter=max_iter, verbose=verbose)
        return from_free(self.family, xi), info

    def laplace(self, p):
        v0, J = self.jac(p)
        lv, _, l2 = self.lik.terms(v0)
        pv, _, pH = self.prior(p)
        H = J.T @ (l2[:, None] * J) + pH
        sign, logdet = np.linalg.slogdet(H)
        nlp = float(lv.sum() + pv)
        # prior normalizers: Gaussian factors are included as (n/2) ln 2pi in the prior; the Laplace
        # integral contributes (n/2) ln 2pi - 1/2 ln det H
        F = nlp - 0.5 * len(p) * np.log(2 * np.pi) + 0.5 * logdet if sign > 0 else np.inf
        return dict(free_energy=float(F), nll=float(lv.sum()), H=H)

    def stats(self, p):
        v = self.vols(p); q = self.q
        two = q["two"]
        inside = (v >= q["lo"] - 1e-12) & (v <= q["hi"] + 1e-12)
        e = np.where(two, (v - np.nan_to_num(q["mid"])) / q["h"], 0.0)
        out = (v - np.minimum(np.maximum(v, q["lo"]), q["hi"])) / q["h"]     # distance outside, in half-widths
        return dict(n=len(v), inside=float(inside.mean()), rms_h=float(np.sqrt(np.mean(e[two] ** 2))),
                    misses=int((~inside).sum()), worst_out_h=float(np.abs(out).max()),
                    atf_curv=self.curve.atf_curvature(p), **report(self.curve, p, self.zc))


def fit_ladder(q, families=FAMILIES, grid=None, taus=TAU_GRID, blur=0.25, pull=2.5, verbose=False, comps=None):
    """Fit every family of the ladder on one expiry. Returns {family: dict(p, free_energy, tau, stats, by_tau)}.
    comps: a fixed jump mixture (events before this expiry); the curve is then the background."""
    grid = grid if grid is not None else BumpGrid()
    sig0, s2, c2 = initial_atf(q)
    out = {}
    p_s3 = None
    for fam in families:
        rows = []
        for tau in (taus if N_BUMP_FREE[fam] else (None,)):
            post = SlicePosterior(q, fam, tau=tau or 0.1, grid=grid, blur=blur, pull=pull)
            post.comps = comps
            start = np.r_[sig0, s2, c2] if "S3" not in out else out["S3"]["p"]
            p0 = start if fam == "S3" else SliceCurve("S3", q["T"], grid).embed(start, fam)
            prev = _prev(fam, out)
            cands = [p0]
            if prev not in (None, "S3"):                                # warm start from the previous level
                cands.append(SliceCurve(prev, q["T"], grid).embed(out[prev]["p"], fam))
            if rows:                                                    # ... and from the previous tau
                cands.append(rows[-1]["p"])
            cands = [c for c in cands if post.curve.backbone_ok(c)]
            p0 = min(cands, key=lambda c: post.linearize(to_free(fam, c), False)["f"])
            p, res = post.fit(p0)
            lap = post.laplace(p)
            feas = float(post.constraints(p).min())
            rows.append(dict(tau=tau, p=p, free_energy=lap["free_energy"], nll=lap["nll"], feasible=feas,
                             success=res["status"], stats=post.stats(p)))
            if verbose:
                print(f"  {fam:4s} tau={tau}  F={lap['free_energy']:.2f}  nll={lap['nll']:.2f}  "
                      f"in={rows[-1]['stats']['inside']:.3f}  feas={feas:.1e}  {res['status']} {res['iterations']}")
        Fs = np.array([r["free_energy"] for r in rows])
        F_fam = -(logsumexp(-Fs) - np.log(len(Fs)))
        best = rows[int(np.argmin(Fs))]
        out[fam] = dict(family=fam, p=best["p"], tau=best["tau"], free_energy=float(F_fam), stats=best["stats"],
                        by_tau=[{k: v for k, v in r.items() if k != "p"} for r in rows], feasible=best["feasible"])
    return out


def _prev(fam, out):
    order = [f for f in FAMILIES if f in out]
    return order[-1] if order else None
