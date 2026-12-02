"""Gauss-Newton SQP with hard inequality constraints.

Each iteration linearizes the problem at x,

    min_d  1/2 d' (H + mu D) d + g' d      subject to   c(x) + A d >= 0,

solves the QP with OSQP (sparse; the joint fit's H is block-tridiagonal), and accepts the step if it lowers the
merit  f + rho * sum(max(0, -c)).  mu is a Levenberg-Marquardt damping (D = diag(H) floor), raised on a rejected
step and lowered on an accepted one. H is the Gauss-Newton Hessian (positive semi-definite by construction).
"""
import numpy as np
import scipy.sparse as sp
import osqp
import quadprog


def _qp(P, q, A, lo, warm=None, eps=1e-9):
    m = osqp.OSQP()
    P = sp.triu(sp.csc_matrix(P), format="csc"); A = sp.csc_matrix(A)
    m.setup(P=P, q=q, A=A, l=lo, u=np.full(len(lo), np.inf), verbose=False, eps_abs=eps, eps_rel=eps,
            max_iter=20000, polishing=False)
    if warm is not None:
        m.warm_start(x=warm)
    r = m.solve()
    return r.x, r.y, r.info.status


def _qp_active(P, q, A, lo, work):
    """Dense QP by Goldfarb-Idnani (quadprog) on a working set of rows, growing it until every row holds.
    Exact for the linearized problem; small because most check points are far from binding."""
    P = P.toarray() if sp.issparse(P) else np.asarray(P)
    P = 0.5 * (P + P.T)
    # scale for conditioning: unit diagonal in the variables, unit-norm constraint rows
    Ds = 1 / np.sqrt(np.maximum(np.diag(P), 1e-300))
    P = Ds[:, None] * P * Ds[None, :]; q = Ds * q
    A = sp.csr_matrix(A) @ sp.diags(Ds)
    rn = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel()); rn = np.where(rn > 0, rn, 1.0)
    A = sp.diags(1 / rn) @ A; lo = lo / rn
    W = np.asarray(sorted(work), int)
    for _ in range(50):
        try:
            if len(W):
                d, *_, lag, act = quadprog.solve_qp(P, -q, A[W].toarray().T, lo[W], 0)
            else:
                d, lag = np.linalg.solve(P, -q), np.zeros(0)
        except (ValueError, np.linalg.LinAlgError):              # e.g. linearized constraints inconsistent
            return None, None, set(W)
        viol = np.where(A @ d - lo < -1e-12 * (1 + np.abs(lo)))[0]
        if len(viol) == 0:
            y = np.zeros(A.shape[0]); y[W] = lag
            return Ds * d, y / rn, set(W[lag > 0]) | set(np.where(A @ d - lo < 1e-9)[0])
        W = np.union1d(W, viol)
    return None, None, set(W)


def minimize(lin, x0, max_iter=200, tol=1e-9, tol_abs=1e-4, mu0=1e-3, feas_tol=1e-9, verbose=False):
    """lin(x, need_derivs) -> dict(f, c) and, if need_derivs, also g, H, A. Returns (x, info)."""
    x = np.asarray(x0, float).copy()
    L = lin(x, True)
    mu, rho = mu0, 10.0
    merit = lambda R: R["f"] + rho * np.sum(np.maximum(0.0, -R["c"]))
    hist = []; work_prev = set(); small = 0
    status = "max_iter"
    for it in range(max_iter):
        H = L["H"]; Hd = H.diagonal() if sp.issparse(H) else np.diag(H)
        D = np.maximum(Hd, 1e-12 * max(Hd.max(), 1.0))
        accepted = False
        for _ in range(30):
            P = (H + mu * sp.diags(D)) if sp.issparse(H) else H + mu * np.diag(D)
            work = set(np.where(L["c"] < 1e-8)[0]) | work_prev
            d, y, work_new = _qp_active(P, L["g"], L["A"], -L["c"], work)
            if d is None:                                          # fall back to OSQP on the full problem
                d, y, st = _qp(P, L["g"], L["A"], -L["c"]); work_new = set()
            if d is None or not np.all(np.isfinite(d)):
                mu *= 10; continue
            if y is not None and np.all(np.isfinite(y)):
                rho = max(rho, 2 * np.abs(y).max())
            pred = -(L["g"] @ d + 0.5 * d @ (H @ d)) + rho * (np.sum(np.maximum(0, -L["c"]))
                                                               - np.sum(np.maximum(0, -(L["c"] + L["A"] @ d))))
            T = lin(x + d, False)
            if not np.isfinite(T["f"]) or not np.all(np.isfinite(T["c"])):
                mu *= 10; continue
            act = merit(L) - merit(T)
            if act > 0.1 * pred or (act >= 0 and pred <= 1e-14):
                accepted = True; break
            mu *= 4
        if not accepted:
            status = "no_progress"; break
        x = x + d
        gain = act; work_prev = work_new
        L = lin(x, True)
        mu = max(mu / 3, 1e-12)
        hist.append(L["f"])
        if verbose:
            print(f"    it {it}: f={L['f']:.6f} gain={gain:.2e} mu={mu:.1e} min c={L['c'].min():.1e} |d|={np.abs(d).max():.1e}")
        small = small + 1 if gain < max(tol_abs, tol * abs(L["f"])) else 0
        if small >= 2 and L["c"].min() >= -feas_tol:
            status = "converged"; break
    return x, dict(status=status, iterations=len(hist), f=L["f"], min_c=float(L["c"].min()), lin=L)
