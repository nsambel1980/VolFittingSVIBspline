"""Static no-arbitrage conditions on a smile, as inequality vectors (>= 0 means satisfied).

Butterfly: Durrleman's g >= 0 (in f, see SliceCurve.butterfly_g) on a strike grid that is uniform in the warped
coordinate u = a asinh(z / a) and reaches far into both wings, plus f >= f_min. Beyond the grid the curve is the
backbone hyperbola, whose g tends to 1/4 - (Lee slope)^2 / 16 >= 0 once Lee holds.
Lee: total-variance wing slopes sigma0 sqrt(T) C+- <= 2 (kept a margin below).
Backbone: c2 > 0, C+- > 0 and -C- < s2 < C+ (the hyperbola exists).
"""
import numpy as np

F_MIN = 0.01          # f = sigma^2 / sigma0^2 at least this anywhere on the grid
LEE_MAX = 1.95
EPS = 1e-4
G_MIN = 1e-3        # butterfly margin: g >= G_MIN on the check grid keeps g >= 0 between its points


def check_grid(grid, per_interval=12, beyond=3.0):
    """Check points uniform in u: per_interval per finest knot interval inside the bump range, continuing at the
    same spacing out to `beyond` times the range on each side (the backbone wings)."""
    kn = grid.knots["C16"]; du = np.diff(kn).min() / per_interval
    u = np.arange(grid.u(beyond * min(grid.z_lo, -1.0)), grid.u(beyond * max(grid.z_hi, 1.0)) + du, du)
    return grid.a * np.sinh(u / grid.a)


def slice_constraints(curve, p, zc):
    """All inequality constraints of one slice (vector, >= 0)."""
    sig0, s2, c2, Cp, Cm, g = curve.split(p)
    wp, wm = curve.wings(p)
    out = [np.array([c2 - EPS, Cp - EPS, Cm - EPS, Cp - s2 - EPS, Cm + s2 - EPS, LEE_MAX - wp, LEE_MAX - wm])]
    if min(c2, Cp, Cm, Cp - s2, Cm + s2) <= 0:        # the hyperbola does not exist: report only the above
        return np.r_[out[0], np.full(2 * len(zc), -1.0)]
    f0 = curve.f(zc, p)[0]
    out += [f0 - F_MIN, curve.butterfly_g(zc, p) - G_MIN]
    return np.concatenate(out)


def report(curve, p, zc=None):
    zc = check_grid(curve.grid) if zc is None else zc
    gz = curve.butterfly_g(zc, p); f0 = curve.f(zc, p)[0]; wp, wm = curve.wings(p)
    return dict(min_g=float(gz.min()), z_min_g=float(zc[np.argmin(gz)]), min_f=float(f0.min()),
                lee_put=float(wm), lee_call=float(wp))
