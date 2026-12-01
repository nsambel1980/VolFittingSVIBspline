"""Parametric smile curves for one expiry: a nested ladder S3 < C5 < C8 < C12 < C16.

Every curve is written in normalized strike z = ln(K/F) / (sigma0 sqrt T) as

    sigma^2(z) = sigma0^2 f(z),    f(0) = 1,   f'(0) = s2,   f''(0) = c2,   f(z) ~ C+- |z|  (z -> +-inf)

so sigma0 is the at-the-forward (ATF) vol, s2 and c2 the dimensionless ATF skew and curvature, and C+- the
dimensionless wing slopes (Lee: sigma0 sqrt(T) C+- <= 2).

S3   (sigma0, s2, c2): the S3/SSVI hyperbola  f = 1/2 (1 + s2 z) + sqrt(1/4 (1 + s2 z)^2 + 1/2 c2 z^2),
     c2 > 0; its wing slopes are C+- = 1/2 (sqrt(s2^2 + 2 c2) +- s2).
C5   (sigma0, s2, c2, C+, C-): the same kind of hyperbola (an SVI curve) with independent wings, written in these
     five quantities; needs c2 > 0 and -C- < s2 < C+. With C+- at their S3 values it is exactly S3.
C8, C12, C16: C5 + bumps, f = f_C5 + sum_j beta_j B_j(u(z)), with cubic B-splines B_j on a warped coordinate
     u = a asinh(z / a) over [z_L, z_R]:
       - each B_j vanishes with two derivatives at z_L and z_R, so beyond them f is the C5 backbone and C+- keep
         their meaning;
       - the coefficients are restricted to zero value, slope and curvature at z = 0, so sigma0, s2 and c2 stay
         the exact ATF quantities of every family (and their term-structure priors mean the same thing throughout);
       - the levels are nested by knot insertion: 9 uniform intervals in u (6 splines, 3 free), then the 4 midpoints
         nearest the money inserted (10 splines, 7 free), then the next 4 (14 splines, 11 free): 5 + 3, 5 + 7, 5 + 11
         parameters. Every coarse curve is exactly a finer one (`SliceCurve.embed`).
       Limitation: c2 > 0, so an ATF vol maximum (a W smile before an event) is out of reach; events are meant to
       be handled separately, as a jump on a clean background.
"""
import numpy as np

FAMILIES = ("S3", "C5", "C8", "C12", "C16")
N_BACKBONE = {"S3": 3, "C5": 5}
N_BUMP_FREE = {"S3": 0, "C5": 0, "C8": 3, "C12": 7, "C16": 11}


def n_params(family):
    return (3 if family == "S3" else 5) + N_BUMP_FREE[family]


# ---------------------------------------------------------------- backbone hyperbola
def s3_wings(s2, c2):
    r = np.sqrt(s2 ** 2 + 2 * c2)
    return 0.5 * (r + s2), 0.5 * (r - s2)


def hyperbola(s2, c2, Cp, Cm):
    """SVI form f = a + b (rho (z - m) + sqrt((z - m)^2 + sig^2)) with f(0) = 1, f'(0) = s2, f''(0) = c2 and
    wing slopes Cp, Cm. Returns (a, b, rho, m, sig); needs c2 > 0, Cp, Cm > 0 and -Cm < s2 < Cp."""
    b = 0.5 * (Cp + Cm); rho = (Cp - Cm) / (Cp + Cm)
    d = s2 / b - rho                                   # = -m / R,  |d| < 1
    R = b * (1 - d ** 2) / c2
    m = -d * R; sig = R * np.sqrt(1 - d ** 2)
    a = 1 - b * (-rho * m + R)
    return a, b, rho, m, sig


def backbone(z, s2, c2, Cp, Cm):
    """f, f', f'' of the hyperbola at z."""
    a, b, rho, m, sig = hyperbola(s2, c2, Cp, Cm)
    u = z - m; r = np.sqrt(u ** 2 + sig ** 2)
    return a + b * (rho * u + r), b * (rho + u / r), b * sig ** 2 / r ** 3


def backbone_ok(s2, c2, Cp, Cm):
    return c2 > 0 and Cp > 0 and Cm > 0 and -Cm < s2 < Cp


# ---------------------------------------------------------------- bumps
_SPL = {}


def _spline_basis(knots, u):
    """Cubic B-splines on (possibly non-uniform) knots that vanish with two derivatives outside
    [knots[0], knots[-1]]: len(knots) - 4 functions. Returns values and first two u-derivatives, (len(u), n).
    (Evaluated as the interior splines of a knot vector padded by three knots each side, whose base interval is
    exactly [knots[0], knots[-1]], so no spline is truncated.)"""
    from scipy.interpolate import BSpline
    key = tuple(np.round(knots, 12))
    if key not in _SPL:
        d0, d1 = knots[1] - knots[0], knots[-1] - knots[-2]
        t = np.r_[knots[0] - d0 * np.arange(3, 0, -1), knots, knots[-1] + d1 * np.arange(1, 4)]
        n = len(knots) - 4
        C = np.zeros((len(t) - 4, n)); C[3:3 + n] = np.eye(n)
        b = BSpline(t, C, 3, extrapolate=False)
        _SPL[key] = (b, b.derivative(1), b.derivative(2))
    u = np.asarray(u, float)
    return tuple(np.nan_to_num(f(u)) for f in _SPL[key])


class BumpGrid:
    """Nested knot grids in u = a asinh(z / a) over [z_L, z_R] and the constrained bump bases for each level."""

    def __init__(self, z_lo=-6.0, z_hi=3.0, warp=1.5):
        self.z_lo, self.z_hi, self.a = float(z_lo), float(z_hi), float(warp)
        u_lo, u_hi = self.u(z_lo), self.u(z_hi)
        coarse = np.linspace(u_lo, u_hi, 10)                        # 9 intervals
        mids = 0.5 * (coarse[:-1] + coarse[1:])
        mids = mids[np.argsort(np.abs(mids))]                       # nearest the money first
        self.knots = {"C8": coarse, "C12": np.sort(np.r_[coarse, mids[:4]]), "C16": np.sort(np.r_[coarse, mids[:8]])}
        self._null = {}
        for fam, kn in self.knots.items():
            V, D1, D2 = _spline_basis(kn, np.array([0.0]))
            C = np.vstack([V[0], D1[0], D2[0]])                     # value, slope, curvature at z = 0 (u = z there
            _, sv, Vt = np.linalg.svd(C)                            # to second order: u' = 1, u'' = 0)
            self._null[fam] = Vt[3:].T                              # n x (n - 3), orthonormal

    def u(self, z):
        return self.a * np.arcsinh(np.asarray(z, float) / self.a)

    def basis(self, family, z):
        """Free bump functions of a level (columns) and their first two z-derivatives at z."""
        if family not in self.knots:
            return None
        z = np.asarray(z, float); u = self.u(z)
        du = 1 / np.sqrt(1 + (z / self.a) ** 2); d2u = -(z / self.a ** 2) * du ** 3
        V, D1, D2 = _spline_basis(self.knots[family], u)
        N = self._null[family]
        return V @ N, (D1 * du[:, None]) @ N, (D2 * du[:, None] ** 2 + D1 * d2u[:, None]) @ N

    def n_splines(self, family):
        return len(self.knots[family]) - 4


# ---------------------------------------------------------------- the curve
class SliceCurve:
    """One expiry's smile in a family of the ladder.

    p = [sigma0, s2, c2, (C+, C-), (gamma_1 .. gamma_n)]: S3 has 3 entries, C5 has 5, C8/C12/C16 have 5 + 3/7/11.
    sigma0, s2, c2 are the exact ATF vol, skew and curvature in every family."""

    def __init__(self, family, T, grid=None):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        self.family, self.T = family, float(T)
        self.grid = grid if grid is not None else BumpGrid()
        self.n = n_params(family)

    def split(self, p):
        p = np.asarray(p, float)
        sig0, s2, c2 = p[0], p[1], p[2]
        if self.family == "S3":
            Cp, Cm = s3_wings(s2, c2); g = np.zeros(0)
        else:
            Cp, Cm = p[3], p[4]; g = p[5:]
        return sig0, s2, c2, Cp, Cm, g

    def f(self, z, p):
        """f, f', f'' at normalized strikes z."""
        sig0, s2, c2, Cp, Cm, g = self.split(p)
        f0, f1, f2 = backbone(np.asarray(z, float), s2, c2, Cp, Cm)
        if len(g):
            B, B1, B2 = self.grid.basis(self.family, z)
            f0, f1, f2 = f0 + B @ g, f1 + B1 @ g, f2 + B2 @ g
        return f0, f1, f2

    def z(self, k, p):
        return np.asarray(k, float) / (p[0] * np.sqrt(self.T))

    def vol(self, k, p):
        """Implied vol at log-moneyness k."""
        f0, _, _ = self.f(self.z(k, p), p)
        return p[0] * np.sqrt(np.maximum(f0, 0.0))

    def total_variance(self, k, p):
        f0, _, _ = self.f(self.z(k, p), p)
        return p[0] ** 2 * self.T * f0

    def atf_curvature(self, p):
        return float(self.f(np.array([0.0]), p)[2][0])

    def wings(self, p):
        """Total-variance wing slopes sigma0 sqrt(T) C+- (Lee: <= 2)."""
        sig0, s2, c2, Cp, Cm, g = self.split(p)
        return sig0 * np.sqrt(self.T) * Cp, sig0 * np.sqrt(self.T) * Cm

    def butterfly_g(self, z, p):
        """Durrleman's g at z, written in f: (1 - z f'/(2f))^2 - f'^2/4 (1/f + sigma0^2 T/4) + f''/2 >= 0.
        sigma0 enters only through sigma0^2 T."""
        f0, f1, f2 = self.f(z, p)
        f0 = np.maximum(f0, 1e-8)
        return (1 - z * f1 / (2 * f0)) ** 2 - f1 ** 2 / 4 * (1 / f0 + p[0] ** 2 * self.T / 4) + f2 / 2

    def backbone_ok(self, p):
        sig0, s2, c2, Cp, Cm, g = self.split(p)
        return sig0 > 0 and backbone_ok(s2, c2, Cp, Cm)

    def embed(self, p, family):
        """The same curve written in a richer family (exact for S3 -> C5 and C5 -> any bump level; between bump
        levels by knot insertion)."""
        sig0, s2, c2, Cp, Cm, g = self.split(p)
        q = np.r_[sig0, s2, c2, Cp, Cm, np.zeros(N_BUMP_FREE[family])]
        if len(g):
            # least-squares refit of the bump part on a fine grid: exact, since the coarse space is a subspace
            zz = np.linspace(self.grid.z_lo, self.grid.z_hi, 400)
            B_old = self.grid.basis(self.family, zz)[0]; B_new = self.grid.basis(family, zz)[0]
            q[5:] = np.linalg.lstsq(B_new, B_old @ g, rcond=None)[0]
        return q
