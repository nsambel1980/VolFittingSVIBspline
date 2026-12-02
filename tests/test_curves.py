import numpy as np
import pytest

from volsurf.black import durrleman
from volsurf.curves import FAMILIES, N_BUMP_FREE, BumpGrid, SliceCurve, s3_wings

GRID = BumpGrid(-6.0, 3.0, 1.5)


def params(family, seed=0, amp=0.05):
    p = np.r_[0.2, -0.8, 1.2]
    if family == "S3":
        return p
    Cp, Cm = s3_wings(-0.8, 1.2)
    return np.r_[p, 1.1 * Cp, 0.9 * Cm, np.random.default_rng(seed).normal(0, amp, N_BUMP_FREE[family])]


@pytest.mark.parametrize("family", FAMILIES)
def test_atf_vol_skew_curvature_are_the_parameters(family):
    c = SliceCurve(family, 0.5, GRID)
    p = params(family)
    f0, f1, f2 = c.f(np.array([0.0]), p)
    assert c.n == len(p) == {"S3": 3, "C5": 5, "C8": 8, "C12": 12, "C16": 16}[family]
    assert np.allclose([f0[0], f1[0], f2[0]], [1.0, -0.8, 1.2], atol=1e-12)
    assert np.isclose(c.vol(np.array([0.0]), p)[0], 0.2)


def test_s3_is_the_ssvi_hyperbola_and_c5_contains_it():
    z = np.linspace(-8, 8, 41); s2, c2 = -0.8, 1.2
    ref = 0.5 * (1 + s2 * z) + np.sqrt(0.25 * (1 + s2 * z) ** 2 + 0.5 * c2 * z ** 2)
    s3 = SliceCurve("S3", 1.0, GRID)
    assert np.abs(s3.f(z, [0.2, s2, c2])[0] - ref).max() < 1e-12
    c5 = SliceCurve("C5", 1.0, GRID)
    assert np.abs(c5.f(z, s3.embed([0.2, s2, c2], "C5"))[0] - ref).max() < 1e-12


@pytest.mark.parametrize("family", ["C5", "C16"])
def test_wings_are_the_backbone_beyond_the_bump_range(family):
    c = SliceCurve(family, 0.5, GRID)
    p = params(family)
    zl = np.array([-50.0, -500.0]); zr = np.array([50.0, 500.0])
    Cp, Cm = p[3], p[4]
    assert np.allclose(np.diff(c.f(zl, p)[0]) / np.diff(zl), -Cm, rtol=1e-3)
    assert np.allclose(np.diff(c.f(zr, p)[0]) / np.diff(zr), Cp, rtol=1e-3)
    c5 = SliceCurve("C5", 0.5, GRID)
    out = np.r_[np.linspace(-20, -6.01, 9), np.linspace(3.01, 20, 9)]
    assert np.abs(c.f(out, p)[0] - c5.f(out, p[:5])[0]).max() < 1e-14


def test_levels_are_nested_by_knot_insertion():
    zz = np.linspace(-7, 4, 500)
    for a, b in [("C5", "C8"), ("C8", "C12"), ("C12", "C16"), ("C8", "C16")]:
        ca, cb = SliceCurve(a, 0.5, GRID), SliceCurve(b, 0.5, GRID)
        pa = params(a, seed=3)
        assert np.abs(ca.f(zz, pa)[0] - cb.f(zz, ca.embed(pa, b))[0]).max() < 1e-12


def test_derivatives_and_butterfly_g_match_finite_differences():
    c = SliceCurve("C16", 0.5, GRID)
    p = params("C16", seed=1)
    z = np.linspace(-7, 4, 61); h = 1e-5
    f0, f1, f2 = c.f(z, p)
    fp, fm = c.f(z + h, p)[0], c.f(z - h, p)[0]
    assert np.abs((fp - fm) / (2 * h) - f1).max() < 1e-8
    assert np.abs((fp - 2 * f0 + fm) / h ** 2 - f2).max() < 1e-3
    k = z * p[0] * np.sqrt(c.T)
    g_num, _ = durrleman(lambda kk: c.total_variance(kk, p), k)
    assert np.abs(c.butterfly_g(z, p) - g_num).max() < 1e-3


def test_lee_wings_in_total_variance():
    c = SliceCurve("C5", 2.0, GRID)
    p = params("C5")
    wp, wm = c.wings(p)
    k = np.array([-40.0, -41.0])
    assert np.isclose(np.diff(c.total_variance(k, p))[0] / np.diff(k)[0], -wm, rtol=1e-3)
