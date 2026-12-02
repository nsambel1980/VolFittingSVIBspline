"""End to end on a synthetic market with a known SSVI truth: joint fit, constraints, complete surface, error bars."""
import numpy as np
import pytest

from volsurf.config import Config
from volsurf.fit import fit_surface
from volsurf.diagnostics import summary

pytestmark = pytest.mark.slow
CFG = Config(lam_grid=(0.25, 1.0), refine_families=False)


@pytest.fixture(scope="module")
def fitted(synthetic):
    res = fit_surface(synthetic, CFG, log=lambda *a: None)
    return synthetic, res


def test_recovers_the_truth_inside_the_quotes(fitted):
    mk, res = fitted
    surf = res["surface"]
    for s in range(surf.nT):
        f = mk["full"][s]
        err = 100 * np.abs(surf.iv_slice(s, f["k"]) - f["iv_true"])
        assert err.max() < 0.15, (s, err.max())                   # vol points; half-spreads are 0.05-0.3
    c = summary(mk, surf)
    assert c["inside"] > 0.98 and c["arbitrage_free"]


def test_evidence_record(fitted):
    _, res = fitted
    rec = res["record"]
    assert len(rec["families"]) == 4
    assert [r["lam"] for r in rec["lam_scan"]] == list(CFG.lam_grid)
    assert rec["free_energy"] <= min(r["free_energy"] for r in rec["lam_scan"]) + 1e-9   # the descent only improves
    assert rec["families"] == ["S3"] * 4                                  # the truth is an SSVI surface
    if rec["average"]:
        w = [a["weight"] for a in rec["average"]]
        assert abs(sum(w) - 1) < 1e-12 and w == sorted(w, reverse=True)


def test_complete_surface_is_arbitrage_free_and_continuous(fitted):
    _, res = fitted
    surf = res["surface"]
    arb = surf.check()
    assert arb["min_butterfly"] > -1e-10 and arb["min_calendar"] > -1e-10
    k = np.linspace(-0.4, 0.3, 41)
    for i, T in enumerate(surf.T):                                   # continuous through every expiry
        for side in (T * (1 - 1e-7), T * (1 + 1e-7)):
            np.testing.assert_allclose(surf.calls(k, side), surf.c_slice(i, k), atol=1e-7)
    # beyond the last expiry: a martingale extension (forward and mass preserved: c(k -> -inf) = 1 - e^k)
    kk = np.array([-6.0, -4.0])
    np.testing.assert_allclose(surf.calls(kk, 2 * surf.T[-1]), 1 - np.exp(kk), atol=1e-6)


def test_error_bars_are_small_where_quotes_are_dense(fitted):
    _, res = fitted
    surf = res["surface"]
    sd_atm = surf.iv_error(1, np.array([0.0]))[0]
    sd_far = surf.iv_error(1, np.array([-1.5]))[0]                   # far beyond the quoted strikes
    assert 0 < sd_atm < 1e-3 and sd_far > sd_atm


def test_model_average_is_arbitrage_free_and_between_its_members(fitted):
    from volsurf.surface import MixtureSurface
    _, res = fitted
    s = res["surface"]
    members = s.members if isinstance(s, MixtureSurface) else [s]
    m = MixtureSurface(members * 2 if len(members) == 1 else members, np.ones(max(len(members), 2)))
    k = np.linspace(-0.3, 0.2, 21)
    lo = np.min([x.iv_slice(2, k) for x in m.members], axis=0); hi = np.max([x.iv_slice(2, k) for x in m.members], axis=0)
    v = m.iv_slice(2, k)
    assert np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9)
    arb = m.check()
    assert arb["min_butterfly"] > -1e-10 and arb["min_calendar"] > -1e-10


def test_constraints_bind_against_a_calendar_crossing_market():
    """Two expiries whose quotes cross in total variance at the money: the fit must not follow them."""
    T = np.array([0.25, 0.5]); k = np.linspace(-0.3, 0.2, 40); exps = []
    for Ti, a in zip(T, (0.22, 0.15)):                               # ATM vol falls fast: w(0.5) < w(0.25) at k=0
        iv = a + 0.0 * k - 0.25 * k
        exps.append(dict(T=Ti, k=k, iv_bid=iv - 0.001, iv_ask=iv + 0.001))
    from volsurf.market import build_market_from_vols
    mk = build_market_from_vols(exps, Config())
    res = fit_surface(mk, CFG.with_(lam_grid=(1.0,)), log=lambda *a: None)
    surf = res["surface"]
    kk = np.linspace(-0.5, 0.5, 201)
    assert np.all(surf.w_slice(1, kk) >= surf.w_slice(0, kk) - 1e-12)
    assert surf.check()["min_calendar"] > -1e-10
