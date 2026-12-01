"""Events as jumps on a background: identities, no-arbitrage, and detection on the synthetic single name."""
import numpy as np
import pytest

from volsurf.black import call, otm, implied_w_otm
from volsurf.events import Event, mixture, convolve_otm, convolve_calls


def test_jump_laws_are_martingales():
    for ev, xi in ((Event(1, "gauss"), np.log([0.08])), (Event(1, "bimodal"), np.log([0.12, 0.03]))):
        comps = ev.components(xi)
        assert np.isclose(sum(w * np.exp(m + v / 2) for w, m, v in comps), 1.0, atol=1e-14)
        mean = sum(w * m for w, m, v in comps)
        var = sum(w * (v + (m - mean) ** 2) for w, m, v in comps)
        assert np.isclose(var, ev.variance(xi), rtol=1e-12)              # a^2 + b^2


def test_gaussian_jump_on_lognormal_adds_variance():
    """Black with total variance w, convolved with a lognormal jump of variance v, is Black with w + v."""
    k = np.linspace(-1.0, 0.6, 33); w, v = 0.03, 0.02
    comps = Event(1, "gauss").components(np.log([np.sqrt(v)]))
    o = convolve_otm(lambda kk: np.full_like(kk, w), k, comps)
    np.testing.assert_allclose(implied_w_otm(k, o), w + v, rtol=1e-8)
    c = convolve_calls(lambda kk: call(kk, np.full_like(kk, w)), k, comps)
    np.testing.assert_allclose(c, call(k, w + v), atol=1e-12)


def test_bimodal_jump_makes_a_w_smile_and_stays_arbitrage_free():
    k = np.linspace(-0.6, 0.5, 2201); K = np.exp(k)
    comps = Event(1, "bimodal").components(np.log([0.15, 0.02]))
    w_bg = 0.2 ** 2 * 0.05
    o = convolve_otm(lambda kk: np.full_like(kk, w_bg), k, comps)
    iv = np.sqrt(implied_w_otm(k, o) / 0.05)
    atm = np.argmin(np.abs(k))
    assert iv[atm] > iv[atm - 200] and iv[atm] > iv[atm + 200]          # an ATF vol maximum: the W shape
    c = np.where(k < 0, 1 - np.exp(k) + o, o)
    b = np.diff(np.diff(c) / np.diff(K))
    assert b.min() > -1e-12                                              # convex in strike
    assert np.all(o >= otm(k, w_bg) - 1e-15)                             # never below the background (calendar)


def test_mixtures_compose_and_apply_after_the_event():
    e1, e2 = Event(2, "gauss"), Event(4, "bimodal")
    xs = [np.log([0.05]), np.log([0.1, 0.02])]
    assert mixture([e1, e2], xs, 1) is None
    assert len(mixture([e1, e2], xs, 2)) == 1 and len(mixture([e1, e2], xs, 5)) == 2
    v = sum(w * v_ for w, m, v_ in mixture([e1, e2], xs, 5))
    assert np.isclose(v, 0.05 ** 2 + 0.02 ** 2)


@pytest.mark.slow
def test_finds_the_earnings_event_of_the_synthetic_book():
    from volsurf import Config
    from volsurf.market import build_market_from_rows
    from volsurf.synthetic import book
    from volsurf.fit import fit_surface
    bk = book()
    ex = bk["expiries"][1:7]                                             # 2 weeklies before, 4 expiries after
    cfg = Config(expiries=ex, refine_families=False, lam_grid=(0.0625,), families=("S3", "C5", "C8", "C12"))
    mk = build_market_from_rows(bk["rows"], bk["spot"], bk["quote_time"], cfg)
    res = fit_surface(mk, cfg, log=lambda *a: None)
    ev = res["record"]["events"]
    assert len(ev) == 1 and ev[0]["kind"] == "bimodal"
    assert ev[0]["between"] == [mk["info"][1]["label"], mk["info"][2]["label"]]
    assert abs(ev[0]["a"] - 0.15) < 0.02                                 # truth: +0.14 / -0.16 log jumps
    assert res["surface"].check()["min_calendar"] > -1e-9
