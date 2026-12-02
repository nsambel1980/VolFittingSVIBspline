"""Fast unit tests: splines, Black formulas, SSVI identities, likelihood derivatives, put-call parity."""
import datetime as dt
import numpy as np
from scipy.interpolate import BSpline

from volsurf.splines import full_bspline_basis, uniform_knots
from volsurf.black import call, implied_w, durrleman, density_from_calls
from volsurf.synthetic import ssvi_w, psi_law
from volsurf.likelihood import VolLikelihood
from volsurf.market import build_market_from_rows, build_market_from_vols, load_vol_csv
from volsurf.config import Config
from conftest import synthetic_quotes, FAST
import pytest


# ---------------------------------------------------------------- splines
def test_full_basis_partition_of_unity_and_full_support():
    t = uniform_knots(-5.55, 3.05, 19)
    x = np.linspace(t[3], t[-4], 400)                       # where all overlapping splines exist
    B = full_bspline_basis(t, x)
    assert B.shape == (400, 19)
    np.testing.assert_allclose(B.sum(1), 1.0, atol=1e-12)
    # the outermost splines are non-zero near the ends; scipy's BSpline(t, eye) truncates them to zero
    x_edge = np.array([t[0] + 0.3 * (t[1] - t[0])])
    assert full_bspline_basis(t, x_edge)[0, 0] > 0
    truncated = np.nan_to_num(BSpline(t, np.eye(19), 3, extrapolate=False)(x_edge))
    assert truncated[0, 0] == 0


# ---------------------------------------------------------------- Black and Durrleman
def test_implied_variance_round_trip():
    k = np.linspace(-1.0, 0.5, 31); w = 0.04 + 0.05 * k ** 2
    np.testing.assert_allclose(implied_w(k, call(k, w)), w, rtol=1e-9)


def test_durrleman_density_is_a_martingale_density():
    k = np.linspace(-3, 2, 20001); dk = k[1] - k[0]
    wf = lambda kk: ssvi_w(kk, 0.02, psi_law(0.02, 1.2, 0.45), -0.7)
    g, q = durrleman(wf, k)
    assert g.min() > 0
    assert abs(q.sum() * dk - 1) < 1e-4                    # mass
    assert abs((np.exp(k) * q).sum() * dk - 1) < 1e-4      # forward
    q_fd = density_from_calls(call(k, wf(k)), k)
    big = q[1:-1] > 1e-3 * q.max()
    np.testing.assert_allclose(q_fd[big], q[1:-1][big], rtol=2e-3)


# ---------------------------------------------------------------- likelihood
def _lik(lo, hi, mid, h, two):
    return VolLikelihood(dict(lo=np.asarray(lo, float), hi=np.asarray(hi, float), mid=np.asarray(mid, float),
                              h=np.asarray(h, float), two=np.asarray(two, bool)))


def test_likelihood_derivatives_match_finite_differences():
    L = _lik([0.2, 0, 0.3, 0.2], [0.21, 0.5, np.inf, 0.21], [0.205, np.nan, np.nan, 0.205],
             [0.005, 0.005, 0.01, 0.005], [1, 0, 0, 1])
    for s in (0.1, 0.2, 0.205, 0.25, 0.45, 0.55, 0.9):
        v, d1, d2 = L.terms(np.full(4, s)); e = 1e-6
        vp, vm = L.terms(np.full(4, s + e))[0], L.terms(np.full(4, s - e))[0]
        np.testing.assert_allclose((vp - vm) / (2 * e), d1, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose((vp - 2 * v + vm) / e ** 2, d2, rtol=1e-4, atol=1.0)
        assert np.all(np.isfinite(v)) and np.all(d2 >= 0)


# ---------------------------------------------------------------- market: put-call parity
def test_parity_recovers_forward_and_discount():
    F, D, T = 7000.0, 0.98, 0.5
    expiry = dt.datetime(2027, 5, 19, 9, 30); quote_time = expiry - dt.timedelta(days=0.5 * 365)
    th = 0.2 ** 2 * T; wf = lambda k: ssvi_w(k, th, psi_law(th, 1.2, 0.45), -0.7)
    rows = []
    for K in np.arange(5000.0, 8400.0, 25.0):
        k = np.log(K / F); c = D * F * call(k, wf(k)); p = c - D * (F - K)
        for cp, price in (("C", c), ("P", p)):
            rows.append(dict(root="SPX", ymd="270519", cp=cp, K=K, bid=price - 0.05, ask=price + 0.05))
    cfg = Config(expiries=(("SPX", "270519"),), n_per_expiry=25)
    mk = build_market_from_rows(rows, 7050.0, quote_time, cfg)
    assert abs(mk["info"][0]["F"] / F - 1) < 1e-9 and abs(mk["info"][0]["D"] / D - 1) < 1e-9
    assert abs(mk["T"][0] - T) < 1e-12
    f = mk["full"][0]
    np.testing.assert_allclose(f["iv_mid"], np.sqrt(wf(f["k"]) / T), atol=1e-8)


# ---------------------------------------------------------------- market: from implied vols
def test_vols_give_the_same_market_as_prices():
    """Prices -> market, then that market's vols -> build_market_from_vols: the same fitted quotes."""
    F, D, T = 7000.0, 0.98, 0.5
    expiry = dt.datetime(2027, 5, 19, 9, 30); quote_time = expiry - dt.timedelta(days=0.5 * 365)
    th = 0.2 ** 2 * T; wf = lambda k: ssvi_w(k, th, psi_law(th, 1.2, 0.45), -0.7)
    rows = []
    for K in np.arange(5000.0, 8400.0, 25.0):
        k = np.log(K / F); c = D * F * call(k, wf(k)); p = c - D * (F - K)
        for cp, price in (("C", c), ("P", p)):
            rows.append(dict(root="SPX", ymd="270519", cp=cp, K=K, bid=price * 0.99 - 0.05, ask=price * 1.01 + 0.05))
    cfg = Config(expiries=(("SPX", "270519"),), n_per_expiry=25)
    mp = build_market_from_rows(rows, 7050.0, quote_time, cfg)
    f, q = mp["full"][0], mp["info"][0]
    mv = build_market_from_vols([dict(expiry="2027-05-19", root="SPX", strike=f["K"], forward=q["F"],
                                      iv_bid=f["iv_bid"], iv_ask=f["iv_ask"], iv_mid=f["iv_mid"])], cfg,
                                quote_time=quote_time)
    for key in ("T", "k", "i", "theta_atm"):
        np.testing.assert_allclose(mv[key], mp[key], atol=1e-12, err_msg=key)
    for key in ("c_bid", "c_ask", "c_mid", "h"):                      # prices -> vols -> prices
        np.testing.assert_allclose(mv[key], mp[key], atol=1e-10, err_msg=key)


def test_vol_csv_round_trip(tmp_path):
    expiries = synthetic_quotes(FAST, n_all=30)
    path = tmp_path / "vols.csv"
    with open(path, "w") as fh:
        fh.write("T,k,iv_bid,iv_ask\n")
        for e in expiries:
            for row in zip(e["k"], e["iv_bid"], e["iv_ask"]):
                fh.write(f"{float(e['T'])!r}," + ",".join(repr(float(v)) for v in row) + "\n")
    loaded = load_vol_csv(path)
    assert [e["T"] for e in loaded] == [e["T"] for e in expiries]
    a = build_market_from_vols(expiries, FAST.with_(n_per_expiry=12))
    b = build_market_from_vols(loaded, FAST.with_(n_per_expiry=12))
    for key in ("k", "i", "iv_bid", "iv_ask"):
        np.testing.assert_allclose(a[key], b[key], atol=1e-15)


def test_mid_vols_only_and_input_checks():
    e = synthetic_quotes(FAST, n_all=30)[1]
    mk = build_market_from_vols([dict(T=e["T"], k=e["k"], iv_mid=e["iv_mid"])], FAST)
    assert np.all(mk["c_ask"] - mk["c_bid"] > 0) and np.all(mk["iv_ask"] - mk["iv_bid"] < 1e-4)
    mk = build_market_from_vols([dict(T=e["T"], k=e["k"], iv_mid=e["iv_mid"], half_spread=0.002)], FAST)
    np.testing.assert_allclose(mk["iv_ask"] - mk["iv_bid"], 0.004, atol=1e-8)
    with pytest.raises(ValueError, match="percentages"):
        build_market_from_vols([dict(T=e["T"], k=e["k"], iv_mid=100 * e["iv_mid"])], FAST)
    with pytest.raises(ValueError, match="bracket"):
        build_market_from_vols([dict(T=e["T"], k=e["k"][e["k"] < 0], iv_mid=e["iv_mid"][e["k"] < 0])], FAST)
    with pytest.raises(ValueError, match="quote_time"):
        build_market_from_vols([dict(expiry="2027-01-15", k=e["k"], iv_mid=e["iv_mid"])], FAST)


# ---------------------------------------------------------------- one-sided quotes
def test_one_sided_likelihood_is_censored():
    m = np.array([0.15, 0.2, 0.25, 0.3])
    ask = _lik(np.zeros(4), np.full(4, 0.22), np.full(4, np.nan), np.full(4, 0.002), np.zeros(4))
    bid = _lik(np.full(4, 0.22), np.full(4, np.inf), np.full(4, np.nan), np.full(4, 0.002), np.zeros(4))
    fa, fb = ask.terms(m)[0], bid.terms(m)[0]
    assert np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))
    assert fa[0] < 1e-12 and fa[1] < 1e-9 and fa[3] > fa[2] > 1                       # flat below the ask
    assert fb[2] < 1e-12 and fb[3] < 1e-12 and fb[0] > fb[1] > 1                       # flat above the bid


def test_one_sided_quotes_enter_from_prices_and_vols():
    e = synthetic_quotes(FAST, n_all=40)[2]
    b, a = e["iv_bid"].copy(), e["iv_ask"].copy()
    wing = np.arange(len(b)) < 6; b[wing] = np.nan                      # deep puts: ask only
    a[-3:] = np.nan                                                      # far calls: bid only
    cfg = FAST.with_(n_per_expiry=40)
    mk = build_market_from_vols([dict(T=e["T"], k=e["k"], iv_bid=b, iv_ask=a)], cfg)
    f = mk["full"][0]
    assert f["one_sided"].sum() == 9 and np.all(f["iv_bid"][:6] == 0) and np.all(np.isinf(f["iv_ask"][-3:]))
    assert np.isclose(mk["theta_atm"][0], np.interp(0, e["k"], e["iv_mid"] ** 2 * e["T"]), rtol=2e-3)
    off = build_market_from_vols([dict(T=e["T"], k=e["k"], iv_bid=b, iv_ask=a)], cfg.with_(one_sided=False))
    assert off["full"][0]["one_sided"].sum() == 0 and len(off["full"][0]["k"]) == len(f["k"]) - 9
    # prices: an ask-only put far out of the money is kept
    F, D, T = 7000.0, 0.98, 0.5
    expiry = dt.datetime(2027, 5, 19, 9, 30); quote_time = expiry - dt.timedelta(days=0.5 * 365)
    th = 0.2 ** 2 * T; wf = lambda k: ssvi_w(k, th, psi_law(th, 1.2, 0.45), -0.7)
    rows = []
    for K in np.arange(4000.0, 8400.0, 25.0):
        k = np.log(K / F); c = D * F * call(k, wf(k)); p = c - D * (F - K)
        for cp, price in (("C", c), ("P", p)):
            bid = 0.0 if (cp == "P" and K < 4500) else price * 0.99
            rows.append(dict(root="SPX", ymd="270519", cp=cp, K=K, bid=bid, ask=price * 1.01 + 0.05))
    mk = build_market_from_rows(rows, 7050.0, quote_time,
                                Config(expiries=(("SPX", "270519"),), n_per_expiry=25, quote_x_lo=-6.0))
    f = mk["full"][0]
    assert f["one_sided"].sum() == np.sum(f["K"] < 4500) > 0 and np.all(f["iv_bid"][f["K"] < 4500] == 0)
