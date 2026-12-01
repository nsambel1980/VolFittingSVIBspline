"""Checks on a fitted surface: bid-ask coverage (vol and price), errors in half-spreads, arbitrage, error bars."""
import numpy as np

from .arbitrage import report


def quote_score(mk, surf):
    """Every quote in range (not only the fitted ones), per expiry and in total.

    inside        share of quotes whose model vol lies in [bid, ask] (ask-only: below the ask; bid-only: above
                  the bid); the same as in price, since price is monotone in vol
    rms_vol_h     RMS (model - mid vol) / vol half-width over two-sided quotes
    price_rms_h   RMS price error in price half-spreads: two-sided (c - mid) / h; ask-only max(c - ask, 0) / h;
                  bid-only max(bid - c, 0) / h (the VolLab comparison's metric)
    band_misses   two-sided quotes outside [bid, ask]; ask_breaches / bid_breaches for one-sided quotes
    """
    per, tot = [], dict(rows=0, inside=0, band_misses=0, ask_breaches=0, bid_breaches=0)
    e_all, ev_all = [], []
    for s in range(surf.nT):
        f = mk["full"][s]; k = f["k"]
        iv = surf.iv_slice(s, k); c = surf.c_slice(s, k)
        two = ~f["one_sided"]; ask_only = f["one_sided"] & np.isfinite(f["c_ask"]); bid_only = ~np.isfinite(f["c_ask"])
        lo = np.nan_to_num(f["iv_bid"], nan=0.0); hi = np.where(np.isnan(f["iv_ask"]), np.inf, f["iv_ask"])
        ins = (iv >= lo - 1e-12) & (iv <= hi + 1e-12)
        hv = 0.5 * (hi - lo)
        ev = np.where(two, (iv - np.nan_to_num(f["iv_mid"])) / np.where(two, hv, 1.0), 0.0)[two]
        h = f["h"]
        e = np.where(two, (c - np.nan_to_num(f["c_mid"])) / h,
                     np.where(ask_only, np.maximum(c - f["c_ask"], 0) / h, np.maximum(f["c_bid"] - c, 0) / h))
        row = dict(label=mk["info"][s]["label"], T=float(mk["T"][s]), rows=int(len(k)), inside=float(ins.mean()),
                   rms_vol_h=float(np.sqrt(np.mean(ev ** 2))) if len(ev) else None,
                   price_rms_h=float(np.sqrt(np.mean(e ** 2))),
                   band_misses=int(np.sum(two & ~ins)), ask_breaches=int(np.sum(ask_only & ~ins)),
                   bid_breaches=int(np.sum(bid_only & ~ins)))
        per.append(row); e_all.append(e); ev_all.append(ev)
        tot["rows"] += row["rows"]; tot["inside"] += int(ins.sum())
        for key in ("band_misses", "ask_breaches", "bid_breaches"):
            tot[key] += row[key]
    tot["inside"] = tot["inside"] / max(tot["rows"], 1)
    tot["price_rms_h"] = float(np.sqrt(np.mean(np.concatenate(e_all) ** 2)))
    tot["rms_vol_h"] = float(np.sqrt(np.mean(np.concatenate(ev_all) ** 2)))
    return tot, per


def slice_report(surf):
    """Per expiry: family, ATF vol, skew and curvature, wing slopes (Lee <= 2), smallest Durrleman g."""
    out = []
    for i, (c, p) in enumerate(zip(surf.curves, surf.p)):
        r = report(c, p, surf.jp.sl[i].zc)
        sig0, s2, c2, Cp, Cm, g = c.split(p)
        out.append(dict(family=c.family, sigma0=float(sig0), s2=float(s2), c2=float(c2), C_put=float(Cm),
                        C_call=float(Cp), **r))
    return out


def error_bars(surf, x=(-3.0, -1.0, 0.0, 1.0)):
    """Posterior sd of the implied vol (vol points) at a few ATM standard deviations, per expiry."""
    if surf.cov is None:
        return None
    out = []
    for i in range(surf.nT):
        k = np.array(x) * np.sqrt(surf.theta[i])
        out.append([float(v) for v in 100 * surf.iv_error(i, k)])
    return dict(x=list(x), volpts=out)


ARB_TOL = dict(min_butterfly=-1e-9, min_calendar=-1e-9)     # normalized prices: rounding level


def summary(mk, surf):
    tot, per = quote_score(mk, surf)
    arb = surf.check()
    sl = slice_report(surf)
    ok = arb["min_butterfly"] >= ARB_TOL["min_butterfly"] and arb["min_calendar"] >= ARB_TOL["min_calendar"] \
        and all(s["min_g"] >= -1e-9 and s["lee_put"] <= 2 and s["lee_call"] <= 2 for s in sl)
    return dict(**tot, by_expiry=per, arbitrage=arb, arbitrage_free=bool(ok), slices=sl, error_bars=error_bars(surf))
