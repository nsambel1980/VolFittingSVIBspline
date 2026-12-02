"""One day, end to end: market -> vol intervals -> per-expiry ladders -> joint fit -> surface -> checks."""
import json
import time
from pathlib import Path
import numpy as np

from .config import Config
from .market import build_market, build_market_from_vols
from .fit import fit_surface
from .diagnostics import summary


def run_day(source, cfg=Config(), log=print):
    """Fit one surface. `source`: a chain path, or a market dict from build_market / build_market_from_vols."""
    t0 = time.time()
    mk = source if isinstance(source, dict) else build_market(source, cfg)
    log(f"  {sum(len(f['k']) for f in mk['full'])} quotes on {mk['nT']} expiries")
    res = fit_surface(mk, cfg, log=log)
    res["mk"] = mk
    res["checks"] = summary(mk, res["surface"])
    res["minutes"] = (time.time() - t0) / 60
    c = res["checks"]
    log(f"  inside {100 * c['inside']:.2f}%  band misses {c['band_misses']}  price RMS {c['price_rms_h']:.2f}h  "
        f"arbitrage-free {c['arbitrage_free']}")
    return res


def fit_vols(expiries, cfg=Config(), quote_time=None, spot=None, **kw):
    """Fit from implied vols instead of prices: build_market_from_vols(expiries, ...) then run_day.
    `expiries`: one dict per expiry (see build_market_from_vols), or a CSV path read by load_vol_csv."""
    if isinstance(expiries, (str, Path)):
        from .market import load_vol_csv
        expiries = load_vol_csv(expiries)
    return run_day(build_market_from_vols(expiries, cfg, quote_time=quote_time, spot=spot), cfg, **kw)


def parameters(res):
    """The fitted parameters per expiry, as plain numbers."""
    mk, surf, rec = res["mk"], res["surface"], res["record"]
    rows = []
    for i, (c, p) in enumerate(zip(surf.curves, surf.p)):
        q = mk["info"][i]
        sig0, s2, c2, Cp, Cm, g = c.split(p)
        rows.append(dict(expiry=q["label"], T=float(mk["T"][i]),
                         forward=None if q.get("F") is None else float(q["F"]),
                         discount=None if q.get("D") is None else float(q["D"]),
                         family=c.family, sigma0=float(sig0), s2=float(s2), c2=float(c2), C_call=float(Cp),
                         C_put=float(Cm), bumps=[float(v) for v in g], bump_scale=rec["taus"][i]))
    return dict(quote_time=None if mk["quote_time"] is None else str(mk["quote_time"]), spot=mk["spot"],
                z_range=rec["z_range"], warp=rec["warp"], term_structure_scale=rec["lam"], expiries=rows)


def save_day(res, cfg, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rec = {k: v for k, v in res["record"].items()}
    json.dump(parameters(res), open(out / "parameters.json", "w"), indent=1)
    json.dump(dict(fit=rec, checks=res["checks"], minutes=res["minutes"]), open(out / "summary.json", "w"),
              indent=1, default=float)
    json.dump(cfg.to_dict(), open(out / "config.json", "w"), indent=1)
    return out
