"""Command line.

  python -m volsurf fit CHAIN.json --out DIR [--spx-study] [--no-plots]
  python -m volsurf fit-vols VOLS.csv --out DIR [--quote-time 2026-11-19T15:22] [--no-plots]

The CSV for fit-vols has one row per strike: expiry (YYYY-MM-DD, needs --quote-time) or T (years);
strike + forward, or k = ln(K/F); iv_bid + iv_ask, or iv_mid [+ half_spread]; vols as decimals.
"""
import argparse
import datetime as dt
from .config import Config
from .market import build_market_from_vols, load_vol_csv
from .pipeline import run_day, save_day


def main(argv=None):
    p = argparse.ArgumentParser(prog="volsurf")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit one Cboe option chain (prices)")
    f.add_argument("chain")
    f.add_argument("--spx-study", action="store_true", help="the published SPX setup: nine monthly expiries")
    v = sub.add_parser("fit-vols", help="fit implied vols from a CSV")
    v.add_argument("csv")
    v.add_argument("--quote-time", help="ISO time of the quotes; needed when the CSV gives expiry dates")
    for q in (f, v):
        q.add_argument("--out", required=True)
        q.add_argument("--no-refine", action="store_true", help="skip the per-expiry family refinement")
        q.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)
    from .config import SPX_STUDY
    cfg = SPX_STUDY if getattr(a, "spx_study", False) else Config()
    if a.no_refine:
        cfg = cfg.with_(refine_families=False)
    if a.cmd == "fit":
        source = a.chain
    else:
        qt = dt.datetime.fromisoformat(a.quote_time) if a.quote_time else None
        source = build_market_from_vols(load_vol_csv(a.csv), cfg, quote_time=qt)
    res = run_day(source, cfg)
    out = save_day(res, cfg, a.out)
    if not a.no_plots:
        from .plotting import fit_vs_bidask, smiles, surface_3d
        name = str(res["mk"]["quote_time"] or a.csv)
        fit_vs_bidask(res["mk"], res["surface"], out / "fit_vs_bidask.png", f"{name}: fit relative to mid vol")
        smiles(res["mk"], res["surface"], out / "smiles.png", f"{name}: fitted smiles and mid vols")
        surface_3d(res["surface"], out / "surface_3d.png", f"{name}: implied volatility")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
