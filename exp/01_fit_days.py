"""Fit every chain in DATA_DIR with the SPX study configuration.

Writes results/days/<YYYYMMDD>/{parameters,summary,config}.json, fit_vs_bidask.png, smiles.png and
surface_3d.png, plus results/days/summary.md across days.
"""
from _common import chains, day_of, out_dir, markdown_table
from volsurf import run_day, save_day
from volsurf.config import SPX_STUDY
from volsurf.plotting import fit_vs_bidask, smiles, surface_3d

cfg = SPX_STUDY
rows = []
for path in chains():
    day = day_of(path); print(f"{day}:")
    res = run_day(path, cfg)
    out = save_day(res, cfg, out_dir("days", day))
    mk, surf, c, rec = res["mk"], res["surface"], res["checks"], res["record"]
    name = f"SPX {mk['quote_time']}"
    fit_vs_bidask(mk, surf, out / "fit_vs_bidask.png", f"{name}: fit relative to mid vol")
    smiles(mk, surf, out / "smiles.png", f"{name}: fitted smiles and mid vols")
    surface_3d(surf, out / "surface_3d.png", f"{name}: implied volatility")
    eb = c["error_bars"]["volpts"]
    rows.append([day, c["rows"], " ".join(rec["families"]), f"{rec['lam']:g}", f"{rec['free_energy']:.1f}",
                 f"{100 * c['inside']:.2f}%", f"{c['price_rms_h']:.2f}", c["band_misses"], c["ask_breaches"],
                 "yes" if c["arbitrage_free"] else "no", f"{max(r[2] for r in eb):.3f}", f"{res['minutes']:.1f}"])
(out_dir("days") / "summary.md").write_text(markdown_table(rows, [
    "day", "quotes", "families (by expiry)", "term-structure scale", "free energy", "inside bid-ask",
    "price RMS (half-spreads)", "band misses", "ask breaches", "arbitrage-free", "max ATF error bar (vol pts)",
    "minutes"]))
print(open(out_dir("days") / "summary.md").read())
