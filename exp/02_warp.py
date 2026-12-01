"""Strike warp and bump range by free energy: u = a asinh(z / a) with knots uniform in u over [z_lo, z_hi].

For every chain: a in (0.5, 0.75, 1.0, 1.5) on the day's quoted range, and a = 0.75 on a fixed SPX range
(-80, 13) that covers all three reference days. Families and the term-structure scale are chosen by evidence
as in the default fit (without the family refinement, to keep the study cheap).
Writes results/warp/warp.json and warp.md.
"""
from _common import chains, day_of, out_dir, dump, markdown_table
from volsurf import run_day
from volsurf.config import SPX_STUDY

cases = [dict(warp=a) for a in (0.5, 0.75, 1.0, 1.5)] + [dict(warp=0.75, z_range=(-80.0, 13.0))]
out, rows = {}, []
for path in chains():
    day = day_of(path); out[day] = []
    for case in cases:
        cfg = SPX_STUDY.with_(refine_families=False, **case)
        res = run_day(path, cfg, log=lambda *a: None)
        rec, c = res["record"], res["checks"]
        r = dict(case=case, free_energy=rec["free_energy"], families=rec["families"], lam=rec["lam"],
                 inside=c["inside"], z_range=rec["z_range"])
        out[day].append(r); print(day, case, f"F={r['free_energy']:.1f}", f"inside={100 * r['inside']:.2f}%")
        rows.append([day, case["warp"], "day's quotes" if "z_range" not in case else str(case["z_range"]),
                     f"{r['free_energy']:.1f}", f"{100 * r['inside']:.2f}%", " ".join(r["families"])])
dump(out, out_dir("warp") / "warp.json")
(out_dir("warp") / "warp.md").write_text(markdown_table(rows, ["day", "warp a", "bump range", "free energy",
                                                                "inside bid-ask", "families"]))
