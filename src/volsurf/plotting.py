"""Figures: fit against bid-ask (one panel per expiry), the smiles, and the implied-vol surface in 3D."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = LinearSegmentedColormap.from_list("seq", ["#dce9f8", "#8fb8ea", "#2a78d6", "#14457f", "#0a2546"])
STYLE = {"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": GRID,
         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
         "axes.titlesize": 10.5, "axes.titlecolor": INK, "legend.frameon": False, "legend.labelcolor": INK,
         "lines.linewidth": 1.8}


def _label(q):
    return f"{q['label']} ({q['T']:.2f}y)"


def fit_vs_bidask(mk, surf, out, title, ylim=0.9):
    """Model minus mid vol against the bid-ask band, for every quoted strike, one panel per expiry, with the
    posterior +-2 sd band of the model when the surface carries a covariance."""
    plt.rcParams.update(STYLE)
    nT = mk["nT"]
    fig, axs = plt.subplots(nT, 1, figsize=(8.2, 2.2 * nT + 0.9), sharex=True)
    for s, ax in enumerate(np.atleast_1d(axs)):
        f = mk["full"][s]; iv = surf.iv_slice(s, f["k"])
        one = f.get("one_sided", np.zeros(len(f["k"]), bool))
        mid = np.where(np.isfinite(f["iv_mid"]), f["iv_mid"], np.where(np.isfinite(f["iv_ask"]), f["iv_ask"], f["iv_bid"]))
        lo_q = np.nan_to_num(f["iv_bid"], nan=0.0); hi_q = np.where(np.isnan(f["iv_ask"]), np.inf, f["iv_ask"])
        ins = np.mean((iv >= lo_q - 1e-12) & (iv <= hi_q + 1e-12))
        lo = np.clip(100 * (f["iv_bid"] - mid), -5, 5); hi = np.clip(100 * (f["iv_ask"] - mid), -5, 5)
        two = ~one
        ax.fill_between(f["x"], np.where(two, lo, np.nan), np.where(two, hi, np.nan), color="#cfcec9", lw=0,
                        zorder=2, label="bid–ask range")
        if one.any():
            ax.scatter(f["x"][one], np.zeros(one.sum()), marker="v", s=14, color=INK2, zorder=3,
                       label="one-sided quote (ask ▼ / bid ▲)")
            bo = one & np.isfinite(f["iv_bid"]) & (f["iv_bid"] > 0)
            ax.scatter(f["x"][bo], np.zeros(bo.sum()), marker="^", s=14, color=INK2, zorder=3)
        ax.axhline(0, color=INK2, lw=0.6, zorder=3)
        if surf.cov is not None:
            e = surf.iv_error(s, f["k"])
            ax.fill_between(f["x"], 100 * (iv - 2 * e - mid), 100 * (iv + 2 * e - mid), color=BLUE, alpha=0.18,
                            lw=0, zorder=4, label="model ± 2 sd (posterior)")
        ax.plot(f["x"], 100 * (iv - mid), color=BLUE, zorder=6, label="fitted surface")
        c, p = surf.curves[s], surf.p[s]
        ax.set_ylim(-ylim, ylim); ax.set_ylabel("vol − mid (pts)")
        ax.set_title(f"{_label(mk['info'][s])}  {c.family}  ATF {100 * p[0]:.2f}%  s₂ {p[1]:+.3f}  c₂ {p[2]:.3f}  "
                     f"inside bid–ask {100 * ins:.1f}%", loc="left")
    np.atleast_1d(axs)[-1].set_xlabel("k / √θ  (ATM std devs)")
    h, lab = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, 0.987))
    fig.suptitle(title, x=0.02, ha="left", fontsize=12.5, color=INK, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.972), h_pad=0.7); fig.savefig(out, dpi=150); plt.close(fig)


def smiles(mk, surf, out, title, x=(-6.0, 3.0)):
    """Every fitted smile in ATM standard deviations, with the quotes' mid vols."""
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    cols = SEQ(np.linspace(0.25, 1.0, surf.nT))
    for s in range(surf.nT):
        sd = np.sqrt(surf.theta[s]); xs = np.linspace(x[0], x[1], 400)
        ax.plot(xs, 100 * surf.iv_slice(s, xs * sd), color=cols[s], lw=1.5, label=mk["info"][s]["label"])
        f = mk["full"][s]; m = np.isfinite(f["iv_mid"]) & (f["x"] >= x[0]) & (f["x"] <= x[1])
        ax.scatter(f["x"][m], 100 * f["iv_mid"][m], s=4, color=cols[s], alpha=0.6, lw=0)
    ax.set_xlabel("k / √θ  (ATM std devs)"); ax.set_ylabel("implied vol (%)")
    ax.legend(fontsize=8.5, ncol=2); ax.set_title(title, loc="left")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def surface_3d(surf, out, title, x=(-3.5, 2.0)):
    """The complete implied-vol surface (between and around the expiries) in ATM standard deviations of the last
    expiry scaled to each maturity."""
    plt.rcParams.update(STYLE)
    Ts = np.exp(np.linspace(np.log(surf.T[0] * 0.5), np.log(surf.T[-1]), 40))
    xs = np.linspace(x[0], x[1], 90)
    rate = surf.theta[-1] / surf.T[-1]
    Z = np.array([100 * surf.iv(xs * np.sqrt(rate * t), t) for t in Ts])
    fig = plt.figure(figsize=(8.2, 6.3))
    ax = fig.add_subplot(1, 1, 1, projection="3d", computed_zorder=False)
    X, Y = np.meshgrid(xs, np.log(Ts))
    ax.plot_surface(X, Y, Z, cmap=SEQ, rstride=1, cstride=1, linewidth=0.12, edgecolor=(1, 1, 1, 0.3))
    names = {0.05: "3W", 0.1: "5W", 0.25: "3M", 0.5: "6M", 1: "1Y", 2: "2Y"}
    ticks = [t for t in names if Ts[0] * 0.98 <= t <= Ts[-1] * 1.02]
    ax.set_yticks(np.log(ticks)); ax.set_yticklabels([names[t] for t in ticks])
    ax.set_xlabel("k / (σ√T)  (ATM std devs)", labelpad=8); ax.set_ylabel("maturity", labelpad=6)
    ax.set_zlabel("implied vol (%)", labelpad=4); ax.view_init(elev=26, azim=-60)
    ax.set_box_aspect((1.55, 1.25, 0.85), zoom=1.05)
    fig.suptitle(title, x=0.03, ha="left", fontsize=13, color=INK, y=0.98)
    fig.subplots_adjust(left=0.02, right=0.93, top=0.95, bottom=0.02)
    fig.savefig(out, dpi=150); plt.close(fig)
