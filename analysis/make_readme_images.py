"""
Draws the README illustrations (docs/images/*.png). Every number comes from the files in results/.

Usage:  python analysis/make_readme_images.py --results results --out docs/images
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COL = {"RF": "#d9825f", "LSTM": "#5b8db8", "Transformer": "#4f7f55"}     # same colours as the paper figures
NAME = {"RF": "Random Forest", "LSTM": "LSTM", "Transformer": "Transformer"}
ORDER = ["RF", "LSTM", "Transformer"]
INK, MUTED, GRID, NAVY, UP, DOWN = "#1f2933", "#5f6b76", "#e3e7eb", "#14213d", "#2e7d4f", "#b8433a"
plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "savefig.facecolor": "white"})


def canvas(w, h, bg="white", x0=0):
    """Blank figure with a coordinate system in units of 1/10 inch."""
    fig = plt.figure(figsize=(w, h), facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(x0, x0 + w * 10); ax.set_ylim(0, h * 10); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc, ec="none", r=1.2, lw=1.5):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, a, b, color=MUTED, lw=2):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=16, shrinkA=0, shrinkB=0))


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=160, facecolor=fig.get_facecolor()); plt.close(fig)


def banner(cum, out):
    fig, ax = canvas(12, 4.6, NAVY)
    y = np.log(cum["Transformer | Before cost"].values); x = np.linspace(0, 120, len(y)); y = 1 + 13 * (y - y.min()) / np.ptp(y)
    ax.fill_between(x, 0, y, color="white", alpha=.06, lw=0, zorder=0); ax.plot(x, y, color="white", alpha=.22, lw=1.5, zorder=0)
    ax.text(6, 37.5, "Can a machine pick tomorrow's winners?", color="white", fontsize=27, weight="bold", va="center")
    ax.text(6, 31.5, "Three models, 50 Thai blue chips, seven unseen years (2019-2025). What the best model made of 1 THB:",
            color="#c9d3e0", fontsize=12.5, va="center")
    last = cum.iloc[-1]
    cards = [("No trading costs", f"{last['Transformer | Before cost']:.1f} THB", "#8fd3a5"),
             ("Paying 0.20% a day", f"{last['Transformer | 0.20%/day']:.2f} THB", "#f3cf7a"),
             ("Paying 0.80% a day", f"{last['Transformer | 0.80%/day']:.5f} THB", "#f0a097")]
    for i, (lab, val, c) in enumerate(cards):
        x0 = 6 + i * 37
        box(ax, x0, 7, 34, 19, "#22335a")
        ax.text(x0 + 17, 21.3, lab, color="#c9d3e0", fontsize=13, ha="center", va="center")
        ax.text(x0 + 17, 14, val, color=c, fontsize=26, weight="bold", ha="center", va="center")
    save(fig, out, "banner.png")


def trading_day(out):
    fig, ax = canvas(12, 4.7)
    ax.text(4, 43.5, "One trading day, start to finish", fontsize=18, weight="bold", va="center")
    steps = [("BEFORE THE OPEN", "Score", "The model gives each stock\na probability of beating the\nday's median return.\nIt sees past days only.", "#eef2f8"),
             ("BEFORE THE OPEN", "Rank", "All ~50 stocks are sorted\nfrom most to least\npromising.", "#eef2f8"),
             ("AT THE OPEN", "Trade", None, "#fbf5e6"),
             ("AT THE CLOSE", "Exit", "Close all 10 positions.\nNothing is held overnight.\nTomorrow, start again.", "#f1f1f1")]
    for i, (when, title, body, c) in enumerate(steps):
        x = 4 + i * 28.7
        box(ax, x, 5, 25.5, 33, c)
        ax.text(x + 2.5, 34, when, fontsize=9.5, color=MUTED, weight="bold", va="center")
        ax.text(x + 2.5, 29, f"{i + 1}. {title}", fontsize=17, weight="bold", va="center")
        if body: ax.text(x + 2.5, 24.5, body, fontsize=11, va="top", linespacing=1.5)
        if i < 3: arrow(ax, (x + 25.7, 21.5), (x + 28.5, 21.5))
    x = 4 + 2 * 28.7 + 2.5
    box(ax, x, 16.5, 20.5, 8.5, UP); ax.text(x + 10.2, 20.7, "▲ BUY the top 5", color="white", fontsize=10.5, weight="bold", ha="center", va="center")
    box(ax, x, 7, 20.5, 8.5, DOWN); ax.text(x + 10.2, 11.2, "▼ SHORT the bottom 5", color="white", fontsize=10.5, weight="bold", ha="center", va="center")
    save(fig, out, "trading_day.png")


def features(out):
    fig, ax = canvas(12, 4.9, x0=-6)
    ax.text(-2, 45.5, "Each past day becomes three numbers", fontsize=18, weight="bold", va="center")
    ax.text(-2, 41.5, "Illustrative prices", fontsize=11, color=MUTED, va="center")
    pts = {"Yesterday\nopen": (14, 15), "Yesterday\nclose": (46, 22), "Today\nopen": (62, 28), "Today\nclose": (94, 19)}
    xy = list(pts.values())
    for x0, lab in ((8, "Day 1"), (56, "Day 2")): box(ax, x0, 9.5, 44, 29, "#f5f7fa"); ax.text(x0 + 2, 36, lab, fontsize=11, color=MUTED, weight="bold", va="center")
    ax.plot([p[0] for p in xy[:2]], [p[1] for p in xy[:2]], color=INK, lw=2.5); ax.plot([p[0] for p in xy[2:]], [p[1] for p in xy[2:]], color=INK, lw=2.5)
    ax.plot([46, 62], [22, 28], color=INK, lw=2, ls=":")
    for (lab, (x, y)), n in zip(pts.items(), ("open", "close", "open", "close")):
        ax.plot(x, y, "o", ms=11, color=INK, mec="white", mew=2); ax.text(x, y - 3.4, n, ha="center", va="center", fontsize=11, color=MUTED)
    ax.text(54, 31.5, "OR: overnight\nclose → next open", ha="center", va="center", fontsize=11.5, weight="bold", bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=.4"))
    ax.text(84, 29.5, "IR: intraday\nopen → close", ha="center", va="center", fontsize=11.5, weight="bold", bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=.4"))
    ax.annotate("", xy=(94, 6.5), xytext=(46, 6.5), arrowprops=dict(arrowstyle="|-|,widthA=.4,widthB=.4", color=INK, lw=1.6))
    ax.text(70, 3.3, "CR: close → next close", ha="center", va="center", fontsize=11.5, weight="bold")
    ax.plot([46, 46], [7, 17], color=MUTED, lw=1, ls=":"); ax.plot([94, 94], [7, 14], color=MUTED, lw=1, ls=":")
    save(fig, out, "features.png")


def contestants(cfg, out):
    fig, ax = canvas(12, 4.4)
    ax.text(4, 40.5, "Meet the contestants", fontsize=18, weight="bold", va="center")
    text = {"RF": "A committee of 700 decision\ntrees that vote. No sense of\ntime: every past day is just\nanother column.",
            "LSTM": "A neural network that reads\nthe past day by day and\ndecides what to remember\nand what to forget.",
            "Transformer": "A neural network that looks at\nall past days at once and\nlearns which ones deserve\nattention."}
    for i, m in enumerate(ORDER):
        x = 4 + i * 38; lag = int(cfg.loc[m, "N_lag"])
        box(ax, x, 3, 36, 33.5, "#f7f8fa"); box(ax, x, 27.5, 36, 9, COL[m])
        ax.text(x + 3, 32, NAME[m], color="white" if m != "RF" else INK, fontsize=16, weight="bold", va="center")
        ax.text(x + 3, 25, text[m], fontsize=11.5, va="top", linespacing=1.5)
        ax.text(x + 3, 9.6, f"Looks back {lag} trading days", fontsize=11.5, weight="bold", va="center")
        ax.barh(6.2, 30, height=1.5, left=x + 3, color=GRID); ax.barh(6.2, 30 * lag / 120, height=1.5, left=x + 3, color=COL[m])
    save(fig, out, "contestants.png")


def coin_flip(res, out):
    d = pd.read_csv(f"{res}/tables/table10_pick_and_classification_accuracy.csv").set_index("Model")
    fig, ax = plt.subplots(figsize=(12, 4.2)); fig.subplots_adjust(left=.13, right=.96, top=.74, bottom=.16)
    for i, m in enumerate(ORDER[::-1]):
        v = 100 * d.loc[m, "CombinedPickAcc"]
        ax.plot([50, v], [i, i], color=COL[m], lw=5, solid_capstyle="butt"); ax.plot(v, i, "o", ms=15, color=COL[m], mec="white", mew=2)
        ax.text(v + .18, i, f"{v:.1f}%", va="center", fontsize=14, weight="bold")
    ax.axvline(50, color=INK, lw=1.4); ax.text(50.06, 2.55, "coin flip", fontsize=11, color=MUTED, va="center")
    ax.set_yticks(range(3)); ax.set_yticklabels([NAME[m] for m in ORDER[::-1]], fontsize=13, color=INK); ax.set_ylim(-.6, 2.8); ax.set_xlim(49.8, 55.2)
    ax.set_xticks(range(50, 56)); ax.set_xticklabels([f"{t}%" for t in range(50, 56)]); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    fig.text(.033, .92, "Barely better than a coin flip", fontsize=18, weight="bold", va="center")
    fig.text(.033, .83, "Share of the 10 daily picks that landed on the right side of the median, 2019-2025. The axis starts near 50%.", fontsize=11.5, color=MUTED, va="center")
    save(fig, out, "coin_flip.png")


def cost_cliff(res, out):
    d = pd.read_csv(f"{res}/tables/table5_before_cost_by_seed.csv")
    c = np.linspace(0, .32, 100)
    fig, ax = plt.subplots(figsize=(12, 5.4)); fig.subplots_adjust(left=.07, right=.84, top=.79, bottom=.13)
    ax.axhspan(-3.2, 0, color=DOWN, alpha=.06, lw=0); ax.axhline(0, color=INK, lw=1.2)
    label_y = {"RF": -.42, "LSTM": .22, "Transformer": 0}
    for m in ORDER:
        g = d[d.Model == m]
        s = np.mean([np.sqrt(252) * (100 * a - c) / (100 * b) for a, b in zip(g.Mean, g.Std)], axis=0)     # mean over seeds of the per-seed Sharpe
        be = float(np.interp(0, -s, c))
        ax.plot(c, s, color=COL[m], lw=2.6); ax.plot(be, 0, "o", ms=10, color=COL[m], mec="white", mew=2, zorder=5)
        ax.text(.323, s[-1] + label_y[m], f"{NAME[m]}\nbreaks even at {be:.2f}%", va="center", fontsize=11, linespacing=1.3, clip_on=False)
    ax.axvline(.20, color=MUTED, lw=1.2, ls="--"); ax.text(.203, 2.75, "0.20% a day,\nthe cheaper cost scenario", fontsize=11, color=MUTED, va="center")
    ax.text(.004, -2.85, "losing money", fontsize=11.5, color=DOWN, weight="bold", va="center")
    ax.set_xlim(0, .32); ax.set_ylim(-3.2, 3.2); ax.set_xticks(np.arange(0, .31, .05)); ax.set_xticklabels([f"{t:.2f}%" for t in np.arange(0, .31, .05)])
    ax.set_xlabel("Trading cost per day"); ax.set_ylabel("Sharpe ratio"); ax.grid(color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    fig.text(.033, .94, "The cost cliff", fontsize=18, weight="bold", va="center")
    fig.text(.033, .87, "How fast the Sharpe ratio falls as trading gets more expensive, test years 2019-2025", fontsize=11.5, color=MUTED, va="center")
    save(fig, out, "cost_cliff.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="docs/images")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    wb = f"{a.results}/SET50_results_v4.xlsx"
    banner(pd.read_excel(wb, sheet_name="Cumulative_Return"), a.out)
    trading_day(a.out); features(a.out)
    contestants(pd.read_excel(wb, sheet_name="Config").set_index("Model"), a.out)
    coin_flip(a.results, a.out); cost_cliff(a.results, a.out)
    print("images written to", a.out)
