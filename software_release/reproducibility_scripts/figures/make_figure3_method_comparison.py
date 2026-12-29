#!/usr/bin/env python3
"""Figure 3: method comparison across both evaluation regimes.

  a  overall 89-term macro AP for BLASTP, HHsearch, ESM2, ESMFold and OpenFold
  b  ViPRA class macro AP, close-relative-excluded against family-partitioned
  c  ViPRA gain over the better homology method, per class

Usage: make_figure3_method_comparison.py [after|before]
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RELEASE_ROOT = Path(__file__).resolve().parents[3]
SRC = RELEASE_ROOT / "data_release/figure_source_data/per_term_ap.tsv"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import CATEGORY_COLORS, CATEGORY_ORDER  # noqa: E402
import matplotlib.figure as mfig
import figure_style as tfs
SAVE = getattr(tfs, "_original_savefig", mfig.Figure.savefig)

ARGS = sys.argv[1:]
CONV = ARGS[0] if ARGS else "after"
SHORT = {"1. Virion structure": "Virion structure", "2. Entry & trafficking": "Entry & trafficking",
         "3. Assembly & release": "Assembly & release", "4. Genome replication & viral enzymes": "Genome replication",
         "5. Transcription & gene regulation": "Transcription & gene regulation",
         "6. Membrane association & subcellular localization": "Membrane & localization",
         "7. Host subversion & immune antagonism": "Host subversion", "8. Molecular binding": "Molecular binding"}
REG = {"similarity": "close-relative-excluded", "family": "family-partitioned"}
LIGHT, DARK = "#bcd7e9", "#2c6e9e"

pt = pd.read_csv(SRC, sep="\t")
pt = pt[pt.convention.eq(CONV)]
assert pt.groupby(["scenario", "method"]).go_term.nunique().eq(89).all()
ov = pt.groupby(["scenario", "method"]).ap.mean().unstack("scenario")
cl = pt[pt.category.isin(CATEGORY_ORDER)].groupby(["scenario", "method", "category"]).ap.mean()
assert cl.groupby(["scenario", "method"]).size().eq(8).all()
vip = {s: cl.loc[(s, "OpenFold")] for s in REG}
gain = {s: vip[s] - np.maximum(cl.loc[(s, "BLASTP")], cl.loc[(s, "HHsearch")]) for s in REG}
print("overall:\n", ov.round(4).to_string())
for s in REG:
    print(f"\n{s} ViPRA class AP / gain:\n", pd.DataFrame({"ap": vip[s], "gain": gain[s]}).round(4).to_string())

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555555", "xtick.color": "#444444",
                     "ytick.color": "#444444"})
fig = plt.figure(figsize=(9.6, 12.2))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.45, 1.15], hspace=0.42, left=0.24, right=0.97, top=0.95, bottom=0.05)

# a
ax = fig.add_subplot(gs[0])
methods = ["BLASTP", "HHsearch", "ESM2", "ESMFold", "OpenFold"]
x = np.arange(len(methods)); w = 0.36
for off, s, col in [(-w / 2, "similarity", LIGHT), (w / 2, "family", DARK)]:
    v = ov.loc[methods, s].to_numpy()
    ax.bar(x + off, v, w * 0.95, color=col, label=REG[s], zorder=2)
    for xi, vi in zip(x + off, v):
        ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=9, color="#444444")
ax.set_xticks(x, methods); ax.set_ylabel("Macro average precision"); ax.set_ylim(0, 0.9)
ax.grid(axis="y", color="#dddddd", zorder=0)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.02), handlelength=2.2)

# b
ax = fig.add_subplot(gs[1])
for c in CATEGORY_ORDER:
    ax.plot([0, 1], [vip["similarity"][c], vip["family"][c]], "-", color=CATEGORY_COLORS[c], lw=2.4, zorder=2)
    ax.plot([0, 1], [vip["similarity"][c], vip["family"][c]], "o", mfc="white", mec=CATEGORY_COLORS[c], mew=2, ms=7, zorder=3)
order = sorted(CATEGORY_ORDER, key=lambda c: -vip["family"][c])
ys = [vip["family"][c] for c in order]; gap = 0.034
         # spread end labels so none overlap
lab = list(ys)
for i in range(1, len(lab)):
    lab[i] = min(lab[i], lab[i - 1] - gap)
for c, y in zip(order, lab):
    ax.text(1.05, y, SHORT[c], color=CATEGORY_COLORS[c], va="center", fontsize=10.5)
ax.set_xlim(-0.08, 2.1); ax.set_xticks([0, 1], [REG["similarity"], REG["family"]])
ax.set_ylabel("Class macro average precision"); ax.grid(axis="y", color="#dddddd", zorder=0)
lo = min(min(lab), min(ys)) - 0.04
ax.set_ylim(lo, max(vip["similarity"]) + 0.04)

# c
ax = fig.add_subplot(gs[2])
yy = np.arange(len(order))[::-1]
for y, c in zip(yy, order):
    a, b = gain["similarity"][c], gain["family"][c]
    ax.plot([a, b], [y, y], color="#bbbbbb", lw=2, zorder=1)
    ax.scatter([a], [y], color=LIGHT, s=45, zorder=2, label=REG["similarity"] if y == yy[0] else None)
    ax.scatter([b], [y], color=DARK, s=45, zorder=3, label=REG["family"] if y == yy[0] else None)
ax.axvline(0, color="#888888", lw=1.2, zorder=0)
ax.set_yticks(yy, [SHORT[c] for c in order])
for t, c in zip(ax.get_yticklabels(), order):
    t.set_color(CATEGORY_COLORS[c])
ax.set_xlabel("Gain in macro AP over better homology method"); ax.grid(axis="x", color="#dddddd", zorder=0)

for a_, l_ in zip(fig.axes, "abc"):
    a_.text(-0.03, 1.04 if l_ != "a" else 1.13, l_, transform=a_.transAxes, fontsize=15, fontweight="bold", ha="right")
out = RELEASE_ROOT / "outputs/figures" / f"figure3_method_comparison{'' if CONV == 'after' else '_before'}.png"
out.parent.mkdir(parents=True, exist_ok=True)
SAVE(fig, out, dpi=300, bbox_inches="tight")
print("saved", out)
