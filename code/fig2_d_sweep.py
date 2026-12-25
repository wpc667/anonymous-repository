# -*- coding: utf-8 -*-
"""fig2_d_sweep.py — Fig 2：保真上限 D 对 ΔAUC 与显著性的双轴图。

数据（只读）：`results/v2_d_sweep_summary.csv`（五档 D，每档 25 配对单元）
左轴：ΔAUC（vs 同折先验）；右轴：-log10(p)，配对 t 检验。
输出：fig2_d_sweep_{single,double}.{pdf,png}，300 dpi。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(OUT, exist_ok=True)

S = pd.read_csv(os.path.join(ROOT, "results", "v2_d_sweep_summary.csv"))
S["cap"] = S.setting.str.extract(r"D<=([\d.]+)").astype(float)
S = S.sort_values("cap").reset_index(drop=True)
caps, dauc, p = S.cap.values, S.mean_dAUC.values, S.p_ttest_AUC.values
nlp = -np.log10(p)
A05, A01 = -np.log10(0.05), -np.log10(0.05 / 5)
i06 = int(np.argmin(np.abs(caps - 0.60)))
YMAX = 2.6


def draw(ax, fs, ms):
    ax2 = ax.twinx()
    ax2.set_ylim(0, YMAX)
    ax2.axhspan(A01, YMAX, color="#dcefd8", zorder=0)
    ax2.text(caps[0] - 0.05, A01 + 0.04, "survives Bonferroni ($p<0.01$)", fontsize=fs - 2,
             color="#2e6b2e", va="bottom", ha="left", zorder=8)
    cols = ["#e8a33d" if (A05 < v < A01) else "0.62" for v in nlp]
    ax2.bar(caps, nlp, width=0.075, color=cols, alpha=0.85, zorder=2)
    ax2.axhline(A05, ls="--", lw=1.0, color="0.4", zorder=3)
    ax2.axhline(A01, ls=":", lw=1.0, color="0.4", zorder=3)
    ax2.text(caps[-1] + 0.03, A05, "$p=0.05$", fontsize=fs - 2, color="0.35", va="center")
    ax2.text(caps[-1] + 0.03, A01, "$p=0.01$", fontsize=fs - 2, color="0.35", va="center")

    ax.axhline(0, color="0.6", lw=0.8, zorder=3)
    ax.plot(caps, dauc, "o-", color="#1f4e79", lw=2.0, ms=ms, zorder=6,
            label=r"$\Delta$AUC vs prior (left)")
    ax.plot([caps[i06]], [dauc[i06]], "o", ms=ms + 5, mfc="none", mec="#c0392b", mew=1.7, zorder=7)
    ax.annotate("p=%.3f (uncorrected)" % p[i06], xy=(caps[i06], dauc[i06]), xytext=(12, -16),
                textcoords="offset points", fontsize=fs - 1.4, color="#c0392b",
                ha="left", va="center", fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xlabel("Fidelity cap  D", fontsize=fs)
    ax.set_ylabel(r"$\Delta$AUC vs same-fold prior", fontsize=fs)
    ax2.set_ylabel(r"$-\log_{10}\,p$  (paired $t$)", fontsize=fs)
    ax.set_xticks(caps)
    ax.set_xticklabels(["%.1f" % c for c in caps], fontsize=fs - 0.5)
    ax.set_xlim(caps.min() - 0.12, caps.max() + 0.30)
    ax.set_ylim(min(dauc.min(), 0) - 0.004, dauc.max() + 0.005)
    ax.tick_params(labelsize=fs - 0.5)
    ax2.tick_params(labelsize=fs - 0.5)

    h, l = ax.get_legend_handles_labels()
    h += [Patch(fc="#e8a33d", alpha=0.85), Patch(fc="0.62", alpha=0.85)]
    l += [r"$-\log_{10}p$: only uncorrected", r"$-\log_{10}p$: not significant"]
    ax.legend(h, l, loc="upper left", frameon=True, framealpha=0.9, edgecolor="none",
              fontsize=fs - 2, ncol=1, borderpad=0.3)


for name, (w, h, fs, ms) in {"single": (3.5, 2.9, 7.2, 4.2), "double": (7.0, 3.8, 9.2, 5.6)}.items():
    fig, ax = plt.subplots(figsize=(w, h))
    draw(ax, fs, ms)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fp = os.path.join(OUT, "fig2_d_sweep_%s.%s" % (name, ext))
        fig.savefig(fp, dpi=300, bbox_inches="tight")
        print("saved", fp, os.path.getsize(fp))
    plt.close(fig)

print(S[["cap", "mean_dAUC", "p_ttest_AUC"]].round(4).to_string(index=False))
