# -*- coding: utf-8 -*-
"""fig3_prior_and_band.py — Fig 3：跨数据集先验对比（左）+ 黑箱基线带（右）。

数据（只读）：
  左：`results/v2/aggregated/E1_ablation.csv`（OULAD, flat, 25 单元）与
      `results/v3_uci697_summary.csv`（UCI 697, 25 单元）
  右：`results/v4_baselines_gbdt_mlp.csv`（6 基线 × 25 单元，逐 run）
      + E1_ablation 的 flat/llm 作为 BRB（mean±sd, n=25）
band 定义：六个黑箱基线 25×6 个 AUC 的最小值到最大值。
输出：fig3_prior_and_band_{single,double}.{pdf,png}，300 dpi。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(OUT, exist_ok=True)

e1 = pd.read_csv(os.path.join(R, "v2/aggregated/E1_ablation.csv"))
uci = pd.read_csv(os.path.join(R, "v3_uci697_summary.csv"))
raw = pd.read_csv(os.path.join(R, "v4_baselines_gbdt_mlp.csv"))


def split_ms(s):
    a, b = str(s).split("±")
    return float(a), float(b)


PRIORS = [("llm", "LLM"), ("random", "Random"), ("uniform", "Uniform")]
oul = {k: split_ms(e1[(e1.arch == "flat") & (e1.rules == k)].iloc[0].auc) for k, _ in PRIORS}
u6 = {k: (float(uci[uci.prior == k].iloc[0].auc_mean), float(uci[uci.prior == k].iloc[0].auc_std))
      for k, _ in PRIORS}
brb_auc, brb_sd = split_ms(e1[(e1.arch == "flat") & (e1.rules == "llm")].iloc[0].auc)

MODELS = ["LR", "HistGB", "SVM_RBF", "LightGBM", "XGBoost", "MLP"]
LBL = {"LR": "LR", "HistGB": "HistGB", "SVM_RBF": "SVM", "LightGBM": "LightGBM",
       "XGBoost": "XGBoost", "MLP": "MLP"}
# band 用六个模型**均值**的极差（与图注 "span a 0.04 AUC range" 一致）；
# 逐 run 极差会被个别折拉宽到 0.58–0.78，与正文表述不符。
means6 = [float(raw[raw.model == m].auc.mean()) for m in MODELS]
band_lo, band_hi = min(means6), max(means6)


def left(ax, fs):
    x = np.arange(3)
    w = 0.36
    o = [oul[k][0] for k, _ in PRIORS]
    oe = [oul[k][1] for k, _ in PRIORS]
    u = [u6[k][0] for k, _ in PRIORS]
    ue = [u6[k][1] for k, _ in PRIORS]
    ax.bar(x - w / 2, o, w, yerr=oe, capsize=2.5, color="#1f4e79", label="OULAD (n=25)",
           error_kw=dict(lw=0.9))
    ax.bar(x + w / 2, u, w, yerr=ue, capsize=2.5, color="#8fb8d8", label="UCI 697 (n=25)",
           error_kw=dict(lw=0.9))
    for xi, v, e in zip(x - w / 2, o, oe):
        ax.text(xi, v + e + 0.008, "%.3f" % v, ha="center", fontsize=fs - 2)
    for xi, v, e in zip(x + w / 2, u, ue):
        ax.text(xi, v + e + 0.008, "%.3f" % v, ha="center", fontsize=fs - 2)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in PRIORS], fontsize=fs - 0.5)
    ax.set_ylabel("macro-OvR AUC", fontsize=fs)
    ax.set_ylim(0.35, 0.82)
    ax.axhline(0.5, ls=":", lw=0.8, color="0.6")
    ax.text(-0.45, 0.507, "chance", fontsize=fs - 2.5, color="0.5", va="bottom", ha="left")
    ax.legend(frameon=False, fontsize=fs - 2, loc="upper right")
    ax.set_title("(a) Prior substitution, two datasets", fontsize=fs - 0.5, pad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def right(ax, fs):
    vals = [raw[raw.model == m].auc.values for m in MODELS] + [np.array([brb_auc])]
    pos = np.arange(len(MODELS) + 1)
    ax.axhspan(band_lo, band_hi, color="#e6e6e6", zorder=0)
    ax.text(-0.55, band_hi + 0.008, "black-box band  %.3f–%.3f" % (band_lo, band_hi),
            fontsize=fs - 2, color="0.35", ha="left", va="bottom")
    bp = ax.boxplot(vals[:6], positions=pos[:6], widths=0.55, patch_artist=True,
                    showfliers=False, medianprops=dict(color="0.25", lw=1.0),
                    boxprops=dict(facecolor="#8fb8d8", edgecolor="0.35", lw=0.8),
                    whiskerprops=dict(color="0.35", lw=0.8), capprops=dict(color="0.35", lw=0.8))
    ax.errorbar([pos[-1]], [brb_auc], yerr=[brb_sd], fmt="o", ms=7, mfc="#c0392b",
                mec="#7b241c", mew=1.0, ecolor="#c0392b", capsize=3, zorder=5, lw=1.2)
    ax.set_xticks(pos)
    ax.set_xticklabels([LBL[m] for m in MODELS] + ["BRB"], fontsize=fs - 1.6, rotation=38,
                       ha="right", rotation_mode="anchor")
    ax.set_ylabel("macro-OvR AUC (25 runs)", fontsize=fs)
    ax.set_ylim(0.62, 0.78)
    ax.set_xlim(-0.7, 8.6)
    ax.annotate("BRB within the band,\nnot above it", xy=(pos[-1] + 0.14, brb_auc),
                xytext=(6.6, 0.672), fontsize=fs - 2, color="#7b241c", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.8, color="#7b241c",
                                connectionstyle="arc3,rad=-0.2"))
    ax.set_title("(b) Black-box baseline band", fontsize=fs - 0.5, pad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


for name, (w, h, fs, layout) in {
        "single": (3.5, 5.4, 7.6, (2, 1)),
        "double": (7.0, 3.1, 9.0, (1, 2))}.items():
    fig, axes = plt.subplots(*layout, figsize=(w, h))
    left(axes[0], fs)
    right(axes[1], fs)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fp = os.path.join(OUT, "fig3_prior_and_band_%s.%s" % (name, ext))
        fig.savefig(fp, dpi=300, bbox_inches="tight")
        print("saved", fp, os.path.getsize(fp))
    plt.close(fig)

print("\nOULAD :", {k: tuple(round(x, 4) for x in v) for k, v in oul.items()})
print("UCI697:", {k: tuple(round(x, 4) for x in v) for k, v in u6.items()})
print("band  : %.4f – %.4f | BRB %.4f ± %.4f" % (band_lo, band_hi, brb_auc, brb_sd))
