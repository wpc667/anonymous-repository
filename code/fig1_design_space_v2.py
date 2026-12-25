# -*- coding: utf-8 -*-
"""fig1_design_space_v2.py — Fig 1（v2）：改用 **paper2 自己的六种配置**，不再用 paper1 的方法标签。

数据（只读）：
  results/v2/aggregated/E1_ablation.csv        LLM-Flat / LLM-IBRNet / Random / Uniform / Expert
  results/E3/*/metrics.json                    +calibration 的 10-run 均值（calibrated.belief_weighted）
输出：figures/fig1_design_space_v2_{single,double}.{pdf,png}，300 dpi
旧版 fig1_design_space_{single,double}.* 保留不动。

格子归属（按任务书指定）：
  (β,  无保护)     LLM-Flat / Random / Uniform
  (θ,  无保护)     Expert(9)
  (β,  优化期约束) +calibration      ← 注：校准实际作用在决策层，此处按任务书放入该行
  (β,  结构保护)   LLM-IBRNet
颜色：绿 = AUC > 0.70；灰 = 0.55–0.70；红 = < 0.55
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(OUT, exist_ok=True)

E1 = pd.read_csv(os.path.join(ROOT, "results", "v2", "aggregated", "E1_ablation.csv"))


def ms(s):
    a, b = str(s).split("±")
    return float(a), float(b)


def e1(arch, rules):
    r = E1[(E1.arch == arch) & (E1.rules == rules)].iloc[0]
    return float(r.auc.split("±")[0]), float(r.macroF1.split("±")[0])


CAL = []
for p in sorted(glob.glob(os.path.join(ROOT, "results", "E3", "*", "metrics.json"))):
    c = json.load(open(p)).get("calibrated", {}).get("belief_weighted", {})
    if "auc" in c:
        CAL.append((c["auc"], c["macroF1"]))
cal_auc, cal_f1 = float(np.mean([x[0] for x in CAL])), float(np.mean([x[1] for x in CAL]))
print("校准 %d run：AUC %.4f / F1 %.4f" % (len(CAL), cal_auc, cal_f1))

CELLS = {
    (0, 0): [("LLM-Flat", *e1("flat", "llm")), ("Random", *e1("flat", "random")),
             ("Uniform", *e1("flat", "uniform"))],
    (1, 0): [("Expert (9 rules)", *e1("flat", "expert"))],
    (0, 1): [("+ calibration", cal_auc, cal_f1)],
    (0, 2): [("LLM-IBRNet", *e1("ibrnet", "llm"))],
}
COLS = ["β only", "θ only", "β + θ"]
ROWS = ["No protection", "Optimisation-time\nconstraint",
        "Up-front structural\nprotection", "Hard lower bound"]


def colour(auc):
    if auc > 0.70:
        return "#9fd3a6"
    if auc >= 0.55:
        return "#d9d9d9"
    return "#e8a0a0"


def draw(ax, fs_cell, fs_axis, NW):
    for c in range(3):
        for r in range(4):
            empty = (c, r) not in CELLS
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#f7f7f7" if empty else "white",
                                   edgecolor="0.75" if empty else "0.35",
                                   lw=0.8, ls=(0, (3, 3)) if empty else "-", zorder=1))
            if empty:
                ax.text(c + 0.5, r + 0.5, "no run", ha="center", va="center",
                        fontsize=fs_cell - 1, color="0.6", zorder=3)

    for (c, r), items in CELLS.items():
        n = len(items)
        step = 0.78 / n
        for i, (name, auc, f1) in enumerate(items):
            y = r + 0.86 - step * (i + 0.5)
            ax.add_patch(Rectangle((c + 0.06, y - step * 0.42), 0.88, step * 0.84,
                                   facecolor=colour(auc), edgecolor="none", zorder=2))
            ax.text(c + 0.5, y + step * 0.18, name, ha="center", va="center",
                    fontsize=fs_cell, zorder=3)
            ax.text(c + 0.5, y - step * 0.16, "AUC %.3f" % auc, ha="center", va="center",
                    fontsize=fs_cell - 0.6, color="0.15", zorder=3)

    ax.set_xlim(0, 3)
    ax.set_ylim(0, 4)
    ax.set_xticks([c + 0.5 for c in range(3)])
    ax.set_xticklabels(COLS, fontsize=fs_axis)
    ax.set_yticks([r + 0.5 for r in range(4)])
    ax.set_yticklabels(ROWS, fontsize=fs_axis - 0.8)
    ax.set_xlabel("Intervention channel", fontsize=fs_axis + 0.5)
    ax.set_ylabel("Protection mechanism", fontsize=fs_axis + 0.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor="#9fd3a6", edgecolor="none"),
               Rectangle((0, 0), 1, 1, facecolor="#d9d9d9", edgecolor="none"),
               Rectangle((0, 0), 1, 1, facecolor="#e8a0a0", edgecolor="none")]
    ax.legend(handles, ["AUC > 0.70", "AUC 0.55–0.70", "AUC < 0.55"], loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=fs_axis - 0.5)


for name, (w, h, fc, fa, NW) in {"single": (3.5, 3.5, 4.6, 5.6, 12),
                                 "double": (7.2, 4.8, 6.2, 8.0, 20)}.items():
    fig, ax = plt.subplots(figsize=(w, h))
    draw(ax, fc, fa, NW)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, "fig1_design_space_v2_%s.%s" % (name, ext))
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("saved", p, os.path.getsize(p))
    plt.close(fig)
