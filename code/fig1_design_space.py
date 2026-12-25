# -*- coding: utf-8 -*-
"""fig1_design_space.py — Fig 1：LLM 引导的 BRB 介入设计空间（2D 网格）。

数据来源（只读，不改）：`../../../paper1/results/llm_methods_summary_v2.csv`
  method, rand, lodo(LODO macro-F1), inst, n_crash, p_vs_A, n_better
参考基线 A（传统 BRB，PCMA-ES 优化）：LODO F1 = 0.4824。

⚠️ 与任务书的差异（必须记录）：
  任务书要求标注 C0 / C2 / M3 / D4 / E1，但 paper1 归档结果里**没有这四个标签**。
  `llm_methods_summary_v2.csv` 实际只有 A / B / M1 / M2 / M2v2 / M3 / M4 / M4v2 八种。
  本脚本因此用**真实存在的 8 个方法**作图，颜色按 p_vs_A 与 ΔF1 判定：
    绿 = p<0.05 且 Δ>0；红 = Δ<0；灰 = 其余（无显著差异）。
  单元格归属（通道 × 保护机制）按各方法定义归位，见 figures/README.md 的映射表。

输出：fig1_design_space.pdf / .png（双栏 7 in 与单栏 3.5 in 各一版，300 dpi）
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.abspath(os.path.join(ROOT, "..", "paper1", "results", "llm_methods_summary_v2.csv"))
OUT = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(SRC)
df["tag"] = df.method.str.extract(r"^(\w+)")[0]
row = df.set_index("tag")

BASE = float(row.loc["A", "lodo"])          # 传统 BRB，作为颜色参照
COLS = ["β only", "θ only", "β + θ"]
ROWS = ["No protection", "Optimisation-time constraint",
        "Up-front structural protection", "Hard lower bound"]

# 每个方法 -> (列, 行)；依据：论文 §3 的方法定义（β=信念、θ=规则权重）
CELLS = {
    "B":    (0, 0),   # 基础 LLM-BRB：只改信念，无保护
    "M1":   (1, 1),   # 组动态加权：改 θ，优化期加权约束
    "M4":   (0, 1),   # 迭代 refine：改 β，优化期约束
    "M4v2": (0, 1),
    "M2":   (0, 2),   # 补丁类：改 β，前置结构保护
    "M2v2": (0, 2),
    "M3":   (2, 2),   # 约束式属性映射：β+θ，前置结构保护
    "A":    (2, 0),   # 传统 BRB：β+θ，无保护（PCMA-ES）
}
def wrap(t, n=20):
    if len(t) <= n:
        return t
    cut = t.rfind(" ", 0, n + 1)
    cut = cut if cut > 0 else n
    return t[:cut] + "\n" + t[cut + 1:]


NAME = {"A": "A Traditional BRB", "B": "B Base LLM-BRB", "M1": "M1 Group dynamic weighting",
        "M2": "M2 Error patch", "M2v2": "M2v2 Cluster patch (RuleChef)",
        "M3": "M3 Constrained attr. mapping", "M4": "M4 Iterative refine",
        "M4v2": "M4v2 Iterative refine (RLIE)"}


def colour(tag):
    f1 = float(row.loc[tag, "lodo"])
    p = float(row.loc[tag, "p_vs_A"])
    if f1 < BASE - 0.005:
        return "#e8a0a0"          # red: substantively degraded (>0.005 F1 loss)
    if p < 0.05 and f1 > BASE:
        return "#9fd3a6"          # green: gain
    return "#d9d9d9"              # grey: no significant difference


SHORT_ROWS = ["No protection", "Optimisation\nconstraint",
              "Structural\nprotection", "Hard lower\nbound"]


def draw(ax, fs_cell, fs_axis, title=None, NW=20, compact=False):
    for c in range(3):
        for r in range(4):
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="white",
                                   edgecolor="0.35", lw=0.8, zorder=1))
    # 4×3 网格里第 4 行（硬下界）在两篇论文中都无实现
    for c in range(3):
        ax.add_patch(Rectangle((c, 3), 1, 1, facecolor="#f5f5f5",
                               edgecolor="0.75", lw=0.8, ls=(0, (3, 3)), hatch=None, zorder=1))
        ax.text(c + 0.5, 3.5, "no run" if compact else "not implemented\nin either paper",
                ha="center", va="center", fontsize=fs_cell - 1, color="0.55", zorder=3)
        ax.text(c + 0.5, 3.12, "", ha="center", va="center")

    from collections import defaultdict
    cell = defaultdict(list)
    for tag, (c, r) in CELLS.items():
        cell[(c, r)].append(tag)
    for (c, r), tags in cell.items():
        n = len(tags)
        for i, tag in enumerate(tags):
            f1 = float(row.loc[tag, "lodo"])
            p = float(row.loc[tag, "p_vs_A"])
            y = r + (0.62 if n > 1 else 0.5) - i * (0.42 if n > 1 else 0)
            ax.add_patch(Rectangle((c + 0.06, y - 0.17), 0.88, 0.34,
                                   facecolor=colour(tag), edgecolor="none", zorder=2))
            ax.text(c + 0.5, y + 0.05, wrap(NAME[tag], NW), ha="center", va="center",
                    fontsize=fs_cell - 0.6, zorder=3, linespacing=1.05)
            star = "*" if (p < 0.05 and f1 > BASE) else ""
            ax.text(c + 0.5, y - 0.10, "F1 %.3f%s" % (f1, star), ha="center", va="center",
                    fontsize=fs_cell - 0.5, color="0.2", zorder=3)

    ax.set_xlim(0, 3)
    ax.set_ylim(0, 4)
    ax.set_xticks([c + 0.5 for c in range(3)])
    ax.set_xticklabels(COLS, fontsize=fs_axis)
    ax.set_yticks([r + 0.5 for r in range(4)])
    ax.set_yticklabels(SHORT_ROWS if compact else ROWS, fontsize=fs_axis)
    ax.set_xlabel("Intervention channel", fontsize=fs_axis + 0.5)
    ax.set_ylabel("Protection mechanism", fontsize=fs_axis + 0.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    handles = [Rectangle((0, 0), 1, 1, facecolor="#9fd3a6", edgecolor="none"),
               Rectangle((0, 0), 1, 1, facecolor="#d9d9d9", edgecolor="none"),
               Rectangle((0, 0), 1, 1, facecolor="#e8a0a0", edgecolor="none")]
    ax.legend(handles, ["Gain over A (p < 0.05)", "No significant difference", "Degradation"],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False,
              fontsize=fs_axis - 0.5)
    if title:
        ax.set_title(title, fontsize=fs_axis + 1.5, pad=8)


for name, (w, h, fcell, faxis) in {"single": (3.5, 3.4, 4.2, 5.6), "double": (7.2, 4.7, 6.6, 8.2)}.items():
    fig, ax = plt.subplots(figsize=(w, h))
    draw(ax, fcell, faxis, NW=(13 if name == "single" else 22),
         compact=(name == "single"))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, "fig1_design_space_%s.%s" % (name, ext))
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("saved", p, os.path.getsize(p), "bytes")
    plt.close(fig)

print("\n基线 A LODO F1 = %.4f" % BASE)
print(row.loc[list(CELLS), ["lodo", "p_vs_A"]].round(4).to_string())
