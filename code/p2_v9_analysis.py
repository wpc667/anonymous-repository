# -*- coding: utf-8 -*-
"""p2_v9_analysis.py — 跨接入路径一致性：deepseek-chat 作为第三评分者。

配对键 = (item_id, language)：原始叙事只有 en，生成解释有 en/zh。
预注册判读（只看 agent vs deepseek 的 readability）：
  ρ > 0.7 一致 / 0.5–0.7 仅方向 / ≤ 0.5 不一致。
"""
import glob
import json
import os
import re

import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results")
RAW3 = os.path.join(OUT, "v8_selfeval_raw3")
TAGRE = re.compile(r"^(.*?)_(original|agent_generated)(?:_(en|zh))?$")


def load_agent():
    j = pd.read_csv(os.path.join(OUT, "v7_llm_judge_agent.csv"))
    e = pd.read_csv(os.path.join(OUT, "v7_llm_explanations.csv"))
    tea = j[j.role == "teacher"].set_index("item_id")
    rows = [dict(item_id=i, source="original", language="en",
                 agent=float(tea.loc[i, "readability"])) for i in tea.index]
    for _, r in e.iterrows():
        rows.append(dict(item_id=r.item_id, source="agent_generated", language=r.language,
                         agent=float(r.readability_score)))
    return pd.DataFrame(rows)


def load_agnes():
    rows = []
    for p in glob.glob(os.path.join(RAW3, "*readability*.json")):
        d = json.load(open(p))
        m = TAGRE.match(d["tag"])
        if not m or d["median"] is None:
            continue
        rows.append(dict(item_id=m.group(1), source=m.group(2), language=m.group(3) or "en",
                         model=d["model"], value=float(d["median"])))
    return pd.DataFrame(rows).pivot_table(index=["item_id", "source", "language"],
                                          columns="model", values="value").reset_index()


def main():
    # deepseek 结果从 raw 重建（raw 里有 tag，可解析出 source，避免 (item, language) 撞车）
    rows = []
    for p in glob.glob(os.path.join(OUT, "v9_deepseek_raw", "*.json")):
        d = json.load(open(p))
        m = TAGRE.match(d["tag"])
        if not m or d["readability_score"] is None:
            continue
        rows.append(dict(item_id=m.group(1), source=m.group(2), language=m.group(3) or "en",
                         deepseek=float(d["readability_score"])))
    ds = pd.DataFrame(rows)
    df = load_agent().merge(ds, on=["item_id", "source", "language"], how="inner") \
                     .merge(load_agnes(), on=["item_id", "source", "language"], how="left")
    df.to_csv(os.path.join(OUT, "v9_selfeval_matrix.csv"), index=False)
    print("配对样本 %d 条：" % len(df))
    print(df.groupby(["source", "language"]).size().to_string())

    pairs = [("agent", "deepseek", "agent_vs_deepseek-chat"),
             ("agnes-3.0-flash", "deepseek", "agnes-3.0-flash_vs_deepseek-chat"),
             ("agnes-2.5-flash", "deepseek", "agnes-2.5-flash_vs_deepseek-chat"),
             ("agent", "agnes-3.0-flash", "agent_vs_agnes-3.0-flash"),
             ("agent", "agnes-2.5-flash", "agent_vs_agnes-2.5-flash")]
    rows = []
    verdict = "undefined"
    for a, b, name in pairs:
        if a not in df or b not in df:
            continue
        sub = df[[a, b]].dropna()
        if len(sub) < 5 or sub[a].nunique() < 2 or sub[b].nunique() < 2:
            rows.append(dict(comparison=name, spearman_rho=float("nan"), p_value=float("nan"),
                             n=len(sub), verdict="方差不足"))
            continue
        rho, p = stats.spearmanr(sub[a], sub[b])
        v = ""
        if name == "agent_vs_deepseek-chat":
            v = "consistent" if rho > 0.7 else ("direction_only" if rho > 0.5 else "inconsistent")
            verdict = v
        rows.append(dict(comparison=name, spearman_rho=round(float(rho), 4),
                         p_value=float(p), n=len(sub), verdict=v))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "v9_selfeval_deepseek_summary.csv"), index=False)
    print(d.to_string(index=False))
    print("\n>>> 预注册判读（agent vs deepseek-chat）：%s" % verdict)

    print("\n分数水平：")
    print(df[["agent", "agnes-3.0-flash", "agnes-2.5-flash", "deepseek"]].mean().round(2).to_string())
    print("\ndeepseek 分布：" + str(df.deepseek.value_counts().sort_index().to_dict()))
    print("按来源均值：")
    print(df.groupby(["source", "language"])[["agent", "deepseek"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
