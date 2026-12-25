# -*- coding: utf-8 -*-
"""p2_v7_t1_judge.py — 任务一：LLM-as-judge 双视角 × 双模型（真 API）。

⚠️ 输出是 **LLM 生成的评分**，不是人工评估；仅作解释质量的机器代理。
"""
import csv, json, os, re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

import p2_v7_llm as L

ROOT = L.ROOT
OUT = os.path.join(ROOT, "results")
MODELS = [("mimo", "mimo-v2.6-flash"), ("agnes", "agnes-3.0-flash")]

REVIEWER = """You are a reviewer in explainable AI. Evaluate the explanation below against three criteria.
(a) causal completeness: does it say which features -> which rules -> which conclusion?
(b) numeric verifiability: can the numbers it quotes be traced to the rule parameters provided?
(c) logical consistency: is it free of self-contradiction?
Score each 1-5 (1 = fails, 5 = fully satisfies). Reply with JSON only:
{{"causal": <1-5>, "numeric": <1-5>, "consistency": <1-5>}}

EXPLANATION:
{text}"""

TEACHER = """You are a school teacher. You have no background in rule-based or belief-rule systems.
Read the explanation below and judge: does it let you understand why the model flagged this student as at risk?
Score 1-5 (1 = I still have no idea, 5 = I could act on this immediately). Reply with JSON only:
{{"readability": <1-5>}}

EXPLANATION:
{text}"""


def numbers_in(text):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]


def trace_numbers(obj, acc=None):
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for v in obj.values():
            trace_numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            trace_numbers(v, acc)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        acc.add(round(float(obj), 3))
    return acc


def one(args):
    item, model, role = args
    prompt = (REVIEWER if role == "reviewer" else TEACHER).format(text=item["text"])
    tag = "t1_%s_%s_%s" % (item["item_id"], role, model[1].replace(".", "_"))
    try:
        text, used, meta = L.chat(prompt, tag, models=[model], max_tokens=300)
        js = L.parse_json(text) or {}
    except Exception as e:
        print("  FAIL %s %s %s: %s" % (item["item_id"], role, model[1], e))
        return None
    row = dict(item_id=item["item_id"], kind=item["kind"], model=used, role=role,
               causal=js.get("causal"), numeric=js.get("numeric"),
               consistency=js.get("consistency"), readability=js.get("readability"),
               raw=text[:200].replace("\n", " "), latency=meta["latency"])
    if role == "reviewer":
        # 程序化数值核对（与 LLM 评分独立）
        tset = trace_numbers(item["trace"])
        nums = numbers_in(item["text"])
        hit = sum(1 for x in nums if round(x, 3) in tset or round(x, 2) in tset)
        row["num_check_hit"] = hit
        row["num_check_total"] = len(nums)
        row["num_check_rate"] = hit / len(nums) if nums else np.nan
    return row


def main():
    items = L.build_items()
    jobs = [(it, m, r) for it in items for m in MODELS for r in ("reviewer", "teacher")]
    print("总调用 %d（%d 条 × %d 模型 × 2 视角）" % (len(jobs), len(items), len(MODELS)))
    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(one, jobs), 1):
            if r:
                rows.append(r)
            if i % 20 == 0:
                print("  %d/%d done" % (i, len(jobs)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "v7_llm_judge.csv"), index=False)

    # 聚合
    agg = df.groupby(["role", "model"]).agg(
        causal=("causal", "mean"), numeric=("numeric", "mean"),
        consistency=("consistency", "mean"), readability=("readability", "mean"),
        n=("item_id", "size")).round(2)
    print("\n" + agg.to_string())
    print("\n程序化数值核对（reviewer 行，%d 条）：一致率 %.3f" % (
        df[df.role == "reviewer"].num_check_rate.notna().sum(),
        df[df.role == "reviewer"].num_check_rate.mean()))

    # 两模型一致性：逐条配对 Spearman（reviewer 三项合计）+ teacher 可读性
    for role, cols in (("reviewer", ["causal", "numeric", "consistency"]), ("teacher", ["readability"])):
        sub = df[df.role == role]
        wide = sub.pivot_table(index="item_id", columns="model", values=cols[0])
        wide = wide.dropna()
        if len(wide) >= 3:
            rho, p = stats.spearmanr(wide.iloc[:, 0], wide.iloc[:, 1])
            print("%s：两模型 Spearman ρ = %.3f (p=%.3g, n=%d)" % (role, rho, p, len(wide)))
    sub = df[df.role == "reviewer"]
    for c in ("causal", "numeric", "consistency"):
        w = sub.pivot_table(index="item_id", columns="model", values=c).dropna()
        if len(w) >= 3:
            rho, p = stats.spearmanr(w.iloc[:, 0], w.iloc[:, 1])
            print("  %-12s ρ = %.3f (p=%.3g)" % (c, rho, p))
        # 绝对一致：完全相同 / 相差 ≤1
        agree = (w.iloc[:, 0] == w.iloc[:, 1]).mean()
        within1 = ((w.iloc[:, 0] - w.iloc[:, 1]).abs() <= 1).mean()
        print("               exact agree %.0f%%, within-1 %.0f%%" % (100 * agree, 100 * within1))
    json.dump(L.STATS, open(os.path.join(OUT, "v7_llm_stats.json"), "w"), indent=1)
    print("\n调用统计：", {k: v for k, v in L.STATS.items() if k != "fallbacks"},
          "| fallbacks", len(L.STATS["fallbacks"]))


if __name__ == "__main__":
    main()
