# -*- coding: utf-8 -*-
"""p2_interp_p10.py — 阶段十：解释质量的 machine proxy（**不是** LLM judge，也不是人工评估）。

⚠️ 环境无 LLM API 凭据，无法调用真实 LLM-as-judge。按自动决策规则降级为
   **规则式机器代理**（rule-based machine proxy），三个维度都用可复现的客观检查：
     causal_completeness : 叙事是否含 4 类要素（激活规则 / 权重 / 融合结果 / 判定或阈值），
                           覆盖率映射到 1–5；
     numeric_verifiability: 叙事中每个小数按 1e-3 容差能否在 trace JSON 的数值集合中找到，
                           匹配率映射到 1–5；
     teacher_readability : 句子长度、术语密度（α/ER/belief/credal 等）、数字密度 → 1–5。
   两个"视角"只是加权方案不同（审稿人重完整性/可核验；教师重可读性），
   因此**视角间一致性恒为 1**（确定性函数），不报 κ —— 报出来是伪指标。
"""
import csv, glob, json, os, re
import numpy as np
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
JARGON = ["α", "beta", "belief", "credal", "ER", "CCR", "D_beta", "D_β", "argmax",
          "c Kadane", "ignorance", "antecedent", "macro", "AUC"]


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


def score_causal(text):
    parts = {
        "rules": bool(re.search(r"R\d{3}", text)),
        "weight": bool(re.search(r"0\.\d+|α|weight", text)),
        "fusion": bool(re.search(r"fused|fusion|belief|\(0\.\d+", text)),
        "decision": bool(re.search(r"argmax|threshold|t_low|t_high|predict", text)),
    }
    frac = sum(parts.values()) / 4
    return 1 + 4 * frac, parts


def score_numeric(text, tset):
    nums = numbers_in(text)
    if not nums:
        return 1.0, 0, 0
    hit = sum(1 for x in nums if round(x, 3) in tset or round(x, 2) in tset)
    return 1 + 4 * hit / len(nums), hit, len(nums)


def score_read(text):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    words = text.split()
    if not sents or not words:
        return 1.0
    avg_len = np.mean([len(s.split()) for s in sents])
    jarg = sum(text.count(w) for w in JARGON)
    jarg_density = jarg / max(1, len(words) / 50)
    pen = max(0.0, (avg_len - 22) / 12) + min(2.0, jarg_density / 4)
    return float(np.clip(5 - pen, 1, 5))


def main():
    # 5 个案例叙事（取 EN 段）
    txt = open(os.path.join(G.ROOT, "manuscript/cases/CASES_NARRATIVES.md"), encoding="utf-8").read()
    blocks = re.split(r"\n## Case ", txt)[1:]
    docs = []
    for b in blocks:
        cid = b.split(" ")[0]
        en = b.split("### EN")[1].split("### 中文")[0] if "### EN" in b else b
        docs.append(("C%s" % cid, en.strip()))

    # 15 条随机 trace：从 flat s0 f0 现场生成叙事文本
    p_ = os.path.join(G.ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    d = np.load(p_)
    rs = G.ruleset_for("llm")
    rules = rs.flat_rules()
    rng = np.random.RandomState(3)
    pick = rng.choice(len(d["labels"]), 15, replace=False)
    for k in pick:
        a = d["activations"][k]
        top = np.argsort(-a)[:3]
        bel = d["probs"][k]
        lines = ["Student %d was predicted as class %d with fused belief (%.3f, %.3f, %.3f)." % (
            int(k), int(bel.argmax()), bel[0], bel[1], bel[2])]
        for t in top:
            lines.append("Rule %s activated with weight %.3f and belief (%.3f, %.3f, %.3f): %s." % (
                rules[t].rule_id, a[t], d["beta"][t][0], d["beta"][t][1], d["beta"][t][2],
                rules[t].pattern))
        docs.append(("T%d" % k, " ".join(lines)))

    rows = []
    for cid, text in docs:
        cc, parts = score_causal(text)
        # trace 数值集合：案例用 JSON，随机 trace 用上面的生成值
        if cid.startswith("C"):
            tset = trace_numbers(json.load(open(os.path.join(
                G.ROOT, "manuscript/cases/case%s_trace.json" % cid[1:]))))
        else:
            k = int(cid[1:])
            topk = np.argsort(-d["activations"][k])[:3]
            tset = trace_numbers({"bel": d["probs"][k].tolist(),
                                  "a": d["activations"][k][topk].tolist(),
                                  "b": d["beta"][topk].tolist()})
        nv, hit, tot = score_numeric(text, tset)
        rd = score_read(text)
        rows.append(dict(explanation=cid, words=len(text.split()),
                         causal_completeness=round(cc, 2), numeric_verifiability=round(nv, 2),
                         teacher_readability=round(rd, 2),
                         reviewer_score=round(0.5 * cc + 0.4 * nv + 0.1 * rd, 2),
                         teacher_score=round(0.2 * cc + 0.2 * nv + 0.6 * rd, 2),
                         numeric_hits="%d/%d" % (hit, tot),
                         missing_elements=";".join(k for k, v in parts.items() if not v)))
    with open(os.path.join(OUT, "v6_llm_judge_explanations.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    d_ = pd.DataFrame(rows)
    print(d_.to_string(index=False))
    print("\n均值：causal %.2f | numeric %.2f | readability %.2f | reviewer %.2f | teacher %.2f" % (
        d_.causal_completeness.mean(), d_.numeric_verifiability.mean(),
        d_.teacher_readability.mean(), d_.reviewer_score.mean(), d_.teacher_score.mean()))
    print("注意：本表是 rule-based machine proxy，**不是 LLM judge，也不是人工评估**。")


if __name__ == "__main__":
    main()
