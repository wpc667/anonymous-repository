# -*- coding: utf-8 -*-
"""p2_interp_p7.py — 阶段七：跨数据集解释一致性（规则结构统计 CPU + 效应量对比）。"""
import csv, json, os, re
from collections import Counter
import numpy as np
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
STOP = set("the a an and or of to in for is are be with by on as at from that this it its "
           "if then when than more less not no but while which who whom whose into over under".split())


def themes(texts):
    c = Counter()
    for t in texts:
        for w in re.findall(r"[a-zA-Z][a-zA-Z\-]{3,}", t.lower()):
            if w not in STOP:
                c[w] += 1
    return c


def main():
    rs = G.ruleset_for("llm")
    oulad_rules = rs.flat_rules()
    feats_o = Counter()
    for r in oulad_rules:
        for f in r.antecedent:
            feats_o[f] += 1
    # OULAD 归档的规则文件没有自由文本 rationale，只有结构化 pattern 标签（"全低"等）
    r_texts = [getattr(r, "pattern", "") or "" for r in oulad_rules]

    uc = json.load(open(os.path.join(G.ROOT, "data", "uci697_rules_llm.json")))
    urules = uc["validation"] if isinstance(uc.get("validation"), list) else uc.get("rules", [])
    # 兼容两种结构：找规则列表
    if not urules:
        for k, v in uc.items():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "antecedent" in str(v[0]):
                urules = v
                break
    print("UCI 规则条目键：", list(urules[0].keys()) if urules else "未找到")
    u_texts = [str(r.get("rationale", "")) for r in urules]
    feats_u = Counter()
    for r in urules:
        ant = r.get("antecedent") or r.get("antecedents") or {}
        for f in (ant.keys() if isinstance(ant, dict) else []):
            feats_u[f] += 1

    rows = []
    for name, rules, feats, texts, n_feat in (
            ("OULAD", oulad_rules, feats_o, r_texts, 12),
            ("UCI697", urules, feats_u, u_texts, 3)):
        n = len(rules)
        if name == "OULAD":                       # 中文 pattern 标签：按标签计数，不做英文分词
            th = Counter(getattr(r, "pattern", "") for r in rules)
        else:
            # 中文学术短语：用领域词表计数（无分词器依赖，口径透明）
            LEX = ["退学", "风险", "学分", "考核", "成绩", "通过", "未获", "缺席",
                   "努力", "中等", "高", "低", "预警", "毕业"]
            th = Counter()
            for tx in texts:
                for w in LEX:
                    th[w] += tx.count(w)
        rows.append(dict(
            dataset=name, n_rules=n, n_features=n_feat,
            rules_per_feature=round(n / n_feat, 2),
            attrs_per_rule=round(np.mean([len(r.antecedent) if hasattr(r, "antecedent")
                                          else len(r.get("antecedent", {})) for r in rules]), 2),
            feature_coverage=len(feats),
            top_terms="; ".join("%s(%d)" % (w, c) for w, c in th.most_common(8)),
            mean_rationale_words=round(np.mean([len(t.split()) for t in texts]), 1) if texts else 0,
            text_field=("pattern labels (no free-text rationale archived)" if name == "OULAD"
                        else "rationale strings"),
        ))
    # 效应量
    import pandas as pd
    e1 = pd.read_csv(os.path.join(OUT, "v2", "aggregated", "E1_ablation.csv"))
    def auc(arch, rules):
        return float(e1[(e1.arch == arch) & (e1.rules == rules)].auc.iloc[0].split("±")[0])
    u = pd.read_csv(os.path.join(OUT, "v3_uci697_summary.csv")).set_index("prior")
    rows[0].update(delta_auc_vs_random=round(auc("flat", "llm") - auc("flat", "random"), 4),
                   delta_auc_vs_uniform=round(auc("flat", "llm") - auc("flat", "uniform"), 4))
    rows[1].update(delta_auc_vs_random=round(u.loc["llm", "auc_mean"] - u.loc["random", "auc_mean"], 4),
                   delta_auc_vs_uniform=round(u.loc["llm", "auc_mean"] - u.loc["uniform", "auc_mean"], 4))
    for r in rows:
        r["delta_ratio_vs_uniform"] = round(r["delta_auc_vs_uniform"] / rows[0]["delta_auc_vs_uniform"], 3)

    with open(os.path.join(OUT, "v6_cross_dataset_interpretability.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
