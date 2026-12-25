"""语义一致性约束（复现 LLM-BRB 论文 Eq.(11)-(12)）。

论文约束（OpenReview id=WweC3FmjNF，AAAI 2026 Bridge/LMReasoning）：
    若 Sim(R_p, R_q) > δ，则两条规则的信念分布须满足
        ||β_p − β_q||_2 ≤ ε(δ)，
    其中 ε(δ) 是相似度的**单调递减函数**（语义连续性假设：前件语义相近的
    LLM 规则，其后件信念应平滑变化，从而保证规则库的局部语义一致）。

本机无 embedding API，相似度采用用户许可的 fallback：
**属性匹配度 + 层级距离加权**——对每个前件属性，两规则同层级记 1、
层级距离线性衰减、单边 ANY 记 0.5、双边 ANY 记 1，按属性平均。
（论文用语义嵌入；此差异已在论文框架 Limitations 中注明。）

ε(δ) 提供三种单调递减形式，在内层验证集上选择：
  linear      ε = ε_hi − (ε_hi−ε_lo)·(δ−δ_lo)/(δ_hi−δ_lo)
  exponential ε = ε_lo + (ε_hi−ε_lo)·exp(−λ(δ−δ_lo))
  step        ε = 0.60 (δ≤0.70) / 0.30 (δ≤0.90) / 0.10 (δ>0.90)

违反约束的处理：**对称投影**——把两条规则的信念分布沿连线相互移动，
使 L2 距离降到 ε(δ) 以内（clip 非负 + 重新归一化）；也可选 remove 模式
剔除近重复规则（Sim≥0.95 且已满足约束的低权重规则）。
"""
import itertools

import numpy as np

LEVELS = ["low", "medium", "high"]


# ---------------------------------------------------------------- 相似度
def rule_similarity(ant_p, ant_q, feats, n_levels=3, any_score=0.5):
    """属性匹配度 + 层级距离加权的规则相似度，取值 [0,1]。"""
    tot, n = 0.0, 0
    for f in feats:
        a = str(ant_p.get(f, "ANY")).lower()
        b = str(ant_q.get(f, "ANY")).lower()
        if a == "any" and b == "any":
            s = 1.0
        elif a == "any" or b == "any":
            s = any_score
        else:
            try:
                ia = LEVELS[:n_levels].index(a)
                ib = LEVELS[:n_levels].index(b)
            except ValueError:
                s = 0.0
            else:
                s = 1.0 - abs(ia - ib) / max(n_levels - 1, 1)
        tot += s
        n += 1
    return tot / max(n, 1)


# ---------------------------------------------------------------- ε(δ)
def epsilon_delta(delta, form="linear", d_lo=0.5, d_hi=1.0,
                  eps_hi=0.60, eps_lo=0.05, lam=6.0):
    """单调递减的 ε(δ)。三种形式，返回信念分布 L2 距离上界。"""
    if form == "linear":
        if delta <= d_lo:
            return eps_hi
        if delta >= d_hi:
            return eps_lo
        return eps_hi - (eps_hi - eps_lo) * (delta - d_lo) / (d_hi - d_lo)
    if form == "exponential":
        if delta <= d_lo:
            return eps_hi
        return max(eps_lo, eps_lo + (eps_hi - eps_lo)
                   * float(np.exp(-lam * (delta - d_lo))))
    if form == "step":
        if delta <= 0.70:
            return 0.60
        if delta <= 0.90:
            return 0.30
        return 0.10
    raise ValueError(f"未知 ε 形式: {form}")


EPS_FORMS = ("linear", "exponential", "step")


# ---------------------------------------------------------------- 约束施加
def analyze_pairs(rules, feats, delta=0.8, form="linear", class_keys=None):
    """返回所有规则对的 (i, j, sim, l2, eps, violated) 列表。"""
    if class_keys is None:
        class_keys = list(rules[0]["consequent"].keys())
    B = np.asarray([[r["consequent"][k] for k in class_keys]
                    for r in rules], dtype=float)
    out = []
    for i, j in itertools.combinations(range(len(rules)), 2):
        sim = rule_similarity(rules[i]["antecedent"], rules[j]["antecedent"],
                              feats)
        if sim <= delta:
            continue
        l2 = float(np.linalg.norm(B[i] - B[j]))
        eps = epsilon_delta(sim, form=form)
        out.append(dict(i=i, j=j, sim=float(sim), l2=l2, eps=float(eps),
                        violated=bool(l2 > eps + 1e-12)))
    return out, B, class_keys


def apply_constraint(rules, feats, delta=0.8, form="linear",
                     mode="project", n_pass=2, class_keys=None):
    """施加语义一致性约束，返回 (new_rules, report)。

    mode="project"：对称投影（默认）；mode="remove"：剔除 Sim≥0.95 的
    近重复规则中权重较低者。
    """
    rules = [dict(r) for r in rules]
    if class_keys is None:
        class_keys = list(rules[0]["consequent"].keys())
    B = np.asarray([[r["consequent"][k] for k in class_keys]
                    for r in rules], dtype=float)
    pairs, _, _ = analyze_pairs(rules, feats, delta=delta, form=form,
                                class_keys=class_keys)
    l2_before = [p["l2"] for p in pairs if p["violated"]]
    n_vio_before = len(l2_before)

    if mode == "remove":
        drop = set()
        for p in pairs:
            if p["sim"] >= 0.95:
                i, j = p["i"], p["j"]
                lo = i if rules[i]["weight"] <= rules[j]["weight"] else j
                drop.add(lo)
        keep = [k for k in range(len(rules)) if k not in drop]
        new_rules = [rules[k] for k in keep]
        n_modified = 0
    else:
        modified = np.zeros(len(rules), dtype=bool)
        for _ in range(n_pass):
            pairs, _, _ = analyze_pairs(rules, feats, delta=delta,
                                        form=form, class_keys=class_keys)
            for p in pairs:
                if not p["violated"]:
                    continue
                i, j = p["i"], p["j"]
                d = p["l2"]
                gamma = 1.0 - p["eps"] / max(d, 1e-12)   # 需闭合的差距比例
                Bi = B[i] + 0.5 * gamma * (B[j] - B[i])
                Bj = B[j] + 0.5 * gamma * (B[i] - B[j])
                for X in (Bi, Bj):
                    np.clip(X, 0.0, None, out=X)
                    s = X.sum()
                    if s > 1e-12:
                        X /= s
                if np.abs(Bi - B[i]).max() > 1e-9 or \
                        np.abs(Bj - B[j]).max() > 1e-9:
                    modified[i] = modified[j] = True
                B[i], B[j] = Bi, Bj
        new_rules = []
        for k, r in enumerate(rules):
            nr = dict(r)
            nr["consequent"] = {c: float(B[k][t])
                                for t, c in enumerate(class_keys)}
            new_rules.append(nr)
        n_modified = int(modified.sum())

    # 约束后复查
    pairs2, _, _ = analyze_pairs(new_rules, feats, delta=delta, form=form,
                                 class_keys=class_keys)
    l2_after = [p["l2"] for p in pairs2 if p["violated"]]
    n_vio_after = len(l2_after)
    all_l2 = [p["l2"] for p in pairs2]
    rep = dict(
        form=form, delta=delta, mode=mode,
        n_rules_before=len(rules), n_rules_after=len(new_rules),
        n_pairs_sim_gt_delta=len(pairs2),
        n_violating_before=n_vio_before, n_violating_after=n_vio_after,
        n_rules_modified=n_modified,
        satisfaction_before=1.0 - n_vio_before / max(len(pairs), 1),
        satisfaction_after=1.0 - n_vio_after / max(len(pairs2), 1),
        l2_violating_before_mean=float(np.mean(l2_before)) if l2_before
        else 0.0,
        l2_violating_before_max=float(np.max(l2_before)) if l2_before
        else 0.0,
        l2_violating_after_mean=float(np.mean(l2_after)) if l2_after
        else 0.0,
        l2_violating_after_max=float(np.max(l2_after)) if l2_after else 0.0,
        l2_all_pairs_mean=float(np.mean(all_l2)) if all_l2 else 0.0,
    )
    return new_rules, rep
