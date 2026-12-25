# -*- coding: utf-8 -*-
"""p2_interp_fix_conflict.py — 任务五：规则冲突修复（两种方案，GPU 批量）。

冲突定义（与阶段九同口径）：同组内前件汉明距离 ≤1，且 argmax(β) 相反（0 vs 2）。
修复 A「冲突感知先验」：把冲突对两条规则的信念质量在 argmax 类与对方类之间按 20% 的
    差距搬移（β[opp] += 0.2·gap, β[max] -= 0.2·gap），**保持行和不变**（无知度不动）。
修复 B「冲突后规则合并」：对冲突对做贪心最大匹配（每条规则最多合并一次），保留前件、
    后件取平均、θ 取平均，规则数由 108 降到 108−m。
两种修复都用与基线相同的 group_kfold 划分（5 折 × 5 种子，共 50 单元）。
"""
import csv, itertools, os
import numpy as np, torch
from sklearn.metrics import f1_score, roc_auc_score
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_interp_fix_conflict.csv")
NAMES = ["N", "M", "S"]


def beta_of(rs):
    return np.stack([r.belief for r in rs.flat_rules()])


def conflict_pairs(rules, beta):
    feats = [list(r.antecedent.keys()) for r in rules]
    lv = np.array([[r.antecedent[f] for f in r.antecedent] for r in rules])
    am = beta.argmax(1)
    out = []
    for i, j in itertools.combinations(range(len(rules)), 2):
        if feats[i] != feats[j]:
            continue
        if int((lv[i] != lv[j]).sum()) > 1:
            continue
        if {int(am[i]), int(am[j])} == {0, 2}:
            out.append((i, j))
    return out


def repair_prior(rules, beta, frac=0.2):
    b = beta.copy()
    for i, j in conflict_pairs(rules, beta):
        for a, o in ((i, j), (j, i)):
            ci, co = int(beta[a].argmax()), int(beta[o].argmax())
            gap = b[a, ci] - b[a, co]
            if gap > 0:
                b[a, co] += frac * gap
                b[a, ci] -= frac * gap
    return b


def repair_merge(rules, beta):
    """贪心最大匹配 + 合并。返回 (保留的规则 index 列表, 新 beta, 新 theta)。"""
    pairs = conflict_pairs(rules, beta)
    used, keep, newb, drop = set(), [], [], set()
    pairs = sorted(pairs, key=lambda p: np.abs(beta[p[0]] - beta[p[1]]).sum())
    for i, j in pairs:
        if i in used or j in used:
            continue
        used |= {i, j}
        keep.append(i)
        newb.append((beta[i] + beta[j]) / 2.0)
        drop |= {i, j}
    rest = [k for k in range(len(rules)) if k not in drop]
    idx = rest + keep
    b = np.concatenate([beta[rest], np.stack(newb)]) if keep else beta[rest]
    order = rest + keep
    return order, b


class Sub:
    """用子集规则 + 任意 β 做前向（复用 GPU 内核）。"""
    def __init__(self, rules, refs, idx, theta, delta):
        from p2_flat import FlatBRB
        sub = [rules[i] for i in idx]
        gof = np.repeat(np.arange(4), 27)[idx] if len(rules) == 108 else None
        m = FlatBRB(sub, refs, gof, delta0=delta if gof is not None else None)
        self.st = G.Structure.__new__(G.Structure)
        self.st.kind = "flat"
        self.st.refs_t = G.T(np.stack([refs[f] for f in G.p2_data.FEATURES]))
        self.st.cols = G.T(m.feat_idx.numpy() * 3 + m.levels.numpy())
        self.st.group_of = np.repeat(np.arange(4), 27)[idx] if len(rules) == 108 else None
        self.theta = G.T(theta[idx])
        self.delta = G.T(delta)

    def probs(self, X, beta):
        a = G.forward_alpha(X, self.st, self.theta, self.delta, group_of=self.st.group_of)
        return G.fuse(a, G.T(beta), "flat")


def main():
    df, X, y = G.load_data()
    rs = G.ruleset_for("llm")
    rules = rs.flat_rules()
    beta0 = beta_of(rs)
    print("基线规则 %d 条，冲突对 %d" % (len(rules), len(conflict_pairs(rules, beta0))))

    b_prior = repair_prior(rules, beta0)
    n_conf_prior = len(conflict_pairs(rules, b_prior))
    flip_prior = float((b_prior.argmax(1) != beta0.argmax(1)).mean())
    print("修复A 冲突对 %d，argmax 改动比例 %.3f" % (n_conf_prior, flip_prior))

    order, b_merged = repair_merge(rules, beta0)
    m_rules = [rules[i] for i in order]
    n_conf_merge = len(conflict_pairs(m_rules, b_merged))
    print("修复B 规则 %d 条（合并后），冲突对 %d" % (len(order), n_conf_merge))

    rows = []
    for seed in range(5):
        for fold in range(5):
            tag = "flat_llm_none_group_kfold_s%d_f%d" % (seed, fold)
            p_ = os.path.join(G.ROOT, "results/E1", tag, "predictions.npz")
            d = np.load(p_)
            refs = G.build_refs(X, d["train_idx"])
            te = d["test_idx"]
            Xt = G.T(X[te])
            yt = d["labels"]
            theta = d["theta"].astype(np.float64)
            delta = d["delta"].astype(np.float64)

            # 基线（重算，确保同口径）
            base = Sub(rules, refs, list(range(len(rules))), theta, delta)
            p_base = base.probs(Xt, beta0).cpu().numpy()
            # 修复 A
            p_a = base.probs(Xt, b_prior).cpu().numpy()
            # 修复 B
            mb = Sub(rules, refs, order, theta, delta)
            p_b = mb.probs(Xt, b_merged).cpu().numpy()

            for name, pr, nconf, nr in (("baseline", p_base, len(conflict_pairs(rules, beta0)), len(rules)),
                                        ("conflict_aware_prior", p_a, n_conf_prior, len(rules)),
                                        ("rule_merging", p_b, n_conf_merge, len(order))):
                pred = pr.argmax(1)
                rows.append(dict(repair=name, seed=seed, fold=fold, n_rules=nr,
                                 n_conflict_pairs=nconf,
                                 acc=float((pred == yt).mean()),
                                 f1=float(f1_score(yt, pred, average="macro")),
                                 auc=float(roc_auc_score(yt, pr, multi_class="ovr", average="macro"))))
        print("seed %d done" % seed)

    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    g = d.groupby("repair").agg(n_rules=("n_rules", "mean"), conflicts=("n_conflict_pairs", "mean"),
                                acc=("acc", "mean"), f1=("f1", "mean"), auc=("auc", "mean"),
                                n=("acc", "size"))
    print(g.round(4).to_string())
    base = d[d.repair == "baseline"].set_index(["seed", "fold"])
    for r in ("conflict_aware_prior", "rule_merging"):
        o = d[d.repair == r].set_index(["seed", "fold"])
        dd = o[["acc", "f1", "auc"]] - base[["acc", "f1", "auc"]]
        from scipy import stats
        t, p = stats.ttest_rel(o.auc, base.auc)
        print("%-22s ΔACC %+.4f  ΔF1 %+.4f  ΔAUC %+.4f (p=%.3g)" % (
            r, dd.acc.mean(), dd.f1.mean(), dd.auc.mean(), p))


if __name__ == "__main__":
    main()
