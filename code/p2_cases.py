# -*- coding: utf-8 -*-
"""p2_cases.py — 生成 5 个可解释性案例的完整推理追踪（单样本推理，不做大规模实验）。

用法：
  python p2_cases.py                # 选取样本 + 落盘 case{1..5}_trace.json
  python p2_cases.py --print-pick   # 只打印候选统计

数据/模型（全部只读）：
  results/E1/{ibrnet,flat}_llm_none_group_kfold_s0_f0/predictions.npz
  results/E1/flat_random_none_group_kfold_s0_f0/predictions.npz
  results_d050/single/*  （C4：锚定后 β 改写最大的规则）
  results/E3/flat_llm_none_threshold_group_kfold_s0_f0/metrics.json（校准参数）
  data/uci697.csv + data/uci697_rules_llm.json（C5）

输出：manuscript/cases/case{1..5}_trace.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CASES = os.path.join(ROOT, "manuscript", "cases")
sys.path.insert(0, HERE)

import p2_data  # noqa: E402
from p2_flat import FlatBRB  # noqa: E402
from p2_ibrnet import IBRNet  # noqa: E402
from p2_infer import er_reference  # noqa: E402
from p2_exp import build_refs, get_ruleset  # noqa: E402

torch.set_num_threads(4)
CLS = ["N_Graduate", "M_Enrolled", "S_Dropout"]     # 0/1/2（与 EVAL_PROTOCOL 一致）
FEAT_CN = {
    "x1_clicks_wk": "weekly clicks", "x1_active_wk": "active weeks",
    "x1_coverage": "resource coverage", "x2_rank": "assessment rank",
    "x2_score": "mean assessment score", "x2_tma": "TMA score",
    "x3_content": "content visits", "x3_resource": "resource visits",
    "x3_revisit": "revisit rate", "x4_forum": "forum posts",
    "x4_forum_days": "forum days", "x4_forum_ratio": "forum ratio",
}


# ---------------------------------------------------------------- 装配
def setup(arch="flat", rules="llm", seed=0, fold=0):
    df, X, y = p2_data.get_data()
    tr, va, te = p2_data.split_group_kfold(df, fold, n_folds=5, seed=seed)
    refs = build_refs(X, tr)
    rs_seed = seed if rules == "random" else 42
    rs = get_ruleset(rules, rs_seed)
    tag = "%s_%s_none_group_kfold_s%d_f%d" % (arch, rules, seed, fold)
    npz = np.load(os.path.join(ROOT, "results", "E1", tag, "predictions.npz"),
                  allow_pickle=True)
    theta, delta, beta = npz["theta"], npz["delta"], npz["beta"]
    if arch == "ibrnet":
        model = IBRNet(rs, refs, gamma=0.0)
        membs = model.memberships(X)
        data = {k: v[te] for k, v in membs.items()}
        bel = model.forward(data, theta, delta, beta, model.contrib0)[0].detach().numpy()
        acts = np.concatenate([model.forward(data, theta, delta, beta,
                                             model.contrib0)[3][k].detach().numpy() for k in
                               ["X1", "X2", "X3", "X4"]], axis=1)
        gb = model.forward(data, theta, delta, beta, model.contrib0)[2].detach().numpy()
    else:
        rules_list = rs.flat_rules() if rs.groups else rs.baseline
        group_of = np.repeat(np.arange(4), 27) if rs.groups else None
        model = FlatBRB(rules_list, refs, group_of,
                        delta0=rs.delta_vector() if rs.groups else None)
        log_te = model.log_members(X[te])
        bel, ign, w = model.forward(theta=theta, delta=delta, beta=beta, log_memb=log_te)
        bel, acts, gb = bel.detach().numpy(), w.detach().numpy(), None
    return dict(df=df, X=X, y=y, tr=tr, va=va, te=te, refs=refs, rs=rs, model=model,
                theta=theta, delta=delta, beta=beta, npz=npz, bel=bel, acts=acts, gb=gb,
                arch=arch, rules=rules, seed=seed, fold=fold)


def seq_trace(w_row, beta, k=8):
    """顺序 ER：按激活权重从大到小累积融合，返回每一步的信念与 Δ。"""
    order = np.argsort(-w_row)
    order = [i for i in order if w_row[i] > 1e-12][:k]
    steps, prev = [], np.array([1 / 3, 1 / 3, 1 / 3])
    for n, i in enumerate(order, 1):
        sub = np.array(order[:n])
        w = w_row[sub]
        w = w / w.sum()
        b, ign = er_reference(w[None, :], beta[sub])
        cur = b[0]
        steps.append(dict(step=n, rule_index=int(i), alpha=float(w_row[i]),
                          belief_after=[round(float(v), 6) for v in cur],
                          delta_vs_prev=[round(float(a - b2), 6) for a, b2 in zip(cur, prev)],
                          ignorance=round(float(ign[0]), 6)))
        prev = cur
    return steps, order


def _load_meta():
    d = json.load(open(os.path.join(ROOT, "data", "llm_rules.json"), encoding="utf-8"))
    return {r["rule_id"]: r for r in d["rules"]}


META = _load_meta()


def rule_view(rs, i):
    r = (rs.flat_rules() if rs.groups else rs.baseline)[i]
    rid = getattr(r, "rule_id", "R%03d" % (i + 1))
    m = META.get(rid, {})
    d = dict(rule_id=rid,
             text=m.get("text") or "IF " + " AND ".join(
                 "%s is %s" % (k, ["L", "M", "H"][v]) for k, v in getattr(r, "antecedent", {}).items()),
             antecedent=getattr(r, "antecedent", {}),
             belief=[round(float(v), 6) for v in np.asarray(r.belief).ravel()[:3]],
             theta=round(float(getattr(r, "theta", 1.0)), 6))
    d["group"] = getattr(r, "group", None)
    d["pattern"] = m.get("pattern") or getattr(r, "pattern", None)
    d["rationale"] = m.get("rationale", None)
    return d


def memberships_for(st, idx):
    """单样本每个属性的 3 档隶属度（原始量纲 + refs）。"""
    out = []
    for j, name in enumerate(p2_data.FEATURES):
        x = float(st["X"][idx, j])
        a, b, c = st["refs"][name]
        if x <= a:
            mu = [1.0, 0.0, 0.0]
        elif x <= b:
            t = (x - a) / (b - a)
            mu = [1 - t, t, 0.0]
        elif x <= c:
            t = (x - b) / (c - b)
            mu = [0.0, 1 - t, t]
        else:
            mu = [0.0, 0.0, 1.0]
        out.append(dict(feature=name, cn=FEAT_CN.get(name, name), value=round(x, 4),
                        refs=[round(float(v), 4) for v in (a, b, c)],
                        level=["L", "M", "H"][int(np.argmax(mu))],
                        mu=[round(float(v), 4) for v in mu]))
    return out


def make_case(st, j_test):
    """j_test = test 内部的序号（0..n_test-1）"""
    idx = int(st["te"][j_test])
    y = int(st["y"][idx])
    w_row = st["acts"][j_test]
    beta = np.asarray(st["beta"])
    steps, order = seq_trace(w_row, beta)
    pred = int(np.argmax(st["bel"][j_test]))
    rules_used = []
    for i in order:
        rv = rule_view(st["rs"], i)
        rv.update(alpha=round(float(w_row[i]), 6),
                  contributions={c: round(float(v), 6)
                                 for c, v in zip(CLS, steps[[s["rule_index"] for s in steps].index(i)] ["delta_vs_prev"])}
                  if i in [s["rule_index"] for s in steps] else {})
        rules_used.append(rv)
    return dict(
        sample_id="OULAD#%d" % idx,
        internal_index=int(idx),
        dataset="OULAD", split="group_kfold s%d f%d" % (st["seed"], st["fold"]),
        true_label=CLS[y], true_code=y,
        predicted=CLS[pred], predicted_code=pred,
        correct=(pred == y),
        n_activated=int((w_row > 1e-12).sum()),
        features=memberships_for(st, idx),
        rules=rules_used,
        fusion=dict(method="sequential ER (Yang & Xu 2002, no log-domain trick)",
                    steps=steps,
                    final_belief=[round(float(v), 6) for v in st["bel"][j_test]],
                    final_prediction=CLS[pred],
                    npz_probs=[round(float(v), 6) for v in st["npz"]["probs"][j_test]],
                    match_npz=bool(np.allclose(st["bel"][j_test], st["npz"]["probs"][j_test],
                                               atol=1e-4))),
        config=dict(arch=st["arch"], rules=st["rules"], theta_source=st["rules"]),
        group_beliefs=None if st["gb"] is None else
        [[round(float(v), 6) for v in row] for row in st["gb"][j_test]],
    )



def _er_sub(mu_row, rules, idxs):
    """UCI 697 子集 ER（与 p2_uci697.er_scores 同一套公式，但只对 idxs 内的规则）。"""
    cl = ["Dropout", "Enrolled", "Graduate"]
    B = np.array([[rules[k]["belief"][c] for c in cl] for k in idxs], dtype=float)
    H = np.array([rules[k]["ignorance"] for k in idxs], dtype=float)
    alpha = np.array([mu_row[0, k // 9] * mu_row[1, (k // 3) % 3] * mu_row[2, k % 3]
                      for k in idxs], dtype=float)
    w = alpha / max(alpha.sum(), 1e-12)
    m_n = w[:, None] * B
    m_H = 1.0 - w + w * H
    P = (m_n + m_H[:, None]).prod(0)
    Hp = m_H.prod()
    K = 1.0 / max(1.0 - P.sum() + 2 * Hp, 1e-12)
    m_n2 = K * (P - Hp)
    m_H2 = K * Hp
    b = np.clip(m_n2 / max(1.0 - m_H2, 1e-12), 0, None)
    if not np.all(np.isfinite(b)) or b.sum() > 1.0 + 1e-9:
        b = np.maximum(b, 0)
        b = b / max(b.sum(), 1e-12)
    return b[None, :]


# ---------------------------------------------------------------- 选取
def pick():
    out = {}
    llm_i = setup("ibrnet", "llm")
    llm_f = setup("flat", "llm")
    rnd_f = setup("flat", "random")
    y = llm_f["y"]
    te = llm_f["te"]

    # C1: Dropout(2) 且 ibrnet 正确 且 激活规则 >= 3
    p_ib = llm_i["bel"].argmax(1)
    n_act = (llm_i["acts"] > 1e-12).sum(1)
    p_r0 = rnd_f["bel"].argmax(1)          # 同折同种子的 random 先验预测
    cand = [j for j in range(len(te)) if y[te[j]] == 2 and p_ib[j] == 2
            and n_act[j] >= 3 and p_r0[j] != 2]      # C3 要求：同学生在 random 下判错
    # 选激活规则数最多、且 Dropout 信念最坚定的一个（叙事更清楚）
    ib_beta = np.asarray(llm_i["beta"])
    top_ok = [j for j in cand
              if ib_beta[int(np.argmax(llm_i["acts"][j]))].argmax() == 2]
    pool = top_ok if top_ok else cand
    print("C1 候选 %d 个，其中最强规则指向 Dropout 的 %d 个" % (len(cand), len(top_ok)))
    c1 = max(pool, key=lambda j: (n_act[j], llm_i["bel"][j][2]))
    out["C1"] = c1

    # C2: Enrolled(1)，flat argmax 错，但校准后对
    cal = json.load(open(os.path.join(ROOT, "results", "E3",
                                      "flat_llm_none_threshold_group_kfold_s0_f0",
                                      "metrics.json")))["calib_params"]["belief_weighted"]
    w1, w2, tl, th = cal["w1"], cal["w2"], cal["t_low"], cal["t_high"]
    bel = llm_f["bel"]
    s = w1 * bel[:, 1] + w2 * bel[:, 2]
    pred_cal = np.where(s >= th, 2, np.where(s <= tl, 0, 1))
    p_fl = bel.argmax(1)
    cand2 = [j for j in range(len(te)) if y[te[j]] == 1 and p_fl[j] != 1 and pred_cal[j] == 1]
    marg = np.minimum(s - tl, th - s)                 # 到 t_low / t_high 的较小距离
    c2 = max(cand2, key=lambda j: marg[j])            # 校准判定最稳的（不是贴边界的）
    out["C2"] = c2
    out["_calib"] = dict(w1=w1, w2=w2, t_low=tl, t_high=th,
                         acc_check=float((pred_cal == y[te]).mean()))

    # C3: 与 C1 同一学生，random 先验下预测错误
    p_r = rnd_f["bel"].argmax(1)
    out["C3"] = c1
    out["_c3_rand_ok"] = bool(p_r[c1] != y[te[c1]])

    # C5: UCI 697 Graduate 且 LLM 正确 且 >=3 规则
    out["C5"] = None
    try:
        import p2_uci697 as U
        import pandas as pd
        dfu = pd.read_csv(os.path.join(os.path.dirname(ROOT), "data", "uci697.csv"),
                          encoding="utf-8-sig")
        Xu = dfu[U.FEATS].to_numpy(float)
        yu = dfu["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2}).to_numpy()
        rules = U.build_rules("llm")
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        tr, te2 = list(skf.split(Xu, yu))[0]
        refs = U.refs_from(Xu[tr])
        mu = U.membership(Xu[te2], refs)
        beta_u = U.er_scores(mu, rules)
        pr = beta_u.argmax(1)
        # 真正被激活的规则数：alpha = ∏ μ > 0 的规则个数
        alpha_all = np.array([[mu[j, 0, a] * mu[j, 1, b] * mu[j, 2, c]
                               for a in range(3) for b in range(3) for c in range(3)]
                              for j in range(mu.shape[0])])
        nact = (alpha_all > 1e-12).sum(1)
        cand5 = [j for j in range(len(te2)) if yu[te2[j]] == 2 and pr[j] == 2 and nact[j] >= 3]
        print("C5 候选数 %d（激活规则 >=3 的 Graduate 且判对）" % len(cand5))
        out["C5"] = (cand5, te2, Xu, yu, refs, mu, beta_u, rules,
                     max(cand5, key=lambda j: (nact[j], beta_u[j][2])), nact, alpha_all)
    except Exception as e:
        print("C5 选取失败:", e)

    # C4: 锚定后 |Δβ| 最大的规则
    best = None
    rs0 = get_ruleset("llm", 42)
    ST0 = setup("flat", "llm")
    beta0 = np.asarray(ST0["model"].beta0)
    cands = sorted(glob.glob(os.path.join(ROOT, "results_d050", "single", "*", "predictions.npz")))
    print("C4 扫描 %d 个锚定 run" % len(cands))
    for f in cands:
        d = np.load(f, allow_pickle=True)
        b = np.asarray(d["beta"])
        if beta0 is None or b.shape != beta0.shape:
            continue
        db = np.abs(b - beta0).mean(1)
        i = int(np.argmax(db))
        if best is None or db[i] > best[0]:
            best = (float(db[i]), f, i, b, beta0)
    out["C4"] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-pick", action="store_true")
    args = ap.parse_args()
    os.makedirs(CASES, exist_ok=True)
    P = pick()
    print("C1 test-j =", P["C1"], "| C2 =", P["C2"], "| C3 =", P["C3"])
    print("校准参数", {k: round(v, 4) for k, v in P["_calib"].items()})
    print("C3 random 是否判错:", P["_c3_rand_ok"])
    if P["C4"]:
        print("C4 最大 Δβ = %.4f 来自 %s 规则 #%d" % (P["C4"][0], os.path.basename(os.path.dirname(P["C4"][1])), P["C4"][2]))
    if P["C5"]:
        print("C5 选中 UCI j =", P["C5"][8])
    if args.print_pick:
        return

    # ---- 写 C1 / C2 / C3 ----
    for name, arch, rules, j in [("case1", "ibrnet", "llm", P["C1"]),
                                 ("case2", "flat", "llm", P["C2"]),
                                 ("case3", "flat", "random", P["C3"])]:
        st = setup(arch, rules)
        c = make_case(st, j)
        c["case"] = name.upper()
        if name == "case2":
            cal = P["_calib"]
            b = np.asarray(st["bel"][j])
            s = cal["w1"] * b[1] + cal["w2"] * b[2]
            pred_cal = 2 if s >= cal["t_high"] else (0 if s <= cal["t_low"] else 1)
            c["calibration"] = dict(
                rule="s = %.2f*beta_M + %.2f*beta_S; S if s>=t_high, N if s<=t_low, else M"
                     % (cal["w1"], cal["w2"]),
                w1=cal["w1"], w2=cal["w2"], t_low=round(cal["t_low"], 6),
                t_high=round(cal["t_high"], 6), risk_score=round(float(s), 6),
                argmax_prediction=CLS[int(np.argmax(b))], calibrated_prediction=CLS[int(pred_cal)],
                changed=bool(int(pred_cal) != int(np.argmax(b))))
        if name == "case3":
            c["same_student_as"] = "OULAD#%d (case1)" % int(st["te"][j])
        p = os.path.join(CASES, "%s_trace.json" % name)
        json.dump(c, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote", p, os.path.getsize(p), "bytes | pred", c["predicted"], "true", c["true_label"],
              "| n_act", c["n_activated"], "| match_npz", c["fusion"]["match_npz"])

    # ---- C4：规则级 β 改写 ----
    if P["C4"]:
        db, f, i, b, b0 = P["C4"]
        r = rule_view(get_ruleset("llm", 42), i)
        c4 = dict(case="CASE4", kind="rule-level beta rewrite under anchoring",
                  source=os.path.relpath(f, ROOT), rule_index=i,
                  rule=r, beta_before=[round(float(v), 6) for v in b0[i]],
                  beta_after=[round(float(v), 6) for v in b[i]],
                  delta=[round(float(v), 6) for v in (b[i] - b0[i])],
                  mean_abs_delta=round(float(db), 6),
                  d_beta_run=round(float(np.abs(b - b0).mean()), 6))
        p = os.path.join(CASES, "case4_trace.json")
        json.dump(c4, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote", p, os.path.getsize(p), "bytes | rule", r["rule_id"], "| dβ", round(db, 4))

    # ---- C5：UCI 697 ----
    if P["C5"]:
        cand5, te2, Xu, yu, refs, mu, beta_u, rules, j, nact5, alpha_all = P["C5"]
        import p2_uci697 as U
        rl = rules
        alpha = alpha_all[j]
        order = [int(k) for k in np.argsort(-alpha) if alpha[k] > 1e-12][:8]
        prev = np.array([1 / 3, 1 / 3, 1 / 3])
        steps = []
        for n, k in enumerate(order, 1):
            sub = order[:n]
            w = alpha[sub] / alpha[sub].sum()
            bel = _er_sub(mu[j], rl, sub)
            cur = bel[0]
            steps.append(dict(step=n, rule_index=k, alpha=round(float(alpha[k]), 6),
                              belief_after=[round(float(v), 6) for v in cur],
                              delta_vs_prev=[round(float(a_ - b_), 6) for a_, b_ in zip(cur, prev)],
                              ignorance=round(float(1 - cur.sum()), 6)))
            prev = cur
        b_norm = _er_sub(mu[j], rl, list(range(len(rl))))[0]
        c5 = dict(case="CASE5", sample_id="UCI697#%d" % int(te2[j]),
                  dataset="UCI 697", split="stratified 5-fold, seed 0, fold 0",
                  true_label=U.CLASSES[int(yu[te2[j]])], true_code=int(yu[te2[j]]),
                  predicted=U.CLASSES[int(beta_u[j].argmax())],
                  predicted_code=int(beta_u[j].argmax()),
                  correct=bool(beta_u[j].argmax() == yu[te2[j]]),
                  n_activated=int(nact5[j]),
                  features=[dict(feature=U.SHORT[t], cn=U.FEATS[t],
                                 value=round(float(Xu[te2[j], t]), 4),
                                 refs=[round(float(v), 4) for v in refs[t]],
                                 level=U.LEVELS[int(np.argmax(mu[j, t]))],
                                 mu=[round(float(v), 4) for v in mu[j, t]]) for t in range(3)],
                  rules=[dict(rule_id=rl[k]["rule_id"], text=rl[k]["text"], levels=rl[k]["levels"],
                              belief=[round(float(v), 6) for v in rl[k]["belief"].values()],
                              theta=1.0, alpha=round(float(alpha[k]), 6),
                              rationale=rl[k]["rationale"],
                              contributions={c: steps[[s_["rule_index"] for s_ in steps].index(k)]["delta_vs_prev"][ci]
                                             for ci, c in enumerate(U.CLASSES)})
                         for k in order],
                  fusion=dict(method="single-level ER, 27 rules", steps=steps,
                              final_belief=[round(float(v), 6) for v in b_norm],
                              final_prediction=U.CLASSES[int(b_norm.argmax())],
                              raw_er_norm=round(float(np.linalg.norm(beta_u[j])), 3),
                              argmax_matches_raw=bool(b_norm.argmax() == beta_u[j].argmax())))
        p = os.path.join(CASES, "case5_trace.json")
        json.dump(c5, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote", p, os.path.getsize(p), "bytes | pred", c5["predicted"], "| n_act", c5["n_activated"])


if __name__ == "__main__":
    main()
