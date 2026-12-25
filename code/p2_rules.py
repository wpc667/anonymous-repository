"""p2_rules.py — paper2 规则层：LLM 规则先验加载、三道校验、对照先验生成。

职责：
  1. 加载用户包 llm_rules.json（108 条 LLM 规则 = 4 组 × 27 全组合 + 9 条专家基线表），
     解析为统一 canonical 格式；
  2. 三道校验（对应创新方案 §3.2 的硬门槛，本实现给出可执行定义）：
     V1 结构校验：前件属性数 ≤3、档位 ∈ {0,1,2}、属性属于本组、每组 27 个档位组合完备；
     V2 信念归一化：Σβ + β_D = 1（用户包口径：belief 之和 ∈ [0.83,0.94]，差额为显式
        ignorance 字段）。Σβ>1 的投影回单纯形；Σβ+β_D≠1 的补足 β_D 并记录；
     V3 前件合法性：前件属性都在 FEATURES 中；每属性参考状态（P10/P50/P90）有限且严格递增；
  3. 生成对照先验：
     - random  ：前件结构、θ、δ、ignorance 与 LLM 先验完全一致，仅后件信念
                 β ~ Dirichlet(1,1,1)·(1−β_D)（隔离"信念内容质量"单因素）；
     - uniform ：β = (1−β_D)/3 均匀信念，其余同 LLM 先验（"无信息先验"下界）；
     - expert  ：用户包 baseline_brb 的 9 条 2 属性专家表（创新方案未另定义专家规则，
                 以包内示范案例专家表为准）。
  4. 输出 canonical JSON + 校验报告。

[ASSUMPTION A-RULE-1] 信念归一化口径：指令文字写"每条规则 β 之和为 1"，但用户包实际
  口径是 Σβ = 1 − β_D（ignorance 单独成字段，如 R001: 0.0806+0.2816+0.5528=0.915,
  ignorance=0.085，合计 1.0）。ER 推理依赖该口径（差额即无知度），强行归一到 1 会
  抹掉无知度信息。本实现按"Σβ + β_D = 1"校验，保留包口径。

[ASSUMPTION A-RULE-2] 随机先验只随机化后件信念（Dirichlet(1,1,1) 乘 (1−β_D)），
  θ/δ/ignorance/前件全部保留先验值。这样 random vs llm 是"同为结构化先验、仅信念
  内容不同"的单因素对照；若把 θ/δ 也随机化（昨日 F 组做法），多个因素同时变化，
  无法归因。ignorance 保留的理由同上（保持 ER 无知度结构一致）。

[ASSUMPTION A-RULE-3] CiR（规则间冲突系数）公式不在用户包中（llm_rules.json 的
  validation.cir = {} 空字典），包内报告的 CiR=0.8167 无法复算。优化阶段的 CiR
  软下限按指令采用代理约束："每条规则至少一个类别 β ≥ 0.5 的规则占比"，
  详见 p2_optim.py [ASSUMPTION A-OPT-3]。

输入：paper2/LLMINRNET/LLM-IBRNet/llm_rules.json
输出：paper2/data/p2_rules_parsed.json、p2_rules_random_{seed}.json、
      p2_rules_uniform.json、p2_rules_expert.json、p2_rules_validation.md
依赖：numpy（随机数）、json（不依赖 torch）
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "LLMINRNET", "LLM-IBRNet")
OUTDIR = os.path.join(HERE, "..", "data")
STATES = ["N", "M", "S"]
GROUP_NAME_MAP = {
    "X₁ 行为投入组": "X1", "X₂ 学业成绩组": "X2",
    "X₃ 资源使用组": "X3", "X₄ 社交互动组": "X4",
}


class Rule:
    """一条 canonical 规则。antecedent: {feature: level(0/1/2)}；belief: [βN,βM,βS]。"""

    __slots__ = ("rule_id", "group", "antecedent", "belief", "ignorance", "theta",
                 "pattern", "contradictory")

    def __init__(self, rule_id, group, antecedent, belief, ignorance, theta,
                 pattern=None, contradictory=None):
        self.rule_id = rule_id
        self.group = group
        self.antecedent = dict(antecedent)
        self.belief = np.asarray(belief, dtype=np.float64)
        self.ignorance = float(ignorance)
        self.theta = float(theta)
        self.pattern = pattern
        self.contradictory = contradictory

    def to_dict(self):
        return {"rule_id": self.rule_id, "group": self.group,
                "antecedent": self.antecedent, "belief": self.belief.tolist(),
                "ignorance": self.ignorance, "theta": self.theta,
                "pattern": self.pattern, "contradictory": self.contradictory}

    @classmethod
    def from_dict(cls, d):
        b = d["belief"]
        belief = [b[s] for s in STATES] if isinstance(b, dict) else list(b)
        return cls(d["rule_id"], d["group"], d["antecedent"], belief,
                   d.get("ignorance", 0.0), d.get("theta", 1.0),
                   d.get("pattern"), d.get("contradictory"))


class RuleSet:
    """canonical 规则集。分层先验有 groups（4×27）；expert 先验只有 baseline（9 条平铺）。"""

    def __init__(self, source, groups=None, baseline=None, seed=None):
        self.source = source          # llm | random | uniform | expert
        self.groups = groups or {}    # {"X1": {"features": [...], "delta": [3], "rules": [Rule×27]}}
        self.baseline = baseline      # expert 模式下的 9 条平铺规则
        self.seed = seed

    # ---------- 序列化 ----------
    def to_dict(self):
        out = {"source": self.source, "seed": self.seed, "states": STATES}
        if self.groups:
            out["groups"] = {k: {"features": v["features"], "delta": list(v["delta"]),
                                 "rules": [r.to_dict() for r in v["rules"]]}
                             for k, v in self.groups.items()}
        if self.baseline:
            out["baseline"] = [r.to_dict() for r in self.baseline]
        return out

    @classmethod
    def from_dict(cls, d):
        groups = None
        if "groups" in d:
            groups = {k: {"features": v["features"], "delta": np.asarray(v["delta"]),
                          "rules": [Rule.from_dict(r) for r in v["rules"]]}
                      for k, v in d["groups"].items()}
        baseline = [Rule.from_dict(r) for r in d["baseline"]] if d.get("baseline") else None
        return cls(d["source"], groups, baseline, d.get("seed"))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    # ---------- 参数视图（优化器/推理器共用） ----------
    def flat_rules(self):
        """108 条规则按组序摊平（ibrnet 与 flat 共用同一组规则值，保证对照只差结构）。"""
        rules = []
        for k in ["X1", "X2", "X3", "X4"]:
            rules.extend(self.groups[k]["rules"])
        return rules

    def group_keys(self):
        return ["X1", "X2", "X3", "X4"]

    def beta_matrix(self):
        """(108, 3) 按组序摊平的信念矩阵。"""
        return np.stack([r.belief for r in self.flat_rules()])

    def theta_vector(self):
        return np.asarray([r.theta for r in self.flat_rules()])

    def delta_vector(self):
        """(12,) 组级属性权重，按组序。"""
        return np.concatenate([np.asarray(self.groups[k]["delta"]) for k in self.group_keys()])

    # ---------- 对照先验 ----------
    def random_beliefs(self, seed):
        """同结构、仅后件信念随机化：β ~ Dirichlet(1,1,1)·(1−β_D)。见 [ASSUMPTION A-RULE-2]。"""
        rng = np.random.RandomState(seed)
        new = RuleSet.from_dict(self.to_dict())
        new.source, new.seed = "random", seed
        for k in new.group_keys():
            for r in new.groups[k]["rules"]:
                mass = max(1e-6, 1.0 - r.ignorance)
                r.belief = rng.dirichlet([1.0, 1.0, 1.0]) * mass
        return new

    def uniform_beliefs(self):
        """同结构、均匀信念：β = (1−β_D)/3。"""
        new = RuleSet.from_dict(self.to_dict())
        new.source, new.seed = "uniform", None
        for k in new.group_keys():
            for r in new.groups[k]["rules"]:
                r.belief = np.full(3, (1.0 - r.ignorance) / 3.0)
        return new


def load_package(path=None):
    """读用户包 llm_rules.json -> (RuleSet(llm), RuleSet(expert), meta)。"""
    path = path or os.path.join(PKG, "llm_rules.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    deltas = d["prior_config"]
    feats = {
        "X₁ 行为投入组": ["x1_clicks_wk", "x1_active_wk", "x1_coverage"],
        "X₂ 学业成绩组": ["x2_score", "x2_tma", "x2_rank"],
        "X₃ 资源使用组": ["x3_content", "x3_resource", "x3_revisit"],
        "X₄ 社交互动组": ["x4_forum", "x4_forum_ratio", "x4_forum_days"],
    }
    by_group = {}
    for r in d["rules"]:
        by_group.setdefault(r["group"], []).append(r)
    groups = {}
    for gname, rules in by_group.items():
        k = GROUP_NAME_MAP[gname]
        groups[k] = {
            "features": feats[gname],
            "delta": np.asarray([deltas[gname]["delta"][f] for f in feats[gname]]),
            "rules": [Rule.from_dict(r) for r in rules],
        }
    llm = RuleSet("llm", groups=groups)
    expert = RuleSet("expert", baseline=[Rule.from_dict(r) for r in d["baseline_brb"]])
    return llm, expert, d


# ---------------- 三道校验 ----------------

def validate(rs, feature_refs=None, feature_names=None):
    """对 RuleSet 执行三道校验。feature_refs: {feature: (L,M,H)}（V3 用）。
    返回 report dict（可序列化）。"""
    rep = {"source": rs.source, "V1_structural": [], "V2_normalization": [],
           "V3_antecedent": {}, "n_rules": 0, "pass": True}
    rules = rs.flat_rules() if rs.groups else (rs.baseline or [])
    rep["n_rules"] = len(rules)

    # V1 结构
    if rs.groups:
        for k in rs.group_keys():
            rs_ = rs.groups[k]["rules"]
            combos = {tuple(sorted(r.antecedent.items())) for r in rs_}
            rep["V1_structural"].append({
                "group": k, "n_rules": len(rs_),
                "unique_combos": len(combos),
                "complete_27": len(combos) == 27,
                "max_attrs_ok": all(len(r.antecedent) <= 3 for r in rs_),
                "levels_ok": all(all(0 <= v <= 2 for v in r.antecedent.values()) for r in rs_),
            })
    for r in rules:
        if len(r.antecedent) > 3 or any(not (0 <= v <= 2) for v in r.antecedent.values()):
            rep["pass"] = False
            rep["V1_structural"].append({"rule_id": r.rule_id, "FAIL": "前件非法"})

    # V2 归一化：Σβ + β_D = 1
    n_proj, n_fix_d = 0, 0
    for r in rules:
        s = float(r.belief.sum())
        if s > 1.0 + 1e-9:                      # Σβ>1 -> 单纯形投影
            r.belief = r.belief / s
            n_proj += 1
        tot = float(r.belief.sum()) + r.ignorance
        if abs(tot - 1.0) > 1e-6:               # 补足/压缩 ignorance
            r.ignorance = max(0.0, 1.0 - float(r.belief.sum()))
            n_fix_d += 1
    rep["V2_normalization"] = {
        "n_rules": len(rules), "n_projected_simplex": n_proj, "n_ignorance_adjusted": n_fix_d,
        "max_abs_total_err": float(max(abs(float(r.belief.sum()) + r.ignorance - 1.0)
                                       for r in rules)),
        "note": "用户包口径 Σβ = 1 − β_D（见 [ASSUMPTION A-RULE-1]）",
    }
    if rep["V2_normalization"]["max_abs_total_err"] > 1e-6:
        rep["pass"] = False

    # V3 前件合法性
    if feature_names is not None:
        unknown = sorted({f for r in rules for f in r.antecedent if f not in feature_names})
        rep["V3_antecedent"]["unknown_features"] = unknown
        if unknown:
            rep["pass"] = False
    if feature_refs is not None:
        bad_refs = []
        for f, q in feature_refs.items():
            if not np.all(np.isfinite(q)) or not (q[0] < q[1] < q[2]):
                bad_refs.append(f)
        rep["V3_antecedent"]["bad_reference_states"] = bad_refs
        if bad_refs:
            rep["pass"] = False
    rep["V3_antecedent"]["n_features_used"] = len({f for r in rules for f in r.antecedent})
    return rep


def cir_proxy(rs):
    """CiR 代理约束（指令给定）：每条规则至少一个类别 β ≥ 0.5 的规则占比。
    [ASSUMPTION A-RULE-3]：包内 CiR 公式缺失（validation.cir={}），0.8167 不可复算。"""
    rules = rs.flat_rules() if rs.groups else (rs.baseline or [])
    ok = [bool(r.belief.max() >= 0.5) for r in rules]
    return float(np.mean(ok)), ok


def write_validation_md(reports, path):
    lines = ["# p2_rules 校验报告（三道校验 + CiR 代理）", ""]
    for rep in reports:
        lines.append(f"## 规则集: {rep['source']}（{rep['n_rules']} 条）")
        lines.append(f"- 总体通过: {'PASS' if rep['pass'] else 'FAIL'}")
        lines.append(f"- V1 结构校验: {json.dumps(rep['V1_structural'], ensure_ascii=False)}")
        lines.append(f"- V2 归一化校验: {json.dumps(rep['V2_normalization'], ensure_ascii=False)}")
        lines.append(f"- V3 前件合法性: {json.dumps(rep['V3_antecedent'], ensure_ascii=False)}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="paper2 规则层：解析 + 校验 + 对照先验")
    ap.add_argument("--random-seeds", default="0,1,2,3,4,42")
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    llm, expert, meta = load_package()
    print(f"[rules] LLM 先验: {len(llm.flat_rules())} 条（4 组 × 27）| "
          f"专家基线: {len(expert.baseline)} 条")

    llm.save(os.path.join(OUTDIR, "p2_rules_parsed.json"))
    expert.save(os.path.join(OUTDIR, "p2_rules_expert.json"))
    llm.uniform_beliefs().save(os.path.join(OUTDIR, "p2_rules_uniform.json"))

    # 参考状态（全量 P10/P50/P90）仅用于 V3 合法性检查（合理范围/严格递增）
    from p2_data import FEATURES, load_or_build
    df = load_or_build()
    X = df[FEATURES].values.astype(np.float64)
    refs = {f: np.percentile(X[:, i], [10, 50, 90]) for i, f in enumerate(FEATURES)}

    reports = []
    rs_rand = {}
    for s in [int(x) for x in args.random_seeds.split(",")]:
        r = llm.random_beliefs(s)
        r.save(os.path.join(OUTDIR, f"p2_rules_random_{s}.json"))
        rs_rand[s] = r
    for name, rs in [("llm", llm), ("uniform", llm.uniform_beliefs()),
                     ("expert", expert)] + [(f"random_{s}", rs_rand[s]) for s in sorted(rs_rand)]:
        reports.append(validate(rs, feature_refs=refs, feature_names=FEATURES))
    cir_llm, _ = cir_proxy(llm)
    cir_rand, _ = cir_proxy(rs_rand[42])
    cir_uni, _ = cir_proxy(llm.uniform_beliefs())
    print(f"[rules] CiR 代理（max β≥0.5 占比）: llm={cir_llm:.4f} "
          f"random_42={cir_rand:.4f} uniform={cir_uni:.4f}")
    print(f"[rules] 包内自报 CiR=0.8167（公式缺失，不可复算）；包内一次通过率=0.7685")
    write_validation_md(reports, os.path.join(OUTDIR, "p2_rules_validation.md"))
    print("[rules] 校验报告 ->", os.path.join(OUTDIR, "p2_rules_validation.md"))
    for rep in reports:
        print(f"  {rep['source']:<12} pass={rep['pass']} V2={rep['V2_normalization']['max_abs_total_err']:.2e}")


if __name__ == "__main__":
    main()
