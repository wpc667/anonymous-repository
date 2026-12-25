"""LLM-BRB 官方框架的独立规则生成模块（复现 Xu et al., AAAI-26 Bridge）。

论文：An LLM-Assisted Belief Rule Base Model for Explainable Decision
Classification（Lixian Xu, Jun Liu, Aftab Ali, Li Zou, Dehu Yu, Peng Shi；
AAAI 2026 Bridge / LMReasoning，OpenReview id=WweC3FmjNF，CC BY 4.0）。

依据论文公开框架描述复现的要素：
  - LLM 作为**语义推理代理**：对连续属性做语义划分（low/medium/high），
    自动生成 IF-THEN 信念规则先验 R₀（论文的 LLM-assisted rule generation
    数学定义）；规则形如 Eq.(1)：
      R_k: IF (U_1 is A_1^k ∧ ... ∧ U_T is A_T^k)
           THEN {(D_1,β_1^k),...,(D_N,β_N^k)}，带规则权重 θ_k 与属性权重 δ_i；
  - **五模块提示词结构**：角色定义 / 任务描述 / 操作要求 / 输出格式 / 示例；
  - **信念归一化**：∑_j β_j^k = 1（completeness constraint）；
  - **规则权重归一化范围**：θ_k ∈ [0,1]；
  - 语义一致性约束（论文 Eq.(11)-(12)）在 `semantic_consistency.py`：
      Sim(R_p,R_q) > δ ⇒ ||β_p − β_q||₂ ≤ ε(δ)，ε(δ) 为相似度的单调递减函数。

与诊断版（brb/llm/rule_generator.py）的差异：本模块按论文五模块结构构建
prompt 并做显式的后处理校验；诊断版 prompt 更短、无输出格式/示例模块。
"""
import json
import os
import time

import numpy as np

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "results")

LEVELS = ["low", "medium", "high"]
ANY = "ANY"


# ---------------------------------------------------------------- 五模块 prompt
def build_official_prompt(dataset_meta, n_rules=10, n_levels=3):
    """按论文五模块结构构建规则生成 prompt。

    模块 1 角色定义 / 模块 2 任务描述 / 模块 3 操作要求 /
    模块 4 输出格式 / 模块 5 示例。
    """
    feats = list(dataset_meta.get("feature_names", []))
    ranges = dataset_meta.get("feature_ranges", {})
    label_desc = dataset_meta.get("label_desc", "class label")
    out_names = list(dataset_meta.get("out_names", []))
    levels = LEVELS[:n_levels] if n_levels <= 3 else LEVELS
    lv_str = "/".join(levels)
    rng_lines = "\n".join(
        f"  - {f}（值域 {tuple(round(float(v), 3) for v in ranges.get(f, [0, 1]))}）"
        for f in feats)
    n_out = len(out_names)

    # 模块 1：角色定义
    role = (
        "You are an expert knowledge engineer and statistician acting as a "
        "domain expert responsible for reasoning under uncertainty. Your job "
        "is to generate belief distributions and structure IF-THEN rules in "
        "the canonical Belief Rule Base (BRB) format for an educational "
        "decision-support task.")

    # 模块 2：任务描述
    task = (
        f"\nTask: construct a prior belief rule base for predicting "
        f"{label_desc}.\n"
        f"Antecedent attributes and observed ranges:\n{rng_lines}\n"
        f"Requirements on structure:\n"
        f"  - Decompose EACH continuous attribute into {n_levels} linguistic "
        f"terms ({lv_str}); you may also use ANY as a wildcard when an "
        f"attribute is irrelevant to a rule.\n"
        f"  - Generate exactly {n_rules} IF-THEN rules covering the "
        f"important decision logic (not the full combinatorial grid).\n"
        f"  - For each rule, assign a belief distribution over the "
        f"{n_out} outcome levels ({', '.join(out_names)}) expressing the "
        f"extent to which each outcome is believed given the antecedent.\n"
        f"  - Assign each rule an initial weight in [0,1] reflecting your "
        f"confidence in that rule.")

    # 模块 3：操作要求
    ops = (
        "\nOperating requirements (mathematical validity):\n"
        f"  - Completeness: for every rule, the belief degrees must sum to "
        f"exactly 1 (sum_j beta_j^k = 1).\n"
        f"  - Rule weights theta_k must lie in the normalized range [0,1].\n"
        f"  - Follow the canonical BRB syntax so the rules are directly "
        f"compatible with the Evidence Reasoning (ER) framework.\n"
        f"  - Semantic continuity: rules with semantically similar "
        f"antecedents should have similar belief distributions.\n"
        f"  - Use domain reasoning about education (study behaviour, prior "
        f"attainment, engagement), not arbitrary numbers.")

    # 模块 4：输出格式（按论文 Eq.(1) 规则要素：前件 / 后件信念 / 权重，
    # 不含 rationale——论文规则格式无此字段，且节省输出 token）
    fmt = (
        "\nOutput format: respond with JSON ONLY, no markdown fences, no "
        "commentary. Use this exact schema:\n"
        '{"rules": [{"rule_id": 1, '
        '"antecedent": {"<attribute name>": "<low|medium|high|ANY>", ...}, '
        '"consequent": {"' + '": p1, "'.join(out_names) + '": p' + str(n_out)
        + '}, "weight": 0.8}]}')

    # 模块 5：示例
    f0 = feats[0] if feats else "attribute_1"
    ex_ant = {f0: levels[0]}
    for f in feats[1:]:
        ex_ant[f] = ANY
    ex_bel = {"p": round(1.0 / n_out, 4) for p in out_names}
    ex_bel[out_names[0]] = round(min(0.9, 1.0 / n_out + 0.3), 4)
    tot = sum(ex_bel.values())
    ex_bel = {k: round(v / tot, 4) for k, v in ex_bel.items()}
    example = (
        "\nExample of ONE rule (illustrative only, do not copy it):\n"
        + json.dumps({"rules": [{"rule_id": 1,
                                 "antecedent": ex_ant,
                                 "consequent": ex_bel,
                                 "weight": 0.8}]},
                     ensure_ascii=False, separators=(",", ":")))

    return role + task + ops + fmt + example


# ---------------------------------------------------------------- 后处理校验
def validate_and_fix(rules, feats, class_keys, levels=LEVELS):
    """后处理：信念归一化（∑β=1）、权重 ∈[0,1]、前件合法性。

    返回 (fixed_rules, report)。不做静默修改——所有修正都记入 report。
    """
    feats_norm = {f: f for f in feats}
    rep = dict(n_raw=len(rules), n_kept=0, n_renormalized=0,
               n_weight_clipped=0, n_ant_fixed=0, n_dropped=0,
               n_unknown_attr=0, n_bad_level=0, n_bad_consequent=0)
    out = []
    for r in rules:
        if not isinstance(r, dict):
            rep["n_dropped"] += 1
            continue
        ant = r.get("antecedent") or {}
        new_ant = {}
        for f, v in ant.items():
            fk = feats_norm.get(f)
            if fk is None:                    # 未知属性 -> ANY
                new_ant[f] = ANY
                rep["n_unknown_attr"] += 1
                rep["n_ant_fixed"] += 1
                continue
            v = str(v).strip().lower()
            if v not in levels and v != ANY.lower():
                new_ant[fk] = ANY
                rep["n_bad_level"] += 1
                rep["n_ant_fixed"] += 1
            else:
                new_ant[fk] = "ANY" if v == "any" else v
        for f in feats:                        # 补齐缺失属性为 ANY
            new_ant.setdefault(f, ANY)
        con = r.get("consequent") or {}
        bel = {}
        ok = True
        for k in class_keys:
            try:
                bel[k] = max(0.0, float(con.get(k, 0.0)))
            except (TypeError, ValueError):
                bel[k] = 0.0
                ok = False
        s = sum(bel.values())
        if s <= 0 or not ok:
            rep["n_bad_consequent"] += 1
            bel = {k: 1.0 / len(class_keys) for k in class_keys}
        elif abs(s - 1.0) > 1e-6:
            bel = {k: v / s for k, v in bel.items()}
            rep["n_renormalized"] += 1
        try:
            w = float(r.get("weight", 0.8))
        except (TypeError, ValueError):
            w = 0.8
        if not (0.0 <= w <= 1.0):
            w = float(np.clip(w, 0.0, 1.0))
            rep["n_weight_clipped"] += 1
        out.append(dict(rule_id=len(out) + 1, antecedent=new_ant,
                        consequent=bel, weight=w,
                        rationale=str(r.get("rationale", ""))[:300]))
        rep["n_kept"] += 1
    return out, rep


def generate_official_rules(ds_key, n_rules=10, n_levels=3,
                            provider="mimo", model=None, use_cache=True,
                            save=True, verbose=True):
    """生成 LLM-BRB 官方框架的规则先验 R₀，落盘 results/llm_brb_official_rules.json。"""
    from brb.datasets import load
    from brb.llm.api_client import LLMClient
    from brb.llm.rule_generator import default_dataset_meta
    d = load(ds_key)
    meta = default_dataset_meta(d, ds_key=ds_key,
                                group_desc="17 academic courses"
                                if ds_key == "dropout_cls" else "grouping axis",
                                label_names=(None if d["task"] != "cls" else
                                             _label_names(ds_key)))
    feats = [str(f) for f in meta["feature_names"]]
    class_keys = [str(k) for k in meta["out_names"]]
    prompt = build_official_prompt(meta, n_rules=n_rules, n_levels=n_levels)
    cl = LLMClient(provider, model=model, verbose=verbose)
    t0 = time.time()
    try:
        obj, _ = cl.chat_json(prompt, temperature=0.0, max_tokens=6144)
    except Exception as e:                       # noqa: BLE001
        if provider == "mimo":                   # 限流时回退 flash
            if verbose:
                print(f"  [official] mimo 失败({e})，回退 agnes-3.0-flash")
            cl = LLMClient("agnes", model="agnes-3.0-flash", verbose=verbose)
            obj, _ = cl.chat_json(prompt, temperature=0.0, max_tokens=6144)
        else:
            raise
    rules_raw = (obj or {}).get("rules", [])
    rules, rep = validate_and_fix(rules_raw, feats, class_keys,
                                  levels=LEVELS[:n_levels])
    payload = dict(ts=time.time(), ds=ds_key, provider=cl.provider,
                   model=cl.model, n_rules=len(rules), rules=rules,
                   info=dict(prompt_modules=5, n_levels=n_levels,
                             n_requested=n_rules, latency_s=round(
                                 time.time() - t0, 1)),
                   stats=rep, meta=dict(feature_names=feats,
                                        out_names=class_keys,
                                        label_desc=meta["label_desc"]))
    if save:
        path = os.path.join(RES, "llm_brb_official_rules.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        if verbose:
            print(f"  [official] {len(rules)} 条规则 -> {path}  校验: {rep}")
    return payload


def _label_names(ds_key):
    return {"dropout_cls": ["Dropout", "Enrolled", "Graduate"]}.get(ds_key)


def load_official_rules(path=None):
    path = path or os.path.join(RES, "llm_brb_official_rules.json")
    return json.load(open(path, encoding="utf-8"))


def official_prior(ds_key, rules=None):
    """把官方规则转为 BRB 的 (beta, cov) 先验（复用 rule_generator 的映射）。"""
    from brb.llm.rule_generator import LLMBRB, default_dataset_meta
    from brb.datasets import load
    if rules is None:
        rules = load_official_rules()["rules"]
    d = load(ds_key)
    meta = default_dataset_meta(d, ds_key=ds_key,
                                group_desc="17 academic courses"
                                if ds_key == "dropout_cls" else "grouping axis",
                                label_names=_label_names(ds_key))
    lg = LLMBRB(seed=0, verbose=False)
    nb = lg._normalize_beliefs(rules, [0., 1., 2.], _label_names(ds_key))
    beta, cov, _ = lg._to_brb_format(nb, [3, 3, 3], 3, [0., 1., 2.],
                                     meta=meta)
    return np.asarray(beta, float), np.asarray(cov, bool)


if __name__ == "__main__":
    p = generate_official_rules("dropout_cls")
    print(json.dumps(p["stats"], ensure_ascii=False))
    for r in p["rules"][:3]:
        print(json.dumps(r, ensure_ascii=False))
