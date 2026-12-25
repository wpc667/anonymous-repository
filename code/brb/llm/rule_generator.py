"""路径 A：LLM 辅助的 BRB 规则先验生成。

核心思路
--------
传统 BRB 的可训练参数是 ``theta``(规则权重)、``delta``(属性权重)、
``beta``(规则 × 输出参考值的信念分布)。三者的初始化目前都是
**与数据语义无关的**（均匀 / 分位数）。LLM 的介入点是给 ``beta`` 提供
一个**语义先验**：把 LLM 生成的 IF-THEN 规则映射成 ``beta`` 的初始值，
再由 CMA-ES 在同一优化路径上继续训练。这样：

- 后续代码（CMA-ES、LODO 划分、评估）完全复用，不引入新的训练分支；
- "LLM 是否更有用"被归约为一个**初始化质量**问题，可与"随机初始化
  相同数量规则"（条件 D）做干净对照，排除"规则条数"的解释。

规则索引约定（与 ``brb/core.py`` 一致）
--------------------------------------
``rule_idx = itertools.product(*[range(J_i)])``，故规则 r 的前件为
``(j_0, ..., j_{M-1})``，编码 ``r = Σ j_i * stride[i]``，
``stride[i] = Π_{k>i} J_k``（最后一个属性变化最快）。

LLM 规则中的 ``ANY`` 表示该属性不受约束，映射时展开为全部参考值，
即一条 LLM 规则可能覆盖多条 BRB 规则（这些规则共享同一信念分布）。
"""
import itertools
import json
import os
import random

import numpy as np

from brb.llm.api_client import LLMClient

# 语言值 -> 参考值索引的常见表达（按 n_ref 长度取用）
_LEVEL_WORDS = {
    2: ["low", "high"],
    3: ["low", "medium", "high"],
    4: ["low", "medium", "high", "very high"],
    5: ["very low", "low", "medium", "high", "very high"],
}
_SYNONYMS = {
    "small": "low", "little": "low", "minor": "low", "weak": "low", "poor": "low",
    "first": "low", "bottom": "low", "l1": "low", "level1": "low", "0": "low",
    "mid": "medium", "middle": "medium", "moderate": "medium", "average": "medium",
    "normal": "medium", "second": "medium", "l2": "medium", "level2": "medium",
    "1": "medium",
    "large": "high", "big": "high", "major": "high", "strong": "high", "good": "high",
    "third": "high", "top": "high", "l3": "high", "level3": "high", "2": "high",
    "verylow": "very low", "veryhigh": "very high", "vlow": "very low",
    "vhigh": "very high", "extreme": "very high", "3": "very high",
    "4": "very high",
}


def parse_level(value, n_ref):
    """把 LLM 给出的语言值/序数/数字解析为参考值索引。失败返回 None。"""
    if value is None:
        return None
    s = str(value).strip().lower().replace("_", " ").replace("-", " ")
    if s in ("any", "*", "all", "none", ""):
        return "ANY"
    s = _SYNONYMS.get(s.replace(" ", ""), s)
    # 直接给数字索引
    try:
        iv = int(float(s))
        if 0 <= iv < n_ref:
            return iv
    except ValueError:
        pass
    words = _LEVEL_WORDS.get(n_ref, [f"level{i}" for i in range(n_ref)])
    for i, w in enumerate(words):
        if s == w or s.startswith(w):
            return i
    # 回退：LLM 常给出比 n_ref 更细的词（如 n_ref=3 时写 "very high"），
    # 用"包含核心词"的方式吸附到最近的等级，而不是直接判为解析失败。
    for i, w in enumerate(words):
        if w in s:
            return i
    # 再回退：更长的词表（n_ref<=4 时允许 5 档词表吸附）
    for cand in (5, 4, 3):
        ws = _LEVEL_WORDS.get(cand, [])
        for i, w in enumerate(ws):
            if s == w or s.startswith(w):
                return min(i, n_ref - 1)
    # 兜底：L1/L2/L3 形式
    for i in range(n_ref):
        if s in (f"l{i+1}", f"level{i+1}", f"ref{i+1}", f"grade{i+1}"):
            return i
    return None


def parse_consequent(beliefs, out_refs, out_names=None):
    """把后件信念分布解析为按 out_refs 顺序排列的向量。失败返回 None。"""
    names = out_names or [str(u) for u in out_refs]
    vec = np.zeros(len(out_refs), dtype=float)
    hit = False

    def key_to_idx(k):
        ks = str(k).strip().lower()
        for i, nm in enumerate(names):
            if ks == str(nm).strip().lower():
                return i
        try:  # 数值输出（回归）直接匹配最近的参考值
            v = float(ks)
            return int(np.argmin([abs(v - float(u)) for u in out_refs]))
        except ValueError:
            return None

    if isinstance(beliefs, dict):
        for k, v in beliefs.items():
            i = key_to_idx(k)
            if i is None:
                continue
            try:
                vec[i] += float(v)
            except (TypeError, ValueError):
                continue
            hit = True
    elif isinstance(beliefs, (list, tuple)) and len(beliefs) == len(out_refs):
        vec = np.asarray(beliefs, dtype=float)
        hit = True
    if not hit or not np.isfinite(vec).all():
        return None
    return vec


def _strides(J):
    s = [1] * len(J)
    acc = 1
    for i in range(len(J) - 1, -1, -1):
        s[i] = acc
        acc *= J[i]
    return s


class LLMBRB:
    """LLM 辅助的 BRB 规则生成器（路径 A）。"""

    def __init__(self, client=None, provider="mimo", model=None, seed=0,
                 verbose=True):
        self.client = client or LLMClient(provider=provider, model=model,
                                          verbose=verbose)
        self.seed = seed
        self.rng = random.Random(seed)
        self.verbose = verbose
        self.last_rules = None
        self.last_meta = None
        self.consistency = {}
        self._flash_client = None      # lazy：补丁/refine 用的快通道客户端

    @property
    def flash_client(self):
        """补丁/refine 调用的快通道：agnes-3.0-flash。

        理由：mimo-v2.6-pro 是推理型模型，单次 16-60s 且 429 限流严重
        （M2 首跑 17/17 失败、二跑卡在 320s 退避）；agnes-3.0-flash 实测
        1.1s 返回且无限流。结构化规则生成任务 flash 质量足够
        （冒烟测试返回 4 条语义合理的补丁规则）。
        """
        if self._flash_client is None:
            try:
                self._flash_client = LLMClient(provider="agnes",
                                               model="agnes-3.0-flash",
                                               verbose=self.verbose)
            except Exception:                          # noqa: BLE001
                self._flash_client = self.client       # 回退主客户端
        return self._flash_client

    # ---------- 1. 生成 ----------
    def build_initial_brb(self, dataset_meta, n_rules=10, extra=None):
        """调用 LLM 生成 n_rules 条初始规则。返回 (rules, raw_text)。"""
        rules, raw = self.client.generate_rules(dataset_meta, n_rules=n_rules,
                                                extra=extra)
        if rules is None:
            if self.verbose:
                print("[LLMBRB] JSON 解析失败，返回空规则集")
            rules = {"rules": []}
        rl = rules.get("rules", []) if isinstance(rules, dict) else []
        self.last_rules = rl
        self.last_meta = dataset_meta
        ok = self._check_consistency(rl)
        return rl, raw, ok

    # ---------- 2. 一致性检查 ----------
    def _check_consistency(self, rules):
        """检查：属性名合法、语言值可解析、信念度非负且近似和为 1。

        返回 dict(总数, 通过数, 各失败原因计数)。不做剔除，只做统计与修正标记。
        """
        meta = self.last_meta or {}
        feats = [str(f) for f in meta.get("feature_names", [])]
        n_ref = int(meta.get("n_ref", 3))
        out_refs = meta.get("consequent_refs", [])
        # 与 _to_brb_format 保持同一套属性名归一化口径（小写+去空格/下划线），
        # 否则 LLM 写 admission_grade 时这里报 bad_attr 而下游实际能用，
        # 一致性统计与实际转换脱节
        def _norm(s):
            return "".join(ch for ch in str(s).lower() if ch.isalnum())
        fmap = {_norm(f): f for f in feats}
        stat = dict(n=len(rules), n_pass=0, bad_attr=0, bad_level=0,
                    bad_belief=0, sum_violation=0)
        for rl in rules:
            ok = True
            ant = rl.get("antecedent", {}) or {}
            for a, lv in ant.items():
                std = fmap.get(_norm(a))
                if std is None:
                    stat["bad_attr"] += 1
                    ok = False
                    continue
                if parse_level(lv, n_ref) is None:
                    stat["bad_level"] += 1
                    ok = False
            bel = parse_consequent(rl.get("consequent", {}), out_refs,
                                   meta.get("out_names"))
            if bel is None:
                stat["bad_belief"] += 1
                ok = False
            else:
                if (bel < 0).any():
                    stat["bad_belief"] += 1
                    ok = False
                s = float(bel.sum())
                if s <= 0 or abs(s - 1.0) > 0.05:
                    stat["sum_violation"] += 1
            if ok:
                stat["n_pass"] += 1
        self.consistency = stat
        return stat

    # ---------- 3. 信念归一化 ----------
    @staticmethod
    def _normalize_beliefs(rules, out_refs, out_names=None):
        """对每条规则的后件做归一化（Σβ=1）。无法解析的规则被丢弃。

        返回 list[(antecedent, belief_vec, weight)]。
        """
        out = []
        for rl in rules:
            bel = parse_consequent(rl.get("consequent", {}), out_refs, out_names)
            if bel is None:
                continue
            bel = np.clip(np.asarray(bel, dtype=float), 0.0, None)
            s = bel.sum()
            if s <= 1e-12:
                bel = np.ones_like(bel) / len(bel)
            else:
                bel = bel / s
            w = rl.get("weight", 1.0)
            try:
                w = float(w)
            except (TypeError, ValueError):
                w = 1.0
            out.append((rl.get("antecedent", {}) or {}, bel,
                        float(np.clip(w, 0.0, 1.0))))
        return out

    # ---------- 4. 转 BRB 格式 ----------
    def _to_brb_format(self, norm_rules, J, N, out_refs, out_names=None,
                       meta=None):
        """把归一化后的规则映射为 beta 初始化矩阵 (L, N)。

        未覆盖的规则保持均匀分布 1/N（与默认初始化一致），
        因此 LLM 只改写了它显式提到的那些规则的信念。
        """
        L = int(np.prod(J))
        stride = _strides(list(J))
        covered = np.zeros(L, dtype=bool)
        feats = [str(f) for f in (meta or {}).get("feature_names", [])]
        # LLM 输出属性名时常变形（flash 会写 admission_grade、大小写不一），
        # 归一化后模糊匹配：小写+去空格/下划线/连字符
        def _norm(s):
            return "".join(ch for ch in str(s).lower() if ch.isalnum())
        fmap = {_norm(f): f for f in feats}
        # 多条 LLM 规则可能因 ANY 展开而命中同一条 BRB 规则。
        # 早期实现是"后者覆盖前者"（顺序依赖，不可复现），改为**按权重平均**：
        # 既消除顺序依赖，也让规则权重 weight 真正参与。
        acc = np.zeros((L, N), dtype=float)
        wsum = np.zeros(L, dtype=float)
        n_cov = 0
        for ant, bel, w in norm_rules:
            # 属性名归一化映射：LLM 写的任何变形都映射回标准特征名
            ant_std = {}
            for k, v in ant.items():
                ant_std[fmap.get(_norm(k), k)] = v
            levels = []
            for i, f in enumerate(feats):
                lv = parse_level(ant_std.get(f, "ANY"), J[i])
                if lv is None:            # 解析不了就当作不约束
                    lv = "ANY"
                levels.append(list(range(J[i])) if lv == "ANY" else [lv])
            for combo in itertools.product(*levels):
                r = int(sum(c * s for c, s in zip(combo, stride)))
                acc[r] += bel * max(w, 1e-6)
                wsum[r] += max(w, 1e-6)
                covered[r] = True
                n_cov += 1
        beta = np.full((L, N), 1.0 / N, dtype=float)
        m = wsum > 0
        beta[m] = acc[m] / wsum[m, None]
        # 数值安全：防 ER 完整性约束被破坏
        beta = np.clip(beta, 0.0, None)
        beta = beta / beta.sum(axis=1, keepdims=True)
        return beta, covered, n_cov

    # ---------- 对外：得到 beta 初始化 ----------
    def beta_init(self, dataset_meta, J, N, out_refs, n_rules=10, extra=None):
        """端到端：生成 -> 检查 -> 归一化 -> 转格式。返回 (beta, info)。"""
        rules, raw, stat = self.build_initial_brb(dataset_meta, n_rules=n_rules,
                                                  extra=extra)
        norm = self._normalize_beliefs(rules, out_refs,
                                       dataset_meta.get("out_names"))
        beta, covered, n_cov = self._to_brb_format(
            norm, J, N, out_refs, meta=dataset_meta)
        info = dict(n_llm_rules=len(rules), n_usable=len(norm),
                    consistency=stat, n_brb_rules=int(np.prod(J)),
                    n_brb_rules_covered=int(covered.sum()),
                    coverage_frac=float(covered.mean()),
                    model=self.client.model, provider=self.client.provider)
        return beta, info

    # ---------- 条件 D：随机初始化（同规则数） ----------
    def beta_init_random(self, J, N, n_rules, dataset_meta=None):
        """用相同数量的**随机**规则初始化，作为条件 D 对照。

        随机规则在属性级组合与信念分布上都随机，但**条数**与 LLM 相同、
        **展开方式**相同（ANY 展开也随机决定），从而把"语义质量"单独隔离出来。
        """
        L = int(np.prod(J))
        beta = np.full((L, N), 1.0 / N, dtype=float)
        stride = _strides(list(J))
        covered = np.zeros(L, dtype=bool)
        rng = np.random.default_rng(self.seed)
        for _ in range(n_rules):
            combo = []
            for i in range(len(J)):
                # 约 1/3 概率设为 ANY（与 LLM 常见写法接近）
                if rng.random() < 0.33:
                    combo.append(list(range(J[i])))
                else:
                    combo.append([int(rng.integers(0, J[i]))])
            # Dirichlet 随机信念分布
            bel = rng.dirichlet(np.ones(N))
            for c in itertools.product(*combo):
                r = int(sum(ci * s for ci, s in zip(c, stride)))
                beta[r] = bel
                covered[r] = True
        return beta, dict(n_rules=n_rules, n_brb_rules=L,
                          n_brb_rules_covered=int(covered.sum()),
                          coverage_frac=float(covered.mean()), kind="random")

    # ---------- 方法三（SmartRisk 思路）：约束式 LLM——只输出属性映射 ----------
    def attribute_mapping(self, dataset_meta):
        """**严格约束 LLM 角色**：禁止生成任何 IF-THEN 规则或信念分布，
        只根据特征语义给出每个连续特征的参考值切点（语言值边界）。

        返回 (A_init, info)：A_init = list[np.array(n_ref)]，可直接注入
        make_brb(A_init=...)。规则的逻辑与信念完全由 BRB 数据驱动优化决定。
        """
        feats = [str(f) for f in dataset_meta.get("feature_names", [])]
        ranges = dataset_meta.get("feature_ranges", {})
        n_ref = int(dataset_meta.get("n_ref", 3))
        lines = []
        for f in feats:
            lo, hi = ranges.get(f, [None, None])
            rng = f"（值域 {lo}~{hi}）" if lo is not None else ""
            lines.append(f"- {f}{rng}")
        prompt = (
            "You are an attribute-mapping assistant for a belief-rule-base "
            "system. Your ONLY job is to place reference values (cut points) "
            "for continuous features.\n\n"
            "STRICT RULES:\n"
            "1. Do NOT generate any IF-THEN rules. Do NOT output any belief "
            "distribution or rule weight.\n"
            f"2. For EACH feature below, output exactly {n_ref} strictly "
            "increasing numeric cut points inside its observed range, "
            "ordered from low to high.\n"
            "3. Choose cut points that are *semantically meaningful* for "
            "predicting student outcomes (e.g., natural thresholds, not just "
            "evenly spaced numbers), based on your domain knowledge.\n"
            "4. Respond with JSON only: {\"mapping\": {\"<feature>\": "
            "[c1, c2, ...], ...}} covering every feature.\n\n"
            "Features:\n" + "\n".join(lines))
        # 注意：mimo-v2.6-pro 等推理型模型会把 reasoning tokens 计入上限，
        # 1024 会被推理耗尽而返回空串（explain_decision 踩过同样的坑）——必须给足预算
        obj, raw = self.client.chat_json(prompt, temperature=0.0,
                                         max_tokens=4096)
        info = dict(n_llm_cuts=0, n_features=len(feats), model=self.client.model)
        if not obj or "mapping" not in obj:
            info["error"] = "no mapping in response"
            return None, info
        A = []
        ok_all = True
        for f in feats:
            cuts = obj["mapping"].get(f)
            if (not isinstance(cuts, list) or len(cuts) != n_ref
                    or not all(isinstance(c, (int, float)) for c in cuts)
                    or not np.all(np.diff(np.asarray(cuts, float)) > 0)):
                ok_all = False
                A.append(None)
            else:
                A.append(np.asarray(cuts, dtype=float))
                info["n_llm_cuts"] += 1
        if not ok_all or any(a is None for a in A):
            info["error"] = info.get("error", "") + "|invalid cuts"
            return None, info
        info["cuts"] = {f: [round(float(c), 3) for c in a]
                        for f, a in zip(feats, A)}
        return A, info

    # ---------- 方法二/四共用：错误样本 -> LLM 规则 ----------
    def _rules_from_errors(self, dataset_meta, error_lines, task_desc,
                           n_new=4, existing_desc="", refine=False,
                           cluster_desc="", group_stat=""):
        """把（训练集内部的）错误样本 + 现有规则库摘要交给 LLM，
        生成**补丁规则**（方法二，追加不改旧规则）或**修正规则**（方法四）。

        error_lines: list[str]，每行描述一个被错分的样本。
        group_stat: 可选的**分组轴语义摘要**（Phase-4 的"分组感知 prompt"）。
            放进 prompt 让 LLM 知道"被留出的上下文与训练总体有多不同"，
            检验"LLM 不识别分组语义"这一失效模式。
        返回 (rules, info)。rules 走与初始规则相同的检查/归一化管道。
        """
        self.last_meta = dataset_meta      # _check_consistency 依赖它
        feats = [str(f) for f in dataset_meta.get("feature_names", [])]
        if refine:
            ask = ("REVISE the rule base: you may MODIFY existing rules or "
                   "ADD new ones. Return the COMPLETE revised rule set "
                   "(not only the changes), at most 12 rules.")
        else:
            ask = (f"Generate up to {n_new} NEW rules that fix these errors. "
                   "Do NOT restate rules that already work; focus only on "
                   "the failure patterns shown below.")
        # 注意：prompt 必须精简——推理型模型（mimo-v2.6-pro）在长 prompt 下
        # reasoning tokens 会耗尽 max_tokens 而返回空串（M2 首跑 17/17 失败
        # 即因此）。只保留必要信息：特征/类别/语言值/约束 + 错误样本。
        names = dataset_meta.get("out_names") or []
        prompt = (
            "Generate BRB rules for student-outcome prediction.\n"
            f"Features: {', '.join(feats)}\n"
            f"Classes: {'/'.join(str(n) for n in names)}. "
            "Antecedent levels: low/medium/high/ANY. "
            "Consequent: belief distribution over classes, non-negative, sum=1.\n\n"
            f"{ask}\n\n"
            + (f"Failure pattern distribution: {cluster_desc}\n\n"
               if cluster_desc else "")
            + (f"Context (grouping axis) statistics: {group_stat}\n"
               "Generate rules that are appropriate for THIS context: if the "
               "held-out context differs strongly from the training "
               "population, prefer conservative, high-precision rules.\n\n"
               if group_stat else "")
            + "Representative misclassified samples (one per failure mode):\n"
            + "\n".join(error_lines[:6]) + "\n\n"
            'JSON only: {"rules": [{"rule_id": 1, '
            '"antecedent": {"<feature>": "<level>"}, '
            '"consequent": {"<class>": <prob>}, "weight": 1.0}, ...]}')
        try:
            # 快通道：agnes-3.0-flash（1.1s/次，无限流问题）
            obj, raw = self.flash_client.chat_json(prompt, temperature=0.0,
                                                   max_tokens=4096)
        except Exception as e:                       # noqa: BLE001
            # 优雅降级：限流/超时导致 LLM 不可用时返回空规则集，
            # 由调用方回退到传统路径，**绝不崩溃整个实验**
            return [], dict(n_llm_rules=0, error=f"{type(e).__name__}: {e}")
        if not obj or "rules" not in obj:
            return [], dict(n_llm_rules=0, error="no rules in response")
        rl = obj.get("rules", [])
        ok = self._check_consistency(rl)
        return rl, dict(n_llm_rules=len(rl), consistency=ok)

    def patch_beta(self, dataset_meta, J, N, out_refs, error_lines,
                   existing_desc="", n_new=4, beta_base=None,
                   cluster_desc=""):
        """方法二：补丁规则 -> beta 增量（追加到现有 beta 之上再归一化）。

        beta_base: 现有 beta（None 时从均匀开始）。补丁规则覆盖的 BRB 规则行
        与基础 beta 按权重混合（补丁权重 0.5），未覆盖的行保持基础值。
        """
        rules, info = self._rules_from_errors(
            dataset_meta, error_lines, "patch", n_new=n_new,
            existing_desc=existing_desc, refine=False,
            cluster_desc=cluster_desc)
        info["mode"] = "patch"
        if not rules:
            return (beta_base if beta_base is not None
                    else np.full((int(np.prod(J)), N), 1.0 / N)), info
        norm = self._normalize_beliefs(rules, out_refs,
                                       dataset_meta.get("out_names"))
        beta_p, covered, _ = self._to_brb_format(norm, J, N, out_refs,
                                                 meta=dataset_meta)
        base = (np.full((int(np.prod(J)), N), 1.0 / N) if beta_base is None
                else np.asarray(beta_base, dtype=float))
        # 补丁与基础混合：补丁覆盖的行按 0.5 权重折中，避免一次性抹掉数据驱动结果
        wsum = np.zeros((int(np.prod(J)), 1))
        acc = base * 1.0
        acc[covered] = 0.5 * base[covered] + 0.5 * beta_p[covered]
        acc = np.clip(acc, 0.0, None)
        acc = acc / acc.sum(axis=1, keepdims=True)
        info["n_patch_rules"] = len(norm)
        info["n_rows_touched"] = int(covered.sum())
        return acc, info

    def refine_beta(self, dataset_meta, J, N, out_refs, error_lines,
                    existing_desc="", beta_base=None):
        """方法四：迭代修正 -> 直接返回 LLM 给出的修正后完整规则集的 beta
        （替换而非混合，因为 LLM 输出的是完整修订集）。"""
        rules, info = self._rules_from_errors(
            dataset_meta, error_lines, "refine", existing_desc=existing_desc,
            refine=True)
        info["mode"] = "refine"
        if not rules:
            return (beta_base if beta_base is not None
                    else np.full((int(np.prod(J)), N), 1.0 / N)), info
        norm = self._normalize_beliefs(rules, out_refs,
                                       dataset_meta.get("out_names"))
        beta_r, covered, _ = self._to_brb_format(norm, J, N, out_refs,
                                                 meta=dataset_meta)
        beta_r = np.clip(beta_r, 0.0, None)
        beta_r = beta_r / beta_r.sum(axis=1, keepdims=True)
        info["n_refined_rules"] = len(norm)
        info["n_rows_covered"] = int(covered.sum())
        return beta_r, info


# 分类/有序标签的语义名：LLM 必须知道输出值代表什么才可能给出有意义的信念
LABEL_NAMES = {
    "cls3": ["Dropout", "Enrolled", "Graduate"],        # uci697 (0/1/2)
    "oulad": ["Withdrawn", "Fail", "Pass", "Distinction"],  # OULAD y=0..3
}


def default_dataset_meta(d, ds_key=None, group_desc="", label_names=None):
    """从 brb.datasets.load 的 dict 构造 LLM 提示所需的元信息。

    ``label_names``：输出值的语义名（分类时必填，否则 LLM 无法理解输出含义）。
    """
    import numpy as np
    X = np.asarray(d["X"], float)
    y = np.asarray(d["y"])
    feats = list(d.get("feature_names", []))
    task = d.get("task", "cls")
    if task == "cls":
        vals = sorted(set(np.asarray(y).tolist()))
        out_refs = [float(v) for v in vals]
        if label_names is None:
            label_names = LABEL_NAMES.get("cls3")[:len(vals)]
        out_names = [str(x) for x in label_names]
        label_desc = "class label: " + ", ".join(
            f"{int(v)}={n}" for v, n in zip(vals, out_names))
    else:
        vals = [float(v) for v in np.unique(np.asarray(y))]
        out_refs = [float(np.round(v, 3)) for v in vals]
        if label_names is not None and len(label_names) == len(vals):
            out_names = [str(x) for x in label_names]
            label_desc = "ordinal outcome: " + ", ".join(
                f"{v:g}={n}" for v, n in zip(vals, out_names))
        else:
            out_names = [f"{v:g}" for v in out_refs]
            label_desc = "numeric score"
    return dict(ds_key=ds_key, feature_names=feats, task=task,
                n_ref=3, consequent_refs=out_refs, out_names=out_names,
                label_desc=label_desc, group_desc=group_desc,
                n_samples=int(len(y)),
                feature_ranges={f: [float(X[:, i].min()), float(X[:, i].max())]
                                for i, f in enumerate(feats)})
