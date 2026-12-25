"""LLM 调用接口（OpenAI 兼容协议）。

设计要点
--------
1. **凭据不硬编码**：优先读环境变量 ``BRB_LLM_KEY_MIMO`` / ``BRB_LLM_KEY_AGNES``，
   回退到 ``brb/llm/.api_keys.json``（该文件不上传）。
2. **可复现性**：所有响应落盘到 ``results/llm_cache/``（按 prompt 哈希命名），
   重复调用不消耗 token，且实验可精确复现。
3. **计量**：``stats`` 记录调用次数、prompt/completion token、失败重试次数，
   实验报告需要这些数字（见论文 §4.6 的"LLM API 成本"指标）。

三个对外方法对应 LLM-BRB 的三处介入点：
    - ``generate_rules(dataset_meta)``          规则先验生成（路径 A，本次实验用）
    - ``explain_decision(rule_trace)``          决策解释（可选，用于可解释性评分）
    - ``evaluate_semantic_distance(src, tgt)``  组间语义距离（可选，对照方差比度量）
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

LLM_DIR = os.path.dirname(os.path.abspath(__file__))
KEYS_PATH = os.path.join(LLM_DIR, ".api_keys.json")
CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(LLM_DIR)), "results", "llm_cache")

# 环境变量优先于本地文件（便于 CI / 换机）
ENV_KEYS = {"mimo": "BRB_LLM_KEY_MIMO", "agnes": "BRB_LLM_KEY_AGNES"}


def _load_providers():
    cfg = {}
    if os.path.exists(KEYS_PATH):
        with open(KEYS_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
    out = {}
    for name, env in ENV_KEYS.items():
        c = cfg.get(name)
        if not c:
            continue
        key = os.environ.get(env) or c.get("api_key")
        out[name] = dict(base_url=c["base_url"], api_key=key,
                         default_model=c.get("default_model"),
                         models=c.get("models", []))
    return out


class LLMClient:
    """OpenAI 兼容协议的 LLM 客户端，带缓存与计量。"""

    def __init__(self, provider="mimo", model=None, use_cache=True,
                 timeout=120, max_retries=5, verbose=False):
        provs = _load_providers()
        if provider not in provs:
            raise ValueError(f"未知 provider={provider}，可用: {list(provs)}")
        self.provider = provider
        self.cfg = provs[provider]
        self.model = model or self.cfg["default_model"]
        self.use_cache = use_cache
        self.timeout = timeout
        self.max_retries = max_retries
        self.verbose = verbose
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.stats = dict(calls=0, cache_hits=0, retries=0,
                          prompt_tokens=0, completion_tokens=0,
                          total_tokens=0, failures=0, latency_s=0.0)

    # ---------- 底层 ----------
    def _cache_path(self, prompt, system=None):
        h = hashlib.sha256(
            (self.model + "|" + (system or "") + "|" + prompt).encode()
        ).hexdigest()[:24]
        return os.path.join(CACHE_DIR, f"{self.provider}_{h}.json")

    def _post(self, messages, temperature=0.0, max_tokens=2048):
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        payload = dict(model=self.model, messages=messages,
                       temperature=temperature, max_tokens=max_tokens)
        data = json.dumps(payload).encode()
        # urllib 的 Request 只能消费一次 data 流，每次重试都要重建
        def _mkreq():
            return urllib.request.Request(
                url, data=data,
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + self.cfg["api_key"]})
        last = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                with urllib.request.urlopen(_mkreq(), timeout=self.timeout) as r:
                    body = json.loads(r.read().decode())
                # 空 content（限流/模型过载的瞬时现象）视为可重试错误，
                # 否则上层会收到空串并误判为"LLM 无输出"
                choices = body.get("choices") or []
                content = (choices[0].get("message", {}).get("content")
                           if choices else None)
                if not content or not content.strip():
                    raise ValueError("empty content in response")
                self.stats["latency_s"] += time.time() - t0
                u = body.get("usage", {}) or {}
                self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
                self.stats["completion_tokens"] += u.get("completion_tokens", 0)
                self.stats["total_tokens"] += u.get("total_tokens", 0)
                return content, u
            except Exception as e:                       # noqa: BLE001
                last = e
                if attempt < self.max_retries:
                    self.stats["retries"] += 1
                    # 429 限流与 5xx：长退避 20/40/80/160s（用户指示：限流就重试）
                    # 空 content/超时等瞬态错误：中等退避 5/10/20s
                    code = getattr(e, "code", None)
                    is_rl = code in (429, 500, 502, 503)
                    if is_rl:
                        wait = 20 * (2 ** attempt)
                    else:
                        wait = 5 * (2 ** attempt)
                    if self.verbose:
                        print(f"[LLM] {code or type(e).__name__} -> 退避 {wait}s",
                              flush=True)
                    time.sleep(wait)
        self.stats["failures"] += 1
        raise RuntimeError(
            f"LLM 调用失败({self.provider}/{self.model}): {type(last).__name__}: {last}")

    def chat(self, prompt, system=None, temperature=0.0, max_tokens=2048):
        """带缓存的对话调用。返回 (文本, 是否命中缓存)。"""
        key = self._cache_path(prompt, system)
        if self.use_cache and os.path.exists(key):
            with open(key, encoding="utf-8") as f:
                rec = json.load(f)
            self.stats["cache_hits"] += 1
            return rec["content"], True
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        self.stats["calls"] += 1
        content, usage = self._post(msgs, temperature, max_tokens)
        # 只缓存**成功**响应：空响应（如推理模型 reasoning 耗尽 max_tokens）
        # 一旦写进缓存，之后同 prompt 全部命中空响应且永不自愈
        if content and content.strip():
            with open(key, "w", encoding="utf-8") as f:
                json.dump(dict(provider=self.provider, model=self.model,
                               prompt=prompt, system=system, content=content,
                               usage=usage, ts=time.time()), f,
                          ensure_ascii=False, indent=1)
        elif self.verbose:
            print(f"[LLM] 空响应，不写缓存（prompt hash={os.path.basename(key)}）")
        if self.verbose:
            print(f"[LLM] {self.provider}/{self.model} tokens={usage}")
        return content, False

    def chat_json(self, prompt, system=None, temperature=0.0, max_tokens=2048):
        """调用并解析 JSON（自动剥离 ```json 围栏）。失败返回 (None, 原文)。"""
        txt, hit = self.chat(prompt, system, temperature, max_tokens)
        s = txt.strip()
        if s.startswith("```"):
            s = s.split("\n", 1)[1] if "\n" in s else s[3:]
            s = s.rsplit("```", 1)[0]
        try:
            return json.loads(s.strip()), txt
        except Exception:                                # noqa: BLE001
            return None, txt

    # ---------- 三个对外方法 ----------
    def generate_rules(self, dataset_meta, n_rules=10, extra=None):
        """路径 A：生成 BRB 初始规则的先验结构。

        dataset_meta 需含 feature_names / task / classes(或 label_desc) /
        n_ref / group_desc / per_group_label_stats。返回 (rules or None, raw)。
        """
        prompt = build_rule_prompt(dataset_meta, n_rules=n_rules, extra=extra)
        system = ("You are a belief-rule-base (BRB) rule generation assistant. "
                  "You output strictly valid JSON and nothing else.")
        return self.chat_json(prompt, system=system, temperature=0.2,
                              max_tokens=4096)

    def explain_decision(self, rule_trace, max_sentences=3):
        """给定激活规则与信念度，生成自然语言解释（可解释性评分用）。"""
        prompt = (
            "Given the following activated belief rules with their activation "
            "weights and belief degrees, explain the model's decision in at "
            f"most {max_sentences} sentences.\n\nRules:\n{json.dumps(rule_trace, ensure_ascii=False)}\n"
        )
        # 注意：推理型模型（如 mimo-v2.6-pro）会把 reasoning tokens 计入上限，
        # 512 会被推理耗尽而返回空串，故这里给足预算。
        return self.chat(prompt, temperature=0.2, max_tokens=4096)

    def evaluate_semantic_distance(self, source_desc, target_desc):
        """组间语义距离评分 0-100（与统计方差比做对照）。输出 JSON {"score": int, "reason": str}。"""
        prompt = (
            "Rate how different the student-outcome semantics are between the "
            "two contexts below, on a 0-100 scale (0 = identical outcome "
            "patterns, 100 = completely different). Respond with JSON: "
            '{"score": <int>, "reason": "<one sentence>"}.\n\n'
            f"Context A: {source_desc}\nContext B: {target_desc}\n"
        )
        return self.chat_json(prompt, temperature=0.0, max_tokens=512)

    def report(self):
        s = dict(self.stats)
        s["provider"] = self.provider
        s["model"] = self.model
        return s


def build_rule_prompt(dataset_meta, n_rules=10, extra=None):
    """按 AAAI-2026 LLM-BRB 的五组件结构构造 prompt。"""
    feats = dataset_meta.get("feature_names", [])
    task = dataset_meta.get("task", "cls")
    n_ref = dataset_meta.get("n_ref", 3)
    label_desc = dataset_meta.get("label_desc", "")
    group_desc = dataset_meta.get("group_desc", "")
    gstats = dataset_meta.get("per_group_label_stats", "")
    cons = dataset_meta.get("consequent_refs", [])

    parts = []
    parts.append("You are a belief-rule-base (BRB) rule generation assistant.")
    parts.append(
        f"\nTASK: Propose {n_rules} initial IF-THEN belief rules for a BRB model.\n"
        f"- Features (antecedent attributes): {feats}\n"
        f"- Each attribute uses {n_ref} linguistic/reference levels "
        "(e.g., low / medium / high; use the attribute's own meaning).\n"
        f"- Task type: {task}\n"
        f"- Consequent (output) reference values: {cons}\n"
        f"- Label semantics: {label_desc}\n"
    )
    if group_desc:
        parts.append(
            f"\nCONTEXT: The data will be validated under leave-one-group-out "
            f"across contexts described as: {group_desc}\n"
            "Rules should therefore rely on relationships that are likely to "
            "HOLD ACROSS contexts, not on context-specific idiosyncrasies.\n")
    if gstats:
        parts.append(f"\nPER-GROUP LABEL STATISTICS (for calibration):\n{gstats}\n")
    parts.append(
        "\nREQUIREMENTS:\n"
        "1. For each rule give: rule_id, antecedent (attribute -> linguistic "
        "level), consequent belief distribution over the output reference "
        "values, and rule_weight in [0,1].\n"
        "2. COMPLETENESS: each rule's belief degrees must sum to 1.0.\n"
        "3. Use 'ANY' for an attribute you do not want to constrain.\n"
        "4. Semantically similar rules must have similar belief distributions "
        "(bounded differences) — keep the rule set internally consistent.\n"
        "5. Do not invent extra attributes or output values.\n"
    )
    if extra:
        parts.append(f"\nADDITIONAL INSTRUCTIONS: {extra}\n")
    parts.append(
        '\nOUTPUT: valid JSON only, of the form:\n'
        '{"rules": [{"rule_id": 1, "antecedent": {"<attr>": "<level>"}, '
        '"consequent": {"<out_ref>": 0.6, "<out_ref>": 0.4}, '
        '"weight": 0.8, "rationale": "<short>"}]}\n')
    return "\n".join(parts)


def available_models():
    """返回各 provider 的模型清单（便于报告里写明用了什么模型）。"""
    return {k: v["models"] for k, v in _load_providers().items()}
