# -*- coding: utf-8 -*-
"""p2_llm_alt.py — 换一家 LLM 零微调重生成 108 条规则先验（API 直调，四组四次）。

用途：检验 §5.1 的「LLM 先验 优于 随机/均匀先验」这一结论是否只对原来的
DeepSeek-V4.1-Flash-1017 成立。分组口径、输出格式、三道校验、RuleSet 结构
与 data/llm_rules.json 完全一致，区别只在「写规则的那次调用由哪家模型完成」。

约定
  · 密钥只从环境变量读（--api-key-env，默认 LLM_API_KEY；也可按 provider 读
    对应的 *_API_KEY），不落盘、不写进任何结果文件；
  · 每次调用的 prompt / 响应 / usage / 时间 / 模型名 / temperature 全部落盘到
    results/llm_alt_raw/<slug>_<组>_<try>.json，可复核；
  · 单次调用拿满 27 条；若被截断或解析失败，自动退化为 3 次（按第一指标档位
    0/1/2 各 9 条）再试一次；
  · 参考分位（P10/P50/P90）取全量分析样本 data/p2_data_processed.csv，写进 prompt
    并落盘（与论文里推理期用训练折分位数不同：这里只是给 LLM 的语义刻度）。

用法（示例，OpenAI 兼容接口）：
  set LLM_API_KEY=sk-...
  python p2_llm_alt.py --provider qwen --model qwen-max --slug qwen-max
  python p2_llm_alt.py --provider deepseek --model deepseek-flash --slug ds-flash
  python p2_llm_alt.py --provider custom --base-url https://.../v1 --model xx --slug xx
产出：
  data/llm_rules_alt_<slug>.json          原始包（同 llm_rules.json 结构）
  data/p2_rules_alt_<slug>.json           RuleSet canonical（给 p2_alt_eval.py）
  data/p2_rules_alt_<slug>_validation.md  三道校验报告
"""
import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import p2_rules as PR          # noqa: E402
from p2_rules import Rule, RuleSet, validate  # noqa: E402

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(ROOT, "results", "llm_alt_raw")
os.makedirs(RAW, exist_ok=True)

STATES = ["N", "M", "S"]
LEVEL_CN = ["低", "中", "高"]

# (组键, 中文组名, 语义模式标签供展示, 三个指标)
GROUPS = [
    ("X1", "X₁ 行为投入组", "behavioural engagement", [
        ("x1_clicks_wk", "每周 VLE 点击次数", "Weekly clicks",
         "每周的在线学习平台点击事件数"),
        ("x1_active_wk", "活跃周数", "Active weeks",
         "至少有一次点击的学习周数"),
        ("x1_coverage", "资源覆盖率", "Resource coverage",
         "已访问资源占全部可用资源的比例"),
    ]),
    ("X2", "X₂ 学业成绩组", "academic performance", [
        ("x2_score", "平均成绩", "Average grade",
         "已提交考核的平均分"),
        ("x2_tma", "TMA 平均分", "TMA average",
         "导师批改作业（TMA）的平均得分"),
        ("x2_rank", "同届排名百分位", "Cohort rank",
         "加权成绩在同一课程批次内的百分位（0=最差，1=最好）"),
    ]),
    ("X3", "X₃ 资源使用组", "resource use", [
        ("x3_content", "内容页访问次数", "Content views",
         "对内容页面的访问次数"),
        ("x3_resource", "资源类型数", "Resource types",
         "访问过的不同资源类型数"),
        ("x3_revisit", "重复访问深度", "Revisit depth",
         "对同一资源的重复访问次数"),
    ]),
    ("X4", "X₄ 社交互动组", "social interaction", [
        ("x4_forum", "论坛发帖数", "Forum posts",
         "论坛主题帖与回帖数"),
        ("x4_forum_ratio", "论坛点击占比", "Forum click ratio",
         "论坛活动占全部点击的比例"),
        ("x4_forum_days", "论坛活跃天数", "Active forum days",
         "有论坛活动的天数"),
    ]),
]

SYSTEM = (
    "你是一名有 10 年经验的教学设计师，熟悉高等教育学情预警与置信规则库（BRB）。"
    "你只输出严格合法的 JSON 对象，不输出任何解释性文字。"
)

USER_TEMPLATE = """请为「{group_cn}」（{group_en}）编写学生学业风险诊断的置信规则（IF–THEN–WITH）。

【本组指标及教育定义】（括号内为全样本参考分位 P10 / P50 / P90）
{feature_lines}

参考状态定义（三项指标均为正向指标：数值越高，学业状态越安全）：
- 低：最低约 10%（≤ P10）
- 中：中间约 80%（P10–P90，P50 为中位）
- 高：最高约 10%（≥ P90）

【输出学业状态】N = 正常，M = 轻度预警，S = 重度预警

【规则格式】
IF 指标1 is 低/中/高 AND 指标2 is 低/中/高 AND 指标3 is 低/中/高,
THEN 学业风险 is (N, β_N), (M, β_M), (S, β_S), WITH 规则权重 θ

【硬性约束】
1. 每条规则的前件固定为本组三条指标，按上面给出的顺序，各取 低/中/高 之一；
2. β_N + β_M + β_S + β_D = 1，其中 β_D 为无知度（ignorance），所有 β ∈ [0, 1]；
3. 规则必须符合教育学常识（如“低投入 + 低成绩 + 低排名”不能判为正常）；方向相互矛盾的组合应显式给出较大的 β_D；
4. 必须覆盖 3×3×3 = 27 种前件组合，不重不漏；规则权重 θ 统一取 1.0（后续由数据校准）；
5. 每条规则给出 pattern（语义模式名，如 全低 / 两低一中 / 三态混合 / 全高）与 rationale（一句不超过 25 字的中文理由）。

【输出 JSON 格式】（只输出这一个 JSON 对象，共 27 条规则）
{{"rules": [{{"levels": [0, 0, 0], "belief": {{"N": 0.08, "M": 0.28, "S": 0.55}}, "ignorance": 0.09, "theta": 1.0, "pattern": "全低", "rationale": "三项均为最低档，风险指向明确"}}, ...]}}
levels 的 0 / 1 / 2 分别对应 低 / 中 / 高，顺序与上面三项指标一致。"""

PROVIDERS = {
    "deepseek": "https://api.deepseek.com",
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "moonshot": "https://api.moonshot.cn/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
    "siliconflow": "https://api.siliconflow.cn/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
}
KEY_ENV = {
    "deepseek": "DEEPSEEK_API_KEY", "dashscope": "DASHSCOPE_API_KEY",
    "moonshot": "MOONSHOT_API_KEY", "zhipu": "ZHIPUAI_API_KEY",
    "siliconflow": "SILICONFLOW_API_KEY", "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
}


# ------------------------------------------------------------------ 参考分位
def feature_bands():
    df = pd.read_csv(os.path.join(DATA, "p2_data_processed.csv"))
    feats = [f for _, _, _, fl in GROUPS for f, *_ in fl]
    q = df[feats].quantile([0.1, 0.5, 0.9]).T
    return {f: (float(q.loc[f, 0.1]), float(q.loc[f, 0.5]), float(q.loc[f, 0.9]))
            for f in feats}


def _fmt(v):
    return ("%.3f" % v).rstrip("0").rstrip(".") if abs(v) < 1 else ("%.1f" % v).rstrip("0").rstrip(".")


def build_prompt(group, bands, only_level=None):
    _, g_cn, g_en, fl = group
    lines = []
    for f, cn, en, desc in fl:
        p10, p50, p90 = bands[f]
        lines.append("- %s（%s，%s）：%s；参考分位 P10=%s，P50=%s，P90=%s"
                     % (cn, f, en, desc, _fmt(p10), _fmt(p50), _fmt(p90)))
    extra = ""
    if only_level is not None:
        extra = ("\n\n本次只输出前件第一条指标（%s）档位为「%s」的 9 条规则，"
                 "levels 的第一位固定为 %d，另两位遍历 0/1/2。"
                 % (fl[0][0], LEVEL_CN[only_level], only_level))
    return USER_TEMPLATE.format(group_cn=g_cn, group_en=g_en,
                                feature_lines="\n".join(lines)) + extra


# ------------------------------------------------------------------ HTTP 调用
def chat(base_url, api_key, model, prompt, temperature, max_tokens, timeout=300,
         json_mode=True):
    body = {"model": model, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}]}
    if temperature is not None:
        body["temperature"] = temperature
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + api_key})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    txt = d["choices"][0]["message"]["content"]
    return txt, d, time.perf_counter() - t0


def _strip_fence(t):
    t = t.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t)
    return t


def parse_rules(txt):
    """返回 [rule dict]，解析失败抛 ValueError。"""
    t = _strip_fence(txt)
    try:
        obj = json.loads(t)
    except Exception:
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            raise ValueError("响应里没有 JSON 对象")
        obj = json.loads(t[i:j + 1])
    rules = obj["rules"] if isinstance(obj, dict) and "rules" in obj else obj
    if not isinstance(rules, list) or not rules:
        raise ValueError("rules 不是非空列表")
    out = []
    for r in rules:
        lv = r.get("levels")
        if lv is None and isinstance(r.get("antecedent"), dict):
            lv = list(r["antecedent"].values())
        if lv is None or len(lv) != 3:
            raise ValueError("rule 缺少 levels: %r" % (list(r.keys()),))
        lv = [int(x) for x in lv]
        if any(x not in (0, 1, 2) for x in lv):
            raise ValueError("levels 取值不在 0/1/2: %r" % (lv,))
        bel = r.get("belief") or {}
        if all(k in bel for k in STATES):
            b = {k: float(bel[k]) for k in STATES}
        elif isinstance(bel, list) and len(bel) == 3:
            b = dict(zip(STATES, [float(x) for x in bel]))
        else:
            raise ValueError("rule 缺少 belief N/M/S: %r" % (bel,))
        ig = r.get("ignorance", 1.0 - sum(b.values()))
        out.append({"levels": lv, "belief": b,
                    "ignorance": float(ig), "theta": float(r.get("theta", 1.0)),
                    "pattern": r.get("pattern", ""),
                    "rationale": r.get("rationale", "")})
    return out


def call_and_log(tag, prompt, base_url, api_key, model, temperature, max_tokens,
                 retries=3):
    """调用并落盘。返回 (rules or None, meta, last_error)。"""
    last = None
    for attempt in range(1, retries + 1):
        rec = {"tag": tag, "model": model, "base_url": base_url,
               "temperature": temperature, "max_tokens": max_tokens,
               "prompt": prompt,
               "prompt_sha1": hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10],
               "called_at": _dt.datetime.now().isoformat(timespec="seconds"),
               "attempt": attempt}
        try:
            txt, resp, dt = chat(base_url, api_key, model, prompt, temperature,
                                 max_tokens)
            rec.update(response=txt, latency=round(dt, 2),
                       usage=resp.get("usage"), finish_reason=(
                           (resp.get("choices") or [{}])[0].get("finish_reason")),
                       response_model=resp.get("model"), error="")
            try:
                rules = parse_rules(txt)
                rec["n_parsed"] = len(rules)
            except Exception as e:                      # noqa: BLE001
                rules = None
                rec["n_parsed"] = 0
                rec["error"] = "parse: %s" % str(e)[:160]
            with open(os.path.join(RAW, "%s__try%d.json" % (tag, attempt)), "w",
                      encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
            if rules is not None:
                return rules, rec, None
            last = rec["error"]
        except urllib.error.HTTPError as e:
            body = e.read()[:400].decode("utf-8", "ignore")
            last = "HTTP %s: %s" % (e.code, body)
            rec.update(error=last)
            with open(os.path.join(RAW, "%s__try%d.json" % (tag, attempt)), "w",
                      encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(3 * attempt)
                continue
            if e.code in (400, 401, 403, 404):
                break
        except Exception as e:                          # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, str(e)[:120])
            rec.update(error=last)
            with open(os.path.join(RAW, "%s__try%d.json" % (tag, attempt)), "w",
                      encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
            if attempt < retries:
                time.sleep(2 * attempt)
    return None, None, last


# ------------------------------------------------------------------ 组装/校验
def build_package(results_by_group, meta, orig_pkg):
    """results_by_group: {X1: [27 rule dicts], ...} → 与 llm_rules.json 同结构。"""
    rules, i = [], 0
    for gk, g_cn, _, fl in GROUPS:
        feats = [f for f, *_ in fl]
        for r in sorted(results_by_group[gk], key=lambda x: tuple(x["levels"])):
            i += 1
            ant = {f: lv for f, lv in zip(feats, r["levels"])}
            txt = "IF " + " AND ".join(
                "%s is %s" % (f, LEVEL_CN[lv]) for f, lv in zip(feats, r["levels"]))
            rules.append({
                "rule_id": "R%03d" % i, "group": g_cn, "antecedent": ant,
                "levels": r["levels"], "text": txt,
                "belief": {k: round(float(r["belief"][k]), 4) for k in STATES},
                "ignorance": round(float(r["ignorance"]), 4),
                "theta": 1.0, "pattern": r.get("pattern", ""),
                "rationale": r.get("rationale", ""),
            })
    return {
        "meta": meta,
        "states": STATES, "levels": ["低", "中", "高"],
        "prior_config": orig_pkg["prior_config"],
        "rules": rules,
    }


def package_to_ruleset(pkg):
    deltas = pkg["prior_config"]
    feats = {g_cn: [f for f, *_ in fl] for _, g_cn, _, fl in GROUPS}
    by_group = {}
    for r in pkg["rules"]:
        by_group.setdefault(r["group"], []).append(r)
    groups = {}
    for g_cn, rs in by_group.items():
        k = PR.GROUP_NAME_MAP[g_cn]
        groups[k] = {
            "features": feats[g_cn],
            "delta": np.asarray([deltas[g_cn]["delta"][f] for f in feats[g_cn]]),
            "rules": [Rule.from_dict(r) for r in rs],
        }
    return RuleSet("alt", groups=groups)


def main():
    ap = argparse.ArgumentParser(description="换一家 LLM 零微调重生成 108 条规则先验")
    ap.add_argument("--provider", default="deepseek", choices=list(PROVIDERS) + ["custom"])
    ap.add_argument("--base-url", default=None, help="provider=custom 时必填；其余覆盖预设")
    ap.add_argument("--model", required=True, help="接口模型名，例如 qwen-max / deepseek-flash")
    ap.add_argument("--model-version", default="", help="模型快照/版本号（写进 meta）")
    ap.add_argument("--slug", default=None, help="落盘文件名标识，默认由 model 生成")
    ap.add_argument("--api-key-env", default=None,
                    help="存密钥的环境变量名；默认按 provider 选或 LLM_API_KEY")
    ap.add_argument("--temperature", default="1.0",
                    help="采样温度；与原规则生成时的接口默认一致（1.0）。传 none 表示不传该参数")
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--groups", default="X1,X2,X3,X4")
    ap.add_argument("--mock", action="store_true", help="不调 API，用随机规则自测解析/校验/落盘链路")
    args = ap.parse_args()
    if str(args.temperature).lower() in ("none", "null", ""):
        args.temperature = None
    else:
        args.temperature = float(args.temperature)

    base_url = args.base_url or PROVIDERS.get(args.provider)
    if not base_url:
        raise SystemExit("provider=custom 时必须给 --base-url")
    slug = args.slug or re.sub(r"[^A-Za-z0-9._-]+", "_", args.model).lower()
    key_env = args.api_key_env or KEY_ENV.get(args.provider, "LLM_API_KEY")
    api_key = os.environ.get(key_env, "")
    if not args.mock and not api_key:
        raise SystemExit("环境变量 %s 未设置（密钥只从环境变量读，不落盘）" % key_env)

    orig = json.load(open(os.path.join(ROOT, "LLMINRNET", "LLM-IBRNet", "llm_rules.json"),
                          encoding="utf-8"))
    bands = feature_bands()
    gen = [g for g in GROUPS if g[0] in args.groups.split(",")]

    results, metas = {}, {}
    t_start = time.time()
    for group in gen:
        gk = group[0]
        prompt = build_prompt(group, bands)
        if args.mock:
            rng = np.random.default_rng(0)
            rules = []
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        w = rng.dirichlet([1, 1, 1])
                        ig = round(float(rng.uniform(0.05, 0.15)), 3)
                        rules.append({"levels": [a, b, c],
                                      "belief": dict(zip(STATES, (w * (1 - ig)).round(4))),
                                      "ignorance": ig, "theta": 1.0,
                                      "pattern": "mock", "rationale": "mock"})
            metas[gk] = {"prompt": prompt, "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest()[:10],
                         "mock": True, "n_rules": 27}
            results[gk] = rules
            continue
        rules, rec, err = call_and_log("%s__%s" % (slug, gk), prompt, base_url, api_key,
                                       args.model, args.temperature, args.max_tokens)
        if rules is None or len(rules) != 27 or len({tuple(r["levels"]) for r in rules}) != 27:
            # 退化：按第一指标档位拆成 3 次，各 9 条
            print("[alt] %s 单次调用未拿齐 27 条（%s），退化为 3 块 × 9 条" % (gk, err or "incomplete"))
            got = {}
            for lv0 in range(3):
                pr = build_prompt(group, bands, only_level=lv0)
                r3, rec3, err3 = call_and_log("%s__%s__l%d" % (slug, gk, lv0), pr,
                                              base_url, api_key, args.model,
                                              args.temperature, args.max_tokens)
                if r3 is None:
                    raise SystemExit("组 %s 档位 %d 仍失败：%s" % (gk, lv0, err3))
                for r in r3:
                    if r["levels"][0] == lv0:
                        got[tuple(r["levels"])] = r
            if len(got) != 27:
                raise SystemExit("组 %s 拆分后仍只有 %d 条：%s" % (gk, len(got), err3))
            rules = [got[k] for k in sorted(got)]
            rec = dict(rec3, prompt=prompt,
                       prompt_sha1=hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10],
                       chunked=True)
        else:
            print("[alt] %s 单次调用 OK：27 条，%s" % (gk, rec.get("usage")))
        results[gk] = rules
        metas[gk] = {k: rec[k] for k in ("prompt", "prompt_sha1", "tag", "model", "base_url",
                                         "temperature", "max_tokens", "called_at",
                                         "response_model", "usage", "latency", "n_parsed")}
        time.sleep(1.0)

    meta = {"model": args.model, "model_version": args.model_version,
            "provider": args.provider, "base_url": base_url,
            "temperature": args.temperature, "max_tokens": args.max_tokens,
            "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "generator": "code/p2_llm_alt.py", "mock": bool(args.mock),
            "bands": {f: list(v) for f, v in bands.items()},
            "calls": metas}
    pkg = build_package(results, meta, orig)
    pkg_path = os.path.join(DATA, "llm_rules_alt_%s.json" % slug)
    json.dump(pkg, open(pkg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    rs = package_to_ruleset(pkg)
    rep = validate(rs)                                  # 会就地做单纯形投影/补无知度
    rs.source = "alt:" + slug
    rs_path = os.path.join(DATA, "p2_rules_alt_%s.json" % slug)
    rs.save(rs_path)
    # validate 后的修正同步回原始包（便于复核）
    fixed = rs.flat_rules()
    for r, rf in zip(pkg["rules"], fixed):
        r["belief"] = {k: round(float(v), 4) for k, v in zip(STATES, rf.belief)}
        r["ignorance"] = round(float(rf.ignorance), 4)
    json.dump(pkg, open(pkg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    md = os.path.join(DATA, "p2_rules_alt_%s_validation.md" % slug)
    lines = ["# alt 规则集校验（%s / %s）" % (args.model, args.model_version or "n/a"), "",
             "- V1 结构: 每组 27 条全组合 = %s" % all(x["complete_27"] for x in rep["V1_structural"]),
             "- V2 归一: %s" % json.dumps(rep["V2_normalization"], ensure_ascii=False),
             "- V3 前件属性数: %s" % rep["V3_antecedent"].get("n_features_used"),
             "- 总体: %s" % ("PASS" if rep["pass"] else "FAIL")]
    open(md, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("[alt] saved", pkg_path)
    print("[alt] saved", rs_path)
    print("[alt] pass=%s  total %.1fs" % (rep["pass"], time.time() - t_start))


if __name__ == "__main__":
    main()
