# -*- coding: utf-8 -*-
"""p2_v7_llm.py — v7 LLM 实验的统一客户端（回退链 + 原始输出落盘 + 计量）。

回退链：mimo-v2.6-pro → mimo-v2.6-flash → agnes-3.0-flash → agnes-2.5-flash
每个模型最多 3 次重试（429/超时/5xx），仍失败则换下一个模型，并把原因写入 _fallback_log.json。
所有响应（含失败）落盘 results/v7_llm_raw/，文件名含 tag、模型与 prompt 哈希。
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KEYS = os.path.join(os.path.dirname(ROOT), "brb", "llm", ".api_keys.json")
RAW = os.path.join(ROOT, "results", "v7_llm_raw")
os.makedirs(RAW, exist_ok=True)

CHAIN = [("mimo", "mimo-v2.6-pro"), ("mimo", "mimo-v2.6-flash"),
         ("agnes", "agnes-3.0-flash"), ("agnes", "agnes-2.5-flash")]
STATS = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "fallbacks": []}


def _cfg():
    return json.load(open(KEYS, encoding="utf-8"))


def _post(prov, model, messages, temperature=0.0, max_tokens=900, timeout=120):
    c = _cfg()[prov]
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(c["base_url"].rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + c["api_key"]})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d, time.perf_counter() - t0


def _save(tag, model, prompt, payload):
    h = hashlib.sha1(prompt.encode()).hexdigest()[:10]
    p = os.path.join(RAW, "%s__%s__%s.json" % (tag, model.replace(".", "_"), h))
    json.dump(payload, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return p


def chat(prompt, tag, prefer=None, system=None, temperature=0.0, max_tokens=900,
         retries=3, models=None):
    """返回 (text, model_used, meta)。models 指定候选顺序（默认全链）。"""
    chain = [m for m in (models or CHAIN) if m is not None]
    if prefer:
        chain = [prefer] + [m for m in chain if m != prefer]
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    last_err = None
    for prov, model in chain:
        for attempt in range(retries):
            try:
                d, dt = _post(prov, model, msgs, temperature, max_tokens)
                text = d["choices"][0]["message"]["content"]
                u = d.get("usage", {})
                STATS["calls"] += 1
                STATS["prompt_tokens"] += u.get("prompt_tokens", 0)
                STATS["completion_tokens"] += u.get("completion_tokens", 0)
                meta = dict(model=model, provider=prov, latency=round(dt, 2),
                            prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                            attempt=attempt + 1, status="ok")
                _save(tag, model, prompt, dict(prompt=prompt, response=text, meta=meta))
                return text, model, meta
            except urllib.error.HTTPError as e:
                code = e.code
                last_err = "HTTP %s" % code
                _save(tag, model, prompt, dict(prompt=prompt, error=last_err,
                                               body=e.read()[:400].decode("utf-8", "ignore")))
                if code in (429, 500, 502, 503, 504):
                    time.sleep(2 * (attempt + 1))
                    continue
                break                      # 403 等权限错误直接换模型
            except Exception as e:
                last_err = "%s: %s" % (type(e).__name__, str(e)[:80])
                _save(tag, model, prompt, dict(prompt=prompt, error=last_err))
                time.sleep(1.5 * (attempt + 1))
        STATS["fallbacks"].append(dict(tag=tag, model=model, reason=last_err))
        print("    [fallback] %s -> %s (%s)" % (model, chain[-1][1], last_err))
    json.dump(STATS["fallbacks"], open(os.path.join(RAW, "_fallback_log.json"), "w"),
              ensure_ascii=False, indent=1)
    raise RuntimeError("all models failed for tag=%s: %s" % (tag, last_err))


def parse_json(text):
    """从回复里抓第一个 JSON 对象；失败返回 None。"""
    i = text.find("{")
    while i != -1:
        for j in range(len(text), i, -1):
            try:
                return json.loads(text[i:j])
            except Exception:
                continue
        i = text.find("{", i + 1)
    return None


# ---------------------------------------------------------------- 解释条目
def build_items(n_random=15):
    """5 个案例叙事 + n 个随机 trace，统一成 (item_id, kind, text, trace_json)。"""
    import numpy as np
    import p2_interp_gpu as G

    items = []
    txt = open(os.path.join(ROOT, "manuscript/cases/CASES_NARRATIVES.md"), encoding="utf-8").read()
    for blk in txt.split("\n## Case ")[1:6]:
        cid = blk.split(" ")[0]
        en = blk.split("### EN")[1].split("### 中文")[0].strip() if "### EN" in blk else blk.strip()
        tj = json.load(open(os.path.join(ROOT, "manuscript/cases/case%s_trace.json" % cid)))
        items.append(dict(item_id="C%s" % cid, kind="case", text=en, trace=tj))

    p_ = os.path.join(ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    d = np.load(p_)
    rs = G.ruleset_for("llm")
    rules = rs.flat_rules()
    rng = np.random.RandomState(3)
    for k in rng.choice(len(d["labels"]), n_random, replace=False):
        a = d["activations"][k]
        top = np.argsort(-a)[:5]
        bel = d["probs"][k]
        trace = dict(sample=int(k), belief=[round(float(x), 3) for x in bel],
                     prediction=int(bel.argmax()),
                     rules=[dict(rule_id=rules[t].rule_id, pattern=rules[t].pattern,
                                 activation=round(float(a[t]), 3),
                                 belief=[round(float(x), 3) for x in d["beta"][t]])
                            for t in top])
        lines = ["Student %d. Model belief (N, M, S) = (%.3f, %.3f, %.3f); decision = class %d."
                 % (k, bel[0], bel[1], bel[2], bel.argmax())]
        for t in top:
            lines.append("  rule %s [%s]: activation %.3f, belief (%.3f, %.3f, %.3f)"
                         % (rules[t].rule_id, rules[t].pattern, a[t],
                            d["beta"][t][0], d["beta"][t][1], d["beta"][t][2]))
        items.append(dict(item_id="T%d" % k, kind="random", text="\n".join(lines), trace=trace))
    return items
