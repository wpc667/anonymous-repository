# -*- coding: utf-8 -*-
"""p2_v8_selfeval.py — 方案 A：外部模型重评（60 条文本 × 2 模型）。

60 条 = 20 条原始 trace 叙事 + 20 条 agent 生成（EN）+ 20 条 agent 生成（ZH）。
rubric 与 §6.5 相同：causal 1–5（因果完整性）、readability 1–5（非技术读者可读性）。
解析：优先 JSON，失败则用关键词正则兜底；两者都失败记为缺失（不猜测）。
"""
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KEYS = os.path.join(os.path.dirname(ROOT), "brb", "llm", ".api_keys.json")
OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "v8_selfeval_raw")
os.makedirs(RAW, exist_ok=True)

MODELS = [("agnes", "agnes-3.0-flash"), ("mimo", "mimo-v2.6-flash")]

PROMPT = """You are evaluating one explanation of a student-risk model's decision.

Score two dimensions on a 1-5 integer scale.
causal: does the text explain which evidence led to which conclusion (1 = no causal chain, 5 = complete chain: evidence -> rule -> decision)?
readability: could a school teacher with no machine-learning background understand and act on it (1 = incomprehensible jargon, 5 = plain language, immediately actionable)?

Reply with JSON only, no other text:
{"causal": <1-5>, "readability": <1-5>}

TEXT:
\"\"\"
{text}
\"\"\""""


def _cfg():
    return json.load(open(KEYS, encoding="utf-8"))


def _post(prov, model, prompt, timeout=90):
    c = _cfg()[prov]
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 200}).encode()
    req = urllib.request.Request(c["base_url"].rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + c["api_key"]})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"], time.perf_counter() - t0


def parse_scores(t):
    """先 JSON，再正则兜底。返回 (causal, readability, how)。"""
    for m in re.finditer(r"\{[^{}]*\}", t, re.S):
        try:
            j = json.loads(m.group(0))
        except Exception:
            continue
        c = j.get("causal", j.get("causal_completeness"))
        r = j.get("readability", j.get("teacher_readability"))
        if c is not None and r is not None:
            try:
                return int(round(float(c))), int(round(float(r))), "json"
            except Exception:
                pass
    mc = re.search(r"causal\D{0,20}([1-5])", t, re.I)
    mr = re.search(r"readab\w*\D{0,20}([1-5])", t, re.I)
    if mc and mr:
        return int(mc.group(1)), int(mr.group(1)), "regex"
    return None, None, "fail"


def one(args):
    item, prov, model = args
    prompt = PROMPT.replace("__TEXT__", item["text"][:4000])
    tag = "%s_%s_%s" % (item["item_id"], item["source"], model.replace(".", "_"))
    last = None
    for attempt in range(3):
        try:
            txt, dt = _post(prov, model, prompt)
            c, r, how = parse_scores(txt)
            json.dump(dict(tag=tag, model=model, prompt=prompt, response=txt,
                           parsed=[c, r], how=how, latency=round(dt, 2)),
                      open(os.path.join(RAW, tag + ".json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            if c is None:
                last = "unparsed: " + txt[:80].replace("\n", " ")
                time.sleep(3)
                continue
            return dict(item_id=item["item_id"], source=item["source"], model=model,
                        causal=c, readability=r, parse=how, latency=round(dt, 2), error="")
        except urllib.error.HTTPError as e:
            last = "HTTP %s" % e.code
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
                continue
            break
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, str(e)[:60])
            time.sleep(2 * (attempt + 1))
    print("  FAIL %s %s: %s" % (tag, model, last))
    return dict(item_id=item["item_id"], source=item["source"], model=model,
                causal=None, readability=None, parse="fail", latency=None, error=str(last))


def build_texts():
    """20 原始叙事 + 20 生成 EN + 20 生成 ZH。"""
    import p2_v7_llm as L
    items = L.build_items()
    rows = [dict(item_id=it["item_id"], source="original", language="en", text=it["text"])
            for it in items]
    e = pd.read_csv(os.path.join(OUT, "v7_llm_explanations.csv"))
    for _, r in e.iterrows():
        rows.append(dict(item_id=r.item_id, source="agent_generated",
                         language=r.language, text=r.explanation_text))
    assert len(rows) == 60, len(rows)
    return rows


def main():
    texts = build_texts()
    pd.DataFrame(texts).to_csv(os.path.join(OUT, "v8_selfeval_texts.csv"), index=False)
    print("文本 %d 条（原叙事 20 / 生成 EN 20 / 生成 ZH 20）" % len(texts))
    jobs = [(t, p, m) for t in texts for p, m in MODELS]
    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(one, jobs), 1):
            rows.append(r)
            if i % 20 == 0:
                print("  %d/%d" % (i, len(jobs)))
    d = pd.DataFrame(rows)
    for prov, model in MODELS:
        sub = d[d.model == model]
        p = os.path.join(OUT, "v8_selfeval_%s.csv" % prov)
        sub.drop(columns=["model"]).insert(0, "model", model)
        sub.to_csv(p, index=False)
        print("%-20s 成功 %d/%d  均分 causal %.2f readability %.2f" % (
            model, sub.causal.notna().sum(), len(sub),
            sub.causal.mean(), sub.readability.mean()))


if __name__ == "__main__":
    main()
