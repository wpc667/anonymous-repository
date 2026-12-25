# -*- coding: utf-8 -*-
"""p2_v8_collect.py — 方案 A 采集：两个外部评分者，串行 + 固定节流。

实测限流：agnes 端点并发/密集调用立刻 429，但**每 6s 一次**可稳定成功。
mimo-v2.6-flash 持续 429（20 次探测全失败）→ 按回退链改用 agnes-2.5-flash。
每格一个 JSON（断点续跑）；每格 1 次评分，另在 12 条子样本上做 3 次重复以估计评分者内噪声。
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KEYS = os.path.join(os.path.dirname(ROOT), "brb", "llm", ".api_keys.json")
OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "v8_selfeval_raw3")
os.makedirs(RAW, exist_ok=True)

PACE = float(os.environ.get("V8_PACE", "9"))
RUBRIC = {
    "causal": ("CAUSAL COMPLETENESS: does the text say which evidence led to which conclusion?\n"
               "1 = no causal chain; 3 = names the evidence but not the link; "
               "5 = complete chain (evidence -> rule -> decision)."),
    "readability": ("READABILITY FOR A SCHOOL TEACHER with no machine-learning background: could "
                    "they understand and act on it?\n1 = dominated by technical notation; "
                    "3 = understandable after effort; 5 = plain language, immediately actionable."),
}
PROMPT = """{rubric}

Answer with ONE integer from 1 to 5. No words, no JSON, just the digit.

TEXT:
\"\"\"
{text}
\"\"\""""


def post(model, prompt, timeout=60):
    c = json.load(open(KEYS, encoding="utf-8"))["agnes"]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 16}).encode()
    req = urllib.request.Request(c["base_url"].rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + c["api_key"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


def ask(model, prompt, tries=3):
    """返回 (value, status)。实测每 8-9s 一次可稳定成功；429 只做一次长等待，避免退避风暴。"""
    for t in range(tries):
        try:
            txt = post(model, prompt)
            m = re.search(r"[1-5]", txt)
            if m:
                return int(m.group(0)), "ok"
            time.sleep(PACE)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(25)
                continue
            return None, "HTTP %s" % e.code
        except Exception:
            time.sleep(10)
    return None, "exhausted"


def run(model, reps, dims=("causal", "readability")):
    texts = pd.read_csv(os.path.join(OUT, "v8_selfeval_texts.csv")).to_dict("records")
    t0 = time.perf_counter()
    n = fail = 0
    for it in texts:
        tag = it.get("tag") or ("%s_%s" % (it["item_id"], it["source"]))
        for dim in dims:
            p = os.path.join(RAW, "%s__%s__%s.json" % (tag, dim, model.replace(".", "_")))
            if os.path.exists(p):
                try:
                    if json.load(open(p)).get("values"):
                        n += 1
                        continue
                except Exception:
                    pass
            prompt = PROMPT.format(rubric=RUBRIC[dim], text=it["text"][:4000])
            vals = []
            for r_ in range(reps):
                v, st = ask(model, prompt)
                if v is not None:
                    vals.append(v)
                time.sleep(PACE)
            rec = dict(tag=tag, dim=dim, model=model, values=vals,
                       median=float(pd.Series(vals).median()) if vals else None,
                       spread=(max(vals) - min(vals)) if len(vals) > 1 else None)
            json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            n += 1
            if not vals:
                fail += 1
            if n % 20 == 0:
                print("  %s %d/120 %.0fs fail=%d" % (model, n, time.perf_counter() - t0, fail), flush=True)
    print("%s 完成 %d 格，空 %d，用时 %.0fs" % (model, n, fail, time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    dims = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("causal", "readability")
    run(model, reps, dims)
