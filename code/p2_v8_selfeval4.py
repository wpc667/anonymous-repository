# -*- coding: utf-8 -*-
"""p2_v8_selfeval4.py — 分模型串行执行：先 agnes 全量，再 mimo 尽力（单并发）。

原因：mimo-v2.6-flash 持续 429，与 agnes 混跑时重试会堵住线程池（首轮 2 分钟只完成 2 格）。
本版把模型拆成两次独立执行，mimo 单并发 + 指数退避，覆盖不足则如实报告。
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


def _post(prov, model, prompt, timeout=60):
    c = json.load(open(KEYS, encoding="utf-8"))[prov]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 16}).encode()
    req = urllib.request.Request(c["base_url"].rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + c["api_key"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


def run(prov, model, reps, backoff_base, max_attempts=3):
    texts = pd.read_csv(os.path.join(OUT, "v8_selfeval_texts.csv")).to_dict("records")
    t0 = time.perf_counter()
    n_done = n_fail = 0
    for it in texts:
        tag = "%s_%s" % (it["item_id"], it["source"])
        for dim in ("causal", "readability"):
            p = os.path.join(RAW, "%s__%s__%s.json" % (tag, dim, model.replace(".", "_")))
            if os.path.exists(p):
                n_done += 1
                continue
            prompt = PROMPT.format(rubric=RUBRIC[dim], text=it["text"][:4000])
            vals, raws = [], []
            for _ in range(reps):
                for attempt in range(max_attempts):
                    try:
                        txt = _post(prov, model, prompt)
                        m = re.search(r"[1-5]", txt)
                        if m:
                            vals.append(int(m.group(0)))
                            raws.append(txt.strip()[:20])
                            break
                        time.sleep(1.0)
                    except urllib.error.HTTPError as e:
                        if e.code in (429, 500, 502, 503, 504):
                            time.sleep(backoff_base * (attempt + 1))
                            continue
                        break
                    except Exception:
                        time.sleep(1.5)
                time.sleep(0.1)
            rec = dict(tag=tag, dim=dim, model=model, values=vals, raw=raws,
                       median=float(pd.Series(vals).median()) if vals else None,
                       spread=(max(vals) - min(vals)) if len(vals) > 1 else None)
            json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            n_done += 1
            if not vals:
                n_fail += 1
            if n_done % 20 == 0:
                print("  %s %d/120  %.0fs (失败 %d)" % (model, n_done, time.perf_counter() - t0, n_fail),
                      flush=True)
    print("%s 完成 %d 格，其中无有效评分 %d 格，用时 %.0fs" % (model, n_done, n_fail,
                                                              time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "agnes"
    if which == "agnes":
        run("agnes", "agnes-3.0-flash", reps=2, backoff_base=3)
    elif which == "mimo":
        run("mimo", "mimo-v2.6-flash", reps=2, backoff_base=8, max_attempts=2)
