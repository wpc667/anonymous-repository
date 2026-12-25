# -*- coding: utf-8 -*-
"""p2_v8_selfeval2.py — 方案 A（修订版）：外部模型单维评分。

v1 失败原因：要求一次返回 {"causal":…, "readability":…} 两个字段时，两个 flash 模型
**全部退化为常量 1**（已落盘 59 条原始响应可查）。改为**每次只问一个维度、只要一个整数**，
实测可区分（好文本 5 / 术语文本 1）。维度定义与 v1 完全一致，故仍是同一 rubric。
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KEYS = os.path.join(os.path.dirname(ROOT), "brb", "llm", ".api_keys.json")
OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "v8_selfeval_raw2")
os.makedirs(RAW, exist_ok=True)

CHAIN = [("agnes", "agnes-3.0-flash"), ("mimo", "mimo-v2.6-flash"), ("agnes", "agnes-2.5-flash")]

RUBRIC = {
    "causal": ("CAUSAL COMPLETENESS: does the text say which evidence led to which conclusion?\n"
               "1 = no causal chain at all; 3 = names the evidence but not the link; "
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


def _post(prov, model, prompt, timeout=90):
    c = json.load(open(KEYS, encoding="utf-8"))[prov]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 16}).encode()
    req = urllib.request.Request(c["base_url"].rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + c["api_key"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


def parse_int(t):
    m = re.search(r"[1-5]", t)
    return int(m.group(0)) if m else None


def score(prov, model, dim, text, tag):
    p = PROMPT.format(rubric=RUBRIC[dim], text=text[:4000])
    last = None
    for attempt in range(4):
        try:
            txt = _post(prov, model, p)
            v = parse_int(txt)
            json.dump(dict(tag=tag, model=model, dim=dim, response=txt, value=v),
                      open(os.path.join(RAW, "%s__%s__%s.json" % (tag, dim, model.replace(".", "_"))),
                           "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            if v is None:
                last = "unparsed:" + txt[:40]
                time.sleep(2)
                continue
            return v, ""
        except urllib.error.HTTPError as e:
            last = "HTTP %s" % e.code
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 5 * (attempt + 1)))
                continue
            break
        except Exception as e:
            last = "%s:%s" % (type(e).__name__, str(e)[:50])
            time.sleep(3)
    return None, str(last)


def main():
    texts = pd.read_csv(os.path.join(OUT, "v8_selfeval_texts.csv")).to_dict("records")
    print("文本 %d 条" % len(texts))
    for prov, model in CHAIN[:2]:
        rows = []
        t0 = time.perf_counter()
        for i, it in enumerate(texts, 1):
            rec = dict(item_id=it["item_id"], source=it["source"], language=it["language"],
                       model=model)
            for dim in ("causal", "readability"):
                v, err = score(prov, model, dim, it["text"], "%s_%s" % (it["item_id"], it["source"]))
                rec[dim] = v
                rec[dim + "_err"] = err
                time.sleep(0.25)
            rows.append(rec)
            if i % 15 == 0:
                print("  %s %d/%d  %.0fs" % (model, i, len(texts), time.perf_counter() - t0))
        d = pd.DataFrame(rows)
        d.to_csv(os.path.join(OUT, "v8_selfeval_%s.csv" % prov), index=False)
        ok = d.causal.notna() & d.readability.notna()
        print("%-20s 完整 %d/%d | causal %.2f (sd %.2f) | readability %.2f (sd %.2f)" % (
            model, ok.sum(), len(d), d.causal.mean(), d.causal.std(),
            d.readability.mean(), d.readability.std()))


if __name__ == "__main__":
    main()
