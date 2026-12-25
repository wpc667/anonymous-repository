# -*- coding: utf-8 -*-
"""p2_v8_selfeval3.py — 方案 A（稳健版）：外部模型单维评分 + 重复取中位 + 断点续跑。

为什么需要重复：实测 agnes-3.0-flash 在 temperature=0 下对**同一文本**给出 1、1、5，
单次评分不可靠；因此每格评 REPS 次取中位数，并保留全部分数用于计算评分者内一致性。
缓存：每格一个 JSON，已存在则跳过（中断可续）。
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KEYS = os.path.join(os.path.dirname(ROOT), "brb", "llm", ".api_keys.json")
OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "v8_selfeval_raw3")
os.makedirs(RAW, exist_ok=True)

REPS = 2
MODELS = [("agnes", "agnes-3.0-flash"), ("mimo", "mimo-v2.6-flash")]
LOCK = threading.Lock()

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


def cell_path(tag, dim, model):
    return os.path.join(RAW, "%s__%s__%s.json" % (tag, dim, model.replace(".", "_")))


def do_cell(args):
    tag, text, dim, prov, model = args
    p = cell_path(tag, dim, model)
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            pass
    prompt = PROMPT.format(rubric=RUBRIC[dim], text=text[:4000])
    vals, raws = [], []
    for rep in range(REPS):
        for attempt in range(3):
            try:
                txt = _post(prov, model, prompt)
                m = re.search(r"[1-5]", txt)
                if m:
                    vals.append(int(m.group(0)))
                    raws.append(txt.strip()[:20])
                    break
                time.sleep(1.5)
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(4 * (attempt + 1))
                    continue
                break
            except Exception:
                time.sleep(2)
        time.sleep(0.15)
    rec = dict(tag=tag, dim=dim, model=model, values=vals, raw=raws,
               median=float(pd.Series(vals).median()) if vals else None,
               spread=(max(vals) - min(vals)) if len(vals) > 1 else None)
    with LOCK:
        json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return rec


def main():
    texts = pd.read_csv(os.path.join(OUT, "v8_selfeval_texts.csv")).to_dict("records")
    jobs = []
    for it in texts:
        tag = "%s_%s" % (it["item_id"], it["source"])
        for dim in ("causal", "readability"):
            for prov, model in MODELS:
                jobs.append((tag, it["text"], dim, prov, model))
    print("格子 %d（%d 文本 × 2 维 × 2 模型），每格 %d 次" % (len(jobs), len(texts), REPS), flush=True)
    done = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        for rec in ex.map(do_cell, jobs):
            done += 1
            if done % 30 == 0:
                print("  %d/%d  %.0fs" % (done, len(jobs), time.perf_counter() - t0), flush=True)
    print("done %.0fs" % (time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
