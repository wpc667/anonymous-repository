# -*- coding: utf-8 -*-
"""p2_v9_deepseek.py — 第三评分者：DeepSeek 官方 API（deepseek-chat）。

跨接入路径校验：此前的两位评分者（agnes-3.0 / 2.5）走同一家端点，agent 亦非独立；
本脚本用**不同供应商、不同接入路径**的 deepseek-chat 重评同样的 60 条文本，
检验可读性结论是否对部署路径敏感。

约定：
  · 密钥只从环境变量 DEEPSEEK_API_KEY 读取，不落盘、不写入代码
  · temperature 0.1（评分任务需低随机性）、max_tokens 64（只输出一个整数）
  · 串行 + 每条间隔 2s；429 等 5s 重试，最多 3 次
  · 每条一个 JSON（断点续跑），失败也落盘
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "v9_deepseek_raw")
os.makedirs(RAW, exist_ok=True)

MODEL = "deepseek-chat"
PROMPT = """You are an expert in educational technology. Read the following explanation of a student risk prediction model. Rate on a 1-5 scale: can a non-technical teacher understand why the model made this prediction? 1 = completely incomprehensible, 5 = fully comprehensible. Return only the integer.

TEXT:
\"\"\"
{text}
\"\"\""""


def post(prompt, timeout=90):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY 未设置")
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.1, "max_tokens": 64}).encode()
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"], time.perf_counter() - t0, d.get("usage")


def parse_int(t):
    m = re.search(r"[1-5]", t)
    return int(m.group(0)) if m else None


def main():
    texts = pd.read_csv(os.path.join(OUT, "v8_selfeval_texts.csv")).to_dict("records")
    rows, n_ok, n_fail = [], 0, 0
    errors = {}
    t0 = time.perf_counter()
    for i, it in enumerate(texts, 1):
        tag = it["tag"]
        p = os.path.join(RAW, "%s.json" % tag)
        if os.path.exists(p):
            d = json.load(open(p))
            rows.append(d)
            if d.get("readability_score") is None:
                n_fail += 1
                errors[d.get("error", "unknown")] = errors.get(d.get("error", "unknown"), 0) + 1
            else:
                n_ok += 1
            continue
        prompt = PROMPT.replace("{text}", str(it["text"])[:4000])
        rec = dict(item_id=it["item_id"], language=it["language"], tag=tag,
                   readability_score=None, raw_response="", error="")
        for attempt in range(3):
            try:
                txt, dt, usage = post(prompt)
                v = parse_int(txt)
                rec.update(raw_response=txt.strip(), readability_score=v,
                           latency=round(dt, 2), usage=usage, model=MODEL)
                if v is None:
                    rec["error"] = "unparsed"
                break
            except urllib.error.HTTPError as e:
                rec["error"] = "HTTP %s" % e.code
                if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(5)
                    continue
                break
            except Exception as e:
                rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:60])
                time.sleep(3)
        json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        rows.append(rec)
        if rec["readability_score"] is None:
            n_fail += 1
            errors[rec["error"]] = errors.get(rec["error"], 0) + 1
        else:
            n_ok += 1
        if i % 15 == 0:
            print("  %d/%d  %.0fs" % (i, len(texts), time.perf_counter() - t0), flush=True)
        time.sleep(2)

    d = pd.DataFrame(rows)[["item_id", "language", "readability_score", "raw_response"]]
    d.to_csv(os.path.join(OUT, "v9_selfeval_deepseek.csv"), index=False)
    print("成功 %d / 失败 %d / 共 %d，用时 %.0fs" % (n_ok, n_fail, len(rows), time.perf_counter() - t0))
    if errors:
        print("失败原因：", errors)
    ok = d.dropna(subset=["readability_score"])
    print("均值 %.2f（sd %.2f）｜按语种：%s" % (
        ok.readability_score.mean(), ok.readability_score.std(),
        ok.groupby("language").readability_score.mean().round(2).to_dict()))


if __name__ == "__main__":
    main()
