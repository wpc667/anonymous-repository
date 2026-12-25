# -*- coding: utf-8 -*-
"""p2_v10_thirdparty.py — 第三方供应商评分者（mimo-v2.6-flash，小米 MiMo）。

与前四位评分者的关系：agent（DeepSeek 驱动）、agnes-3.0/2.5（Agens）、deepseek-chat（DeepSeek 官方）。
mimo 属于**第三种供应商**，用于检验"两供应商一致"是否只是家族内效应。
串行、每条间隔 6s；429/空响应重试 3 次（等 5s），仍失败记红。
"""
import json, os, re, time, urllib.error, urllib.request
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KEYS = os.path.join(os.path.dirname(ROOT), "brb", "llm", ".api_keys.json")
OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "v10_thirdparty_raw")
os.makedirs(RAW, exist_ok=True)
MODEL = "mimo-v2.6-flash"
FALLBACK = "mimo-v2.6-pro"          # 同一供应商内的第二端点（仍属第三方）
PACE = 6.0
PROMPT = """You are an expert in educational technology. Read the following explanation of a student risk prediction model. Rate on a 1-5 scale: can a non-technical teacher understand why the model made this prediction? 1 = completely incomprehensible, 5 = fully comprehensible. Return only the integer.

TEXT:
\"\"\"
{text}
\"\"\""""


def post(prompt, timeout=90, model=None):
    c = json.load(open(KEYS, encoding="utf-8"))["mimo"]
    body = json.dumps({"model": model or MODEL, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 64}).encode()
    req = urllib.request.Request(c["base_url"].rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + c["api_key"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"], (model or MODEL)


def main():
    texts = pd.read_csv(os.path.join(OUT, "v8_selfeval_texts.csv")).to_dict("records")
    rows, ok, fail, errs = [], 0, 0, {}
    t0 = time.perf_counter()
    for i, it in enumerate(texts, 1):
        p = os.path.join(RAW, "%s.json" % it["tag"])
        if os.path.exists(p):
            d = json.load(open(p)); rows.append(d)
            if d.get("readability_score") is None:
                fail += 1; errs[d.get("error","?")] = errs.get(d.get("error","?"),0)+1
            else:
                ok += 1
            continue
        rec = dict(item_id=it["item_id"], source=it["source"], language=it["language"],
                   tag=it["tag"], readability_score=None, raw_response="", error="")
        prompt = PROMPT.replace("{text}", str(it["text"])[:4000])
        for mdl in (MODEL, FALLBACK):          # 主端点 3 次 → 回退端点 3 次
            for attempt in range(3):
                try:
                    txt, used = post(prompt, model=mdl)
                    m = re.search(r"[1-5]", txt)
                    rec["raw_response"] = txt.strip()[:40]
                    rec["model_used"] = used
                    if m:
                        rec["readability_score"] = int(m.group(0)); break
                    rec["error"] = "unparsed"; time.sleep(5)
                except urllib.error.HTTPError as e:
                    rec["error"] = "HTTP %s (%s)" % (e.code, mdl)
                    if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                        time.sleep(5); continue
                    break                      # 换端点
                except Exception as e:
                    rec["error"] = "%s:%s" % (type(e).__name__, str(e)[:40]); time.sleep(4)
            if rec["readability_score"] is not None:
                break
        json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        rows.append(rec)
        if rec["readability_score"] is None:
            fail += 1; errs[rec["error"]] = errs.get(rec["error"],0)+1
        else:
            ok += 1
        if i % 15 == 0:
            print("  %d/%d %.0fs ok=%d fail=%d" % (i, len(texts), time.perf_counter()-t0, ok, fail), flush=True)
        time.sleep(PACE)
    d = pd.DataFrame(rows)[["item_id","source","language","readability_score","raw_response"]]
    d.to_csv(os.path.join(OUT, "v10_selfeval_thirdparty.csv"), index=False)
    print("成功 %d / 失败 %d / 共 %d，用时 %.0fs" % (ok, fail, len(rows), time.perf_counter()-t0))
    if errs: print("失败原因:", errs)
    v = d.dropna(subset=["readability_score"])
    print("均值 %.2f | 按类：%s" % (v.readability_score.mean(),
          v.groupby(["source","language"]).readability_score.mean().round(2).to_dict()))


if __name__ == "__main__":
    main()
