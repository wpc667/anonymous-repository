"""p2_data.py — paper2 数据层：OULAD 全量特征派生 + 三种划分模式 + 分组变量落盘。

职责：
  1. 从原始 OULAD（共享只读数据区，符号链接 code/data -> brb_repro/data）重派生
     LLM-IBRNet 的 12 个工程特征（paper2 已验证版：与用户包 llm_feature_table.csv
     逐列交叉核对，28 列全部 32,593/32,593 精确一致）；
  2. 目标变量三分类编码；
  3. 缺失值处理（显式策略，见 [ASSUMPTION A-DATA-2]）；
  4. 分组变量 code_module / code_presentation 落盘 p2_data_groups.csv；
  5. 三种划分模式（参数切换）：
     - random      ：随机 70/15/15（用户包报告自称口径）
     - stratified  ：按目标类别分层随机 70/15/15
     - group_kfold ：按 code_module 的 5 折分组交叉验证（诊断报告建议的无泄漏协议），
                     折内把非测试部分再按类别分层切 85/15 为训练/验证。

已验证的隐藏口径（用户包报告未写明，不按此复现会有数千行错位）：
  a. VLE 站点类型 -> 6 桶映射（由精确求解确定，见 ATYPE_MAP）；
  b. studentAssessment 必须经 assessments 表归属课程，并限定本人注册的
     (module, presentation)，否则跨课程串扰；
  c. 考核过滤用 assessments.date<=28（**包含 banked**），同到期日按 id_assessment
     升序去重；聚合只用非空分数；
  d. x2_rank = 组内（同 module+presentation）score_w 的 pct 排名，NaN 传播
     （pandas rank 口径：NaN 计入分母），无早期考核者 -> NaN -> 填 0。

[ASSUMPTION A-DATA-1] 类别语义：用户包只给 N/M/S。本实现映射
  Withdrawn -> S(2)=Dropout、Fail -> M(1)=Enrolled（在学但未通过）、
  Pass/Distinction -> N(0)=Graduate。与特征表 target 列 0/1/2 完全一致
  （32,593/32,593 核对通过）。指令中的 Dropout/Enrolled/Graduate 命名按此对应。

[ASSUMPTION A-DATA-2] 缺失值策略（诊断报告指出的"中位数 vs 最低值填缺"矛盾的二选一）：
  采纳"缺失指示列 + 填 0"，不采纳中位数填充。依据：
  (a) 用户包 llm_feature_table.csv 的实际填充值就是 0.0（x2_score/x2_tma 缺失填 0，
      已逐列核对 32,593/32,593 一致）；
  (b) 特征表自带 x2_score_miss / x2_tma_miss 两个指示列，把"缺失"编码成了特征；
      填 0 使"无考核"与"考 0 分"同落低档，与 BRB 参考状态语义（低=风险高）自洽；
      中位数填充会把无早期考核者推到中档，与学业预警语义相反。
  原始计数列（total_clicks 等）无缺失（VLE 无记录即 0 点击）。

输入：brb_repro/data/oulad/*.csv（只读）
输出：p2_data_processed.csv（特征+标签+分组）、p2_data_groups.csv、p2_data_splits_{mode}.json
依赖：numpy、pandas（不依赖 torch）
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")            # 符号链接 -> brb_repro/data
OULAD = os.path.join(DATA, "oulad")
OUTDIR = os.path.join(HERE, "..", "data")
WEEKS = 28  # 前 4 周（用户包口径）

ATYPE_MAP = {
    "oucontent": "content", "subpage": "content", "url": "content", "glossary": "content",
    "dataplus": "content", "sharedsubpage": "content", "page": "content",
    "dualpane": "content", "htmlactivity": "content",
    "forumng": "forum", "oucollaborate": "forum", "ouelluminate": "forum",
    "homepage": "homepage",
    "quiz": "quiz", "externalquiz": "quiz", "questionnaire": "quiz",
    "resource": "resource",
    "ouwiki": "other", "repeatactivity": "other", "folder": "other",
}
KEY = ["code_module", "code_presentation", "id_student"]

FEATURES = ["x1_clicks_wk", "x1_active_wk", "x1_coverage",
            "x2_score", "x2_tma", "x2_rank",
            "x3_content", "x3_resource", "x3_revisit",
            "x4_forum", "x4_forum_ratio", "x4_forum_days"]
GROUPS = {"X1": FEATURES[0:3], "X2": FEATURES[3:6], "X3": FEATURES[6:9], "X4": FEATURES[9:12]}
# 组名 -> 组键（用户包 llm_rules.json 的 group 字段用的是中文全名）
GROUP_NAME_MAP = {
    "X₁ 行为投入组": "X1", "X₂ 学业成绩组": "X2",
    "X₃ 资源使用组": "X3", "X₄ 社交互动组": "X4",
}


def _read(name, usecols=None):
    return pd.read_csv(os.path.join(OULAD, name + ".csv"), usecols=usecols)


def build_features(verbose=False):
    """返回与 Wang 表同构的 DataFrame（32,593 行）。口径见模块 docstring。"""
    si = _read("studentInfo")
    vle = _read("vle")
    asm = _read("assessments")
    asm["date"] = pd.to_numeric(asm["date"], errors="coerce")  # '?' -> NaN；Exam 无 date
    sa = _read("studentAssessment")
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    sa["date_submitted"] = pd.to_numeric(sa["date_submitted"], errors="coerce")
    sv = pd.read_csv(
        os.path.join(OULAD, "studentVle.csv"),
        usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
        dtype={"sum_click": "int32", "date": "int16"},
    )

    # ---- VLE：前 4 周点击，按站点类型分桶 ----
    vle["bucket"] = vle.activity_type.map(ATYPE_MAP)
    if vle.bucket.isna().any() and verbose:
        print("[warn] 未映射 activity_type:", vle[vle.bucket.isna()].activity_type.unique())
    site_bucket = vle.set_index(["code_module", "code_presentation", "id_site"])["bucket"]
    sites_avail = vle.groupby(["code_module", "code_presentation"]).size().rename("sites_available")
    sv = sv[sv.date <= WEEKS]
    sv = sv.join(site_bucket, on=["code_module", "code_presentation", "id_site"])
    g = sv.groupby(KEY, sort=False)
    agg = pd.DataFrame({
        "total_clicks": g.sum_click.sum(),
        "active_days": g.date.nunique(),
        "n_sites": g.id_site.nunique(),
    })
    for b in ["content", "resource", "forum", "homepage", "quiz", "other"]:
        agg[b] = sv[sv.bucket == b].groupby(KEY, sort=False).sum_click.sum()
    agg["forum_days"] = sv[sv.bucket == "forum"].groupby(KEY, sort=False).date.nunique()
    agg = agg.fillna(0.0)

    # ---- 成绩：经 assessments 表归属课程 + 到期日去重 + 非空分数 ----
    sa = sa.merge(asm[["id_assessment", "code_module", "code_presentation",
                       "assessment_type", "weight", "date"]], on="id_assessment")
    enroll = set(map(tuple, si[KEY].values))
    sa = sa[[t in enroll for t in zip(sa.code_module, sa.code_presentation, sa.id_student)]]
    e = sa[sa.date <= WEEKS].sort_values("id_assessment").drop_duplicates(
        subset=KEY + ["date"], keep="first")
    e_ok = e[e.score.notna()]
    ga = e_ok.groupby(KEY, sort=False)
    score_agg = pd.DataFrame({
        "score_mean": ga.score.mean(),
        "n_assess": ga.score.size(),
    })
    score_agg["tma_mean"] = e_ok[e_ok.assessment_type == "TMA"].groupby(KEY, sort=False).score.mean()
    score_agg["score_w"] = ga.apply(
        lambda d: (d.score * d.weight).sum() / d.weight.sum() if d.weight.sum() > 0 else np.nan,
        include_groups=False)

    df = si[KEY + ["final_result"]].join(agg, on=KEY).join(score_agg, on=KEY)
    df = df.join(sites_avail, on=["code_module", "code_presentation"])
    num_cols = agg.columns.tolist() + ["score_mean", "tma_mean", "n_assess", "sites_available"]
    df[num_cols] = df[num_cols].fillna(0.0)  # 注意：score_w 不填，保留 NaN 供 rank 传播

    # ---- 12 个工程指标 ----
    df["has_assess_4w"] = (df.n_assess > 0).astype(int)
    df["x2_score_miss"] = (df.n_assess == 0).astype(int)
    df["x2_tma_miss"] = df.tma_mean.isna().astype(int)
    # 排名必须在填 0 之前：score_w 的 NaN 要计入 rank 分母（pandas rank 口径）
    df["rank_raw"] = df.groupby(["code_module", "code_presentation"]).score_w.rank(pct=True)
    df["x2_rank"] = df.rank_raw.fillna(0.0)
    df["score_w"] = df.score_w.fillna(0.0)
    df["tma_mean"] = df.tma_mean.fillna(0.0)
    df["x1_clicks_wk"] = df.total_clicks / 4.0
    df["x1_active_wk"] = df.active_days / 4.0
    df["x1_coverage"] = (df.n_sites / df.sites_available.replace(0, np.nan)).fillna(0.0)
    df["x2_score"] = df.score_mean.fillna(0.0)
    df["x2_tma"] = df.tma_mean
    df["x3_content"] = df.content
    df["x3_resource"] = df.resource
    df["x3_revisit"] = ((df.total_clicks - df.n_sites) / df.n_sites.replace(0, np.nan)).fillna(0.0)
    df["x4_forum"] = df.forum
    df["x4_forum_ratio"] = np.where(df.total_clicks > 0,
                                    df.forum / df.total_clicks.replace(0, np.nan), 0.0)
    df["x4_forum_days"] = df.forum_days
    risk_map = {"Pass": "N", "Distinction": "N", "Fail": "M", "Withdrawn": "S"}
    df["risk"] = df.final_result.map(risk_map)
    df["target"] = df.risk.map({"N": 0, "M": 1, "S": 2})
    return df.reset_index(drop=True)


def load_or_build(verbose=False):
    """优先读缓存 p2_data_processed.csv；没有则重新派生并写缓存。"""
    cache = os.path.join(OUTDIR, "p2_data_processed.csv")
    if os.path.exists(cache):
        df = pd.read_csv(cache)
        if verbose:
            print(f"[data] 缓存加载 {cache} | shape={df.shape}")
        return df
    df = build_features(verbose=verbose)
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(cache, index=False)
    if verbose:
        print(f"[data] 重新派生并缓存 {cache} | shape={df.shape}")
    return df


_SPLIT_CACHE = {}


def get_data():
    """返回 (df, X:(N,12), y:(N,))；特征顺序 FEATURES。"""
    df = load_or_build()
    return df, df[FEATURES].values.astype(np.float64), df["target"].values


def get_splits(mode):
    """读 p2_data_splits_{mode}.json（键为字符串，按 str(seed) 访问）。"""
    if mode not in _SPLIT_CACHE:
        path = None
        for cand in (os.path.join(OUTDIR, f"p2_data_splits_{mode}.json"),
                     os.path.join(OUTDIR, "oulad", f"p2_data_splits_{mode}.json")):
            if os.path.exists(cand):
                path = cand; break
            if os.path.exists(cand + ".gz"):
                path = cand + ".gz"; break  # cv5x2 划分超过匿名仓库 8 MB 单文件上限，以 gzip 存放
        if path is None:
            raise FileNotFoundError(
                f"缺少划分文件 {path}；请先运行 python p2_data.py --modes {mode}")
        if path.endswith(".gz"):
            import gzip
            with gzip.open(path, "rt", encoding="utf-8") as f:
                _SPLIT_CACHE[mode] = json.load(f)["splits"]
        else:
            with open(path, encoding="utf-8") as f:
                _SPLIT_CACHE[mode] = json.load(f)["splits"]
    return _SPLIT_CACHE[mode]


# ---------------- 划分 ----------------

def split_random(y, seed, sizes=(0.70, 0.15, 0.15)):
    """随机 70/15/15。返回 (train_idx, val_idx, test_idx)。"""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    n = len(y)
    n_tr = int(round(sizes[0] * n))
    n_va = int(round(sizes[1] * n))
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def split_stratified(y, seed, sizes=(0.70, 0.15, 0.15)):
    """按目标类别分层随机 70/15/15（每类内部同比例切分）。"""
    rng = np.random.RandomState(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(sizes[0] * n))
        n_va = int(round(sizes[1] * n))
        tr.append(idx[:n_tr])
        va.append(idx[n_tr:n_tr + n_va])
        te.append(idx[n_tr + n_va:])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


def split_group_kfold(df, fold, n_folds=5, val_frac=0.15, seed=0):
    """按 code_module 的分组 K 折：测试折 = 整个模块（组不相交，无模块泄漏）；
    非测试部分按类别分层切 85/15 为训练/验证。返回 (train, val, test)。"""
    from sklearn.model_selection import GroupKFold
    groups = df["code_module"].values
    gkf = GroupKFold(n_splits=n_folds)
    splits = list(gkf.split(np.zeros(len(df)), groups=groups))
    rest, test = splits[fold]
    y_rest = df["target"].values[rest]
    # 折内训练/验证：分层切分（seed 控制，保证同折不同种子有不同内部划分）
    rng = np.random.RandomState(seed)
    va_mask = np.zeros(len(rest), dtype=bool)
    for c in np.unique(y_rest):
        pos = np.where(y_rest == c)[0]
        rng.shuffle(pos)
        n_va = int(round(val_frac * len(pos)))
        va_mask[pos[:n_va]] = True
    va_idx = rest[va_mask]
    tr_idx = rest[~va_mask]
    return tr_idx, va_idx, test


def split_wang(y, seed=0, sizes=(1 / 3, 1 / 6, 1 / 2)):
    """复现用户包实际划分：按类别分层 33.3/16.7/50（train 10,864 / val 5,432 /
    test 16,297）。报告文字自称 70/15/15，与实际文件行数矛盾——以实际为准
    （诊断报告 §D2）。返回 (train, val, test)。"""
    return split_stratified(y, seed=seed, sizes=sizes)


def split_cv5x2(y, seed=0, rep=0, val_frac=0.15):
    """5×2 CV 的一次重复：按类别分层 50/50 分成互补两半 A/B。
    fold 0 = 训练 A / 测试 B；fold 1 = 训练 B / 测试 A（互补，配对结构成立）。
    每半内部再分层切 15% 作验证集（优化选模/校准用）。
    返回 {"0": {train,val,test}, "1": {train,val,test}}。"""
    rng = np.random.RandomState(1000 * seed + rep)
    A, B = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_a = len(idx) // 2
        A.append(idx[:n_a])
        B.append(idx[n_a:])
    A, B = np.concatenate(A), np.concatenate(B)
    out = {}
    for half, (pool, te) in {"0": (A, B), "1": (B, A)}.items():
        rng2 = np.random.RandomState(7000 * seed + 17 * rep + int(half))
        va_mask = np.zeros(len(pool), dtype=bool)
        y_pool = y[pool]
        for c in np.unique(y_pool):
            pos = np.where(y_pool == c)[0]
            rng2.shuffle(pos)
            n_va = int(round(val_frac * len(pos)))
            va_mask[pos[:n_va]] = True
        out[half] = {"train": pool[~va_mask], "val": pool[va_mask], "test": te}
    return out


def make_splits(df, mode, seeds=(0, 1, 2, 3, 4), n_folds=5):
    """生成指定模式全部种子的划分索引。返回 {seed: {"train":..,"val":..,"test":..}}
    （group_kfold 时为 {seed: {fold: {...}}}）。"""
    y = df["target"].values
    out = {}
    if mode == "random":
        for s in seeds:
            tr, va, te = split_random(y, s)
            out[s] = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}
    elif mode == "stratified":
        for s in seeds:
            tr, va, te = split_stratified(y, s)
            out[s] = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}
    elif mode == "group_kfold":
        for s in seeds:
            out[s] = {}
            for f in range(n_folds):
                tr, va, te = split_group_kfold(df, f, n_folds=n_folds, seed=s)
                out[s][f] = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}
    elif mode == "wang":
        for s in seeds:
            tr, va, te = split_wang(y, seed=s)
            out[s] = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}
    elif mode == "cv5x2":
        # {seed: {rep: {"0": {...}, "1": {...}}}}：每 rep 为互补两半的配对两折
        for s in seeds:
            out[s] = {}
            for rep in range(5):
                out[s][rep] = {k: {"train": v["train"].tolist(), "val": v["val"].tolist(),
                                   "test": v["test"].tolist()}
                               for k, v in split_cv5x2(y, seed=s, rep=rep).items()}
    else:
        raise ValueError(f"未知划分模式: {mode}")
    return out


def leakage_report(df, splits, mode=None):
    """划分泄漏自检。
    - 学生级不相交：所有模式都必须通过（同一条 (module,presentation,id) 不得同时出现在
      train/test 两侧）；
    - 模块级不相交：只有 group_kfold 要求（随机/分层/CV 划分下模块重叠是设计使然，
      不是泄漏，仅作信息输出）。"""
    mods = df["code_module"].values
    keys = df[KEY].astype(str).agg("|".join, axis=1).values

    def iter_sp(d):
        for v in d.values():
            if isinstance(v, dict):
                if "train" in v and "test" in v:
                    yield v
                else:
                    yield from iter_sp(v)

    n_checked, overlap_mod, overlap_key = 0, 0, 0
    for sp in iter_sp(splits):
        n_checked += 1
        if set(mods[sp["train"]]) & set(mods[sp["test"]]):
            overlap_mod += 1
        if set(keys[sp["train"]]) & set(keys[sp["test"]]):
            overlap_key += 1
    need_group = (mode == "group_kfold")
    ok = (overlap_key == 0) and (overlap_mod == 0 if need_group else True)
    lines = [f"  检查划分单元数: {n_checked}",
             f"  学生级不相交: {'PASS' if overlap_key == 0 else f'FAIL ({overlap_key} 处)'}",
             (f"  模块级不相交: {'PASS' if overlap_mod == 0 else f'FAIL ({overlap_mod} 处)'}"
              if need_group else
              f"  模块级重叠: {overlap_mod}/{n_checked} 处（随机类划分的设计使然，非泄漏）")]
    return ok, lines


def main():
    ap = argparse.ArgumentParser(description="paper2 数据层：特征派生 + 划分生成")
    ap.add_argument("--modes", default="random,stratified,group_kfold,wang,cv5x2")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    df = load_or_build(verbose=True)
    print("[data] shape:", df.shape, "| 目标分布:", df.target.value_counts().sort_index().to_dict())

    # 分组变量落盘
    gp = os.path.join(OUTDIR, "p2_data_groups.csv")
    df[KEY].to_csv(gp, index=False)
    print("[data] 分组变量 ->", gp)

    for mode in args.modes.split(","):
        splits = make_splits(df, mode, seeds=seeds, n_folds=args.folds)
        out = os.path.join(OUTDIR, f"p2_data_splits_{mode}.json")
        payload = {"mode": mode, "seeds": seeds, "n_folds": args.folds, "splits": splits}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        ok, lines = leakage_report(df, splits, mode)
        print(f"[data] 划分 {mode} -> {out} | 泄漏自检:")
        for l in lines:
            print(l)
        # 打印规模
        s0 = splits[seeds[0]]
        if isinstance(s0, dict) and "train" in s0:          # random/stratified/wang
            print(f"        (seed0) train={len(s0['train'])} val={len(s0['val'])} "
                  f"test={len(s0['test'])}")
        elif mode == "group_kfold":
            sp = s0[0]
            print(f"        (seed0 fold0) train={len(sp['train'])} val={len(sp['val'])} "
                  f"test={len(sp['test'])} | 测试模块={sorted(set(df.code_module.values[sp['test']]))}")
        else:                                                # cv5x2
            sp = s0[0]["0"]
            print(f"        (seed0 rep0 fold0) train={len(sp['train'])} val={len(sp['val'])} "
                  f"test={len(sp['test'])}")


if __name__ == "__main__":
    main()
