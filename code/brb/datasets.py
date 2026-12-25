"""教育领域数据集统一加载接口。

5 个数据集覆盖：中学（葡萄牙语/数学）、大学（辍学/学业表现）、早期预警。
统一返回 dict(X, y, task, name, feature_names, n_cons, source)
"""
import csv
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _read_oulad():
    """读取 OULAD 的 7 个 CSV（zip 解压后放在 data/oulad/ 下）。

    返回 dict[表名 -> list[dict]]。缺少文件时抛出带说明的 FileNotFoundError。
    """
    import zipfile

    d = os.path.join(DATA_DIR, "oulad")
    zpath = os.path.join(DATA_DIR, "oulad.zip")
    if not os.path.isdir(d) and os.path.exists(zpath):
        with zipfile.ZipFile(zpath) as z:
            z.extractall(d)
    if not os.path.isdir(d):
        raise FileNotFoundError(
            "OULAD 数据缺失：需要 data/oulad.zip 或 data/oulad/ 目录。"
            "下载地址 https://archive.ics.uci.edu/dataset/349/oulad"
            "（本机对该域限速 ~23KB/s，完整 zip 约 100MiB）")
    tabs = {}
    for fn in ["courses", "assessments", "vle", "studentAssessment",
               "studentInfo", "studentRegistration", "studentVle"]:
        p = os.path.join(d, fn + ".csv")
        if not os.path.exists(p):
            raise FileNotFoundError(f"OULAD 缺少文件: {p}")
        with open(p, encoding="utf-8-sig") as f:
            tabs[fn] = list(csv.DictReader(f))
    return tabs


def _oulad_features(weeks=4):
    """OULAD 样本构造 + pickle 缓存。任务：前 weeks 周 VLE 点击量预测最终成绩（回归）。

    特征 3 个：sum_click / n_active(有活动的天数) / n_sites(不同站点数)；
    标签 Distinction=3, Pass=2, Fail=1, Withdrawn=0（0~3 有序刻度）。
    只保留前 N 周有 VLE 点击记录且最终成绩非空的学生。

    性能：studentVle.csv 453MB，仅读入内存 ~25s + 聚合 ~5s，而 evaluate_config
    每次调用都会 load() —— OULAD 训练 99% 的时间耗在重复加载上（108 次训练
    16min 中 load 约 15min）。缓存检查必须早于 _read_oulad()，否则白读 453MB。
    键含 studentInfo/studentVle 的 mtime，源变动自动失效；多进程 spawn worker
    共享缓存，原子替换（mkstemp+os.replace）避免读到半个文件。
    """
    import pickle
    import tempfile

    cache = os.path.join(tempfile.gettempdir(), f"oulad_feat_w{weeks}.pkl")
    srcs = [os.path.join(DATA_DIR, "oulad", f + ".csv")
            for f in ("studentInfo", "studentVle")]
    if os.path.exists(cache) and all(os.path.exists(p) for p in srcs) \
            and os.path.getmtime(cache) > max(os.path.getmtime(p) for p in srcs):
        try:
            with open(cache, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass  # 缓存损坏则重新构造
    tabs = _read_oulad()
    si = tabs["studentInfo"]
    sv = tabs["studentVle"]
    # code_module+code_presentation+id_student 唯一标识一名学生在一个模块实例中的记录
    cut = weeks * 7  # OULAD 的 date 是从模块开始的天数
    agg = {}
    for r in sv:
        dt = int(r["date"])
        if dt > cut:
            continue
        k = (r["code_module"], r["code_presentation"], r["id_student"])
        a = agg.setdefault(k, {"click": 0, "days": set(), "sites": set()})
        a["click"] += int(r["sum_click"])
        a["days"].add(dt)
        a["sites"].add(r["id_site"])

    res = {"Distinction": 3, "Pass": 2, "Fail": 1, "Withdrawn": 0}
    rows = []
    for r in si:
        k = (r["code_module"], r["code_presentation"], r["id_student"])
        a = agg.get(k)
        if a is None or r["final_result"] not in res:
            continue
        rows.append(dict(
            module=r["code_module"], presentation=r["code_presentation"],
            gender=r["gender"], region=r["region"],
            highest_education=r["highest_education"], imd_band=r["imd_band"],
            age_band=r["age_band"], disability=r["disability"],
            studied_credits=r["studied_credits"],
            sum_click=a["click"], n_days=len(a["days"]), n_sites=len(a["sites"]),
            y=float(res[r["final_result"]])))
    if not rows:
        raise ValueError("OULAD 特征构造结果为空——请检查 studentVle/studentInfo 是否匹配")
    try:  # 原子写入，多进程下先到先写、后者替换
        fd, tmp = tempfile.mkstemp(dir=tempfile.gettempdir(), suffix=".pkl")
        with os.fdopen(fd, "wb") as f:
            pickle.dump(rows, f)
        os.replace(tmp, cache)
    except Exception:
        pass  # 缓存失败不影响正确性
    return rows



def _read_uci(name, sep=";", enc="utf-8-sig"):
    with open(os.path.join(DATA_DIR, name), encoding=enc) as f:
        return list(csv.DictReader(f, delimiter=sep))


def _grade5(g):
    """G3 -> 5 档：F(0-9) D(10-11) C(12-13) B(14-15) A(16-19)。"""
    g = np.asarray(g, dtype=np.float64)
    lab = np.zeros(len(g), dtype=np.int64)
    lab[g >= 10] = 1
    lab[g >= 12] = 2
    lab[g >= 14] = 3
    lab[g >= 16] = 4
    return lab


def load(name):
    """返回 dict：X(float64 2-D), y, task('reg'|'cls'), n_cons, feature_names, source, n。

    groups : 分组标签数组（学校/课程等上下文标识），用于 LODO 外部验证。
             分组变量在原始 CSV 中本就存在，此前未纳入返回；LODO 时才需要。
             POR/MAT 只有 2 所学校 -> 属极端外推，仅作补充实验。
    """
    if name == "por_reg":
        r = _read_uci("student-por.csv")
        X = np.column_stack([[float(x["G1"]) for x in r], [float(x["G2"]) for x in r]])
        y = np.array([float(x["G3"]) for x in r])
        return dict(name="POR-Reg", X=X, y=y, task="reg", n_cons=5,
                    feature_names=["G1 (1st period grade)", "G2 (2nd period grade)"],
                    groups=np.array([x["school"] for x in r]),
                    source="UCI 320 Student Performance (Portuguese)")

    if name == "mat_reg":
        r = _read_uci("student-mat.csv")
        X = np.column_stack([[float(x["G1"]) for x in r], [float(x["G2"]) for x in r]])
        y = np.array([float(x["G3"]) for x in r])
        return dict(name="MAT-Reg", X=X, y=y, task="reg", n_cons=5,
                    feature_names=["G1 (1st period grade)", "G2 (2nd period grade)"],
                    groups=np.array([x["school"] for x in r]),
                    source="UCI 320 Student Performance (Mathematics)")

    if name == "por_early_cls":
        # 早期预警：不含任何历史成绩，只用学习行为
        r = _read_uci("student-por.csv")
        X = np.column_stack([[float(x["studytime"]) for x in r],
                             [float(x["failures"]) for x in r],
                             [float(x["absences"]) for x in r]])
        y = _grade5([float(x["G3"]) for x in r])
        return dict(name="POR-Early-Cls", X=X, y=y, task="cls", n_cons=5,
                    feature_names=["studytime", "failures", "absences"],
                    groups=np.array([x["school"] for x in r]),
                    source="UCI 320 Student Performance (Portuguese)")

    if name == "dropout_cls":
        r = _read_uci("uci697.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([[float(x["Admission grade"]) for x in r],
                             [float(x["Curricular units 1st sem (approved)"]) for x in r],
                             [float(x["Curricular units 1st sem (grade)"]) for x in r]])
        m = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
        y = np.array([m[x["Target"]] for x in r], dtype=np.int64)
        return dict(name="HE-Dropout", X=X, y=y, task="cls", n_cons=3,
                    feature_names=["Admission grade", "1st sem units approved", "1st sem grade"],
                    # Course = 课程代码，17 组，是本批唯一分组数充足(>5)的上下文变量
                    groups=np.array([x["Course"] for x in r]),
                    source="UCI 697 Predict Students' Dropout and Academic Success")

    if name == "hese_reg":
        r = _read_uci("uci856.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([
            [float(x["Weekly study hours"]) for x in r],
            [float(x["Cumulative grade point average in the last semester (/4.00)"]) for x in r],
            [float(x["Expected Cumulative grade point average in the graduation (/4.00)"]) for x in r]])
        y = np.array([float(x["OUTPUT Grade"]) for x in r])
        return dict(name="HESE-Reg", X=X, y=y, task="reg", n_cons=5,
                    feature_names=["Weekly study hours", "GPA last semester", "Expected GPA"],
                    # Course ID = 9 组但极不均衡（66/2/8/4/7/8/15/14/21），
                    # LODO 时需用 min_group_n 剔除 n<10 的小组，否则一次留出即极端外推
                    groups=np.array([x["Course ID"] for x in r]),
                    source="UCI 856 Higher Education Students Performance Evaluation")

    if name == "dropout_prev":
        # 同一份 uci697 数据、同一组 3 个特征，仅把分组变量换成 Previous qualification
        # （入学前置学历）。与 dropout_cls 的区别**只有 groups**，因此两者的 LODO
        # 差异可干净地归因于"分组轴不同"，而非特征或样本不同。
        # 注意：该变量极不均衡——组 1 占 3717/4424（84%），且标签随组剧烈变化
        # （组 5/9/14 全 Dropout），是比 Course 更"语义化"的上下文轴。
        r = _read_uci("uci697.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([[float(x["Admission grade"]) for x in r],
                             [float(x["Curricular units 1st sem (approved)"]) for x in r],
                             [float(x["Curricular units 1st sem (grade)"]) for x in r]])
        m = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
        y = np.array([m[x["Target"]] for x in r], dtype=np.int64)
        return dict(name="HE-Dropout-Prev", X=X, y=y, task="cls", n_cons=3,
                    feature_names=["Admission grade", "1st sem units approved", "1st sem grade"],
                    groups=np.array([x["Previous qualification"] for x in r]),
                    source="UCI 697, grouped by Previous qualification (17 groups)")

    if name == "uci697_appmode":
        # uci697 的第三个分组轴：Application mode（申请方式，18 组）。
        # 最大组占 38.6%（未越 70% 线），可用折 14，是 uci697 上除 Course 外
        # 分组数最充足的轴。组间 Dropout 率 0%~100%，标签语义差异大。
        r = _read_uci("uci697.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([[float(x["Admission grade"]) for x in r],
                             [float(x["Curricular units 1st sem (approved)"]) for x in r],
                             [float(x["Curricular units 1st sem (grade)"]) for x in r]])
        m = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
        y = np.array([m[x["Target"]] for x in r], dtype=np.int64)
        return dict(name="HE-Dropout-AppMode", X=X, y=y, task="cls", n_cons=3,
                    feature_names=["Admission grade", "1st sem units approved", "1st sem grade"],
                    groups=np.array([x["Application mode"] for x in r]),
                    source="UCI 697, grouped by Application mode (18 groups)")

    if name == "uci697_motherqual":
        # uci697 的第四个分组轴：Mother's qualification（母亲学历，29 组）。
        # 最大组占 24.2%（最均衡的一个轴），可用折 10。注意有大量 n<10 的稀有取值。
        r = _read_uci("uci697.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([[float(x["Admission grade"]) for x in r],
                             [float(x["Curricular units 1st sem (approved)"]) for x in r],
                             [float(x["Curricular units 1st sem (grade)"]) for x in r]])
        m = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
        y = np.array([m[x["Target"]] for x in r], dtype=np.int64)
        return dict(name="HE-Dropout-MotherQual", X=X, y=y, task="cls", n_cons=3,
                    feature_names=["Admission grade", "1st sem units approved", "1st sem grade"],
                    groups=np.array([x["Mother's qualification"] for x in r]),
                    source="UCI 697, grouped by Mother's qualification (29 groups)")

    if name == "uci856_mother":
        # 同一份 uci856 数据、同一组 3 个特征，仅把分组变量从 Course ID 换成
        # Mother's education（母亲教育程度）。这是 uci856 上的**第二个分组轴**，
        # 用于检验"跨上下文退化"是否只是 Course ID 这一单一变量的产物。
        # 分组结构（已验证）：6 个唯一值，最大组占 37.2%（未达 70% 的极端不均衡线），
        # 但仅 4 组满足 n>=10，总样本 n=145 偏小 -> 统计功效有限，只作**辅助佐证**。
        # Mother's education（母亲教育程度）。这是 uci856 上的**第二个分组轴**，
        # 用于检验"跨上下文退化"是否只是 Course ID 这一单一变量的产物。
        # 分组结构（已验证）：6 个唯一值，最大组占 37.2%（未达 70% 的极端不均衡线），
        # 但仅 4 组满足 n>=10，总样本 n=145 偏小 -> 统计功效有限，只作**辅助佐证**。
        r = _read_uci("uci856.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([
            [float(x["Weekly study hours"]) for x in r],
            [float(x["Cumulative grade point average in the last semester (/4.00)"]) for x in r],
            [float(x["Expected Cumulative grade point average in the graduation (/4.00)"]) for x in r]])
        y = np.array([float(x["OUTPUT Grade"]) for x in r])
        return dict(name="HESE-Reg-Mother", X=X, y=y, task="reg", n_cons=5,
                    feature_names=["Weekly study hours", "GPA last semester", "Expected GPA"],
                    groups=np.array([x["Mother's education"] for x in r]),
                    source="UCI 856, grouped by Mother's education (6 groups)")

    if name == "oulad_reg":
        # OULAD：前 4 周 VLE 交互预测最终成绩（回归）。
        # 默认分组轴 = code_module（模块代码，OULAD 上最自然的"课程/上下文"单位）。
        # 与其它 LODO 数据集的关系：这是**第三份独立原始数据**，
        # 用于解决"47/48 退化只来自 uci697/uci856 两份数据"的独立性缺陷。
        rows = _oulad_features(weeks=4)
        X = np.column_stack([[float(r["sum_click"]) for r in rows],
                             [float(r["n_days"]) for r in rows],
                             [float(r["n_sites"]) for r in rows]])
        y = np.array([r["y"] for r in rows], dtype=np.float64)
        return dict(name="OULAD-Reg", X=X, y=y, task="reg", n_cons=5,
                    feature_names=["VLE clicks (wk1-4)", "active days (wk1-4)",
                                   "distinct sites (wk1-4)"],
                    groups=np.array([r["module"] for r in rows]),
                    source="OULAD (UCI 349), grouped by code_module")

    if name == "oulad_pres":
        # 同一份 OULAD 数据，分组轴换成 code_presentation（模块实例/开课学期）。
        # 与 oulad_reg 共享 X/y，仅 groups 不同 -> 干净的分组轴消融。
        rows = _oulad_features(weeks=4)
        X = np.column_stack([[float(r["sum_click"]) for r in rows],
                             [float(r["n_days"]) for r in rows],
                             [float(r["n_sites"]) for r in rows]])
        y = np.array([r["y"] for r in rows], dtype=np.float64)
        return dict(name="OULAD-Pres", X=X, y=y, task="reg", n_cons=5,
                    feature_names=["VLE clicks (wk1-4)", "active days (wk1-4)",
                                   "distinct sites (wk1-4)"],
                    groups=np.array([r["presentation"] for r in rows]),
                    source="OULAD (UCI 349), grouped by code_presentation")

    if name in ("oulad_region", "oulad_imd", "oulad_education"):
        # 同一份 OULAD 数据、同一组 3 个特征，仅把分组变量换成人口统计学轴
        # （region 13 组 / imd_band 11 组 / highest_education 5 组，最大组 10.6%~43.1%）。
        # 与 oulad_reg 的区别**只有 groups**，用于把分组轴样本从 8 提到 11。
        col = {"oulad_region": "region", "oulad_imd": "imd_band",
               "oulad_education": "highest_education"}[name]
        rows = _oulad_features(weeks=4)
        X = np.column_stack([[float(r["sum_click"]) for r in rows],
                             [float(r["n_days"]) for r in rows],
                             [float(r["n_sites"]) for r in rows]])
        y = np.array([r["y"] for r in rows], dtype=np.float64)
        nm = {"oulad_region": "OULAD-Region", "oulad_imd": "OULAD-IMD",
              "oulad_education": "OULAD-Education"}[name]
        return dict(name=nm, X=X, y=y, task="reg", n_cons=5,
                    feature_names=["VLE clicks (wk1-4)", "active days (wk1-4)",
                                   "distinct sites (wk1-4)"],
                    groups=np.array([r[col] for r in rows]),
                    source=f"OULAD (UCI 349), grouped by {col}")

    if name in ("uci697_apporder", "uci697_fatherqual", "uci697_motherocc",
                "uci697_unemp", "uci697_infl", "uci697_gdp"):
        # 同一份 uci697 数据、同一组 3 个特征，仅把分组变量换成新轴
        # （用于把分组轴样本从 11 扩充，检验轴级相关性的功效敏感性）。
        # 注意：Target 被排除（按标签分组=泄漏）；Admission grade /
        # (grade) 等 600+ 唯一值的连续列被排除（过度离散化，折太碎）。
        col = {"uci697_apporder": "Application order",
               "uci697_fatherqual": "Father's qualification",
               "uci697_motherocc": "Mother's occupation",
               "uci697_unemp": "Unemployment rate",
               "uci697_infl": "Inflation rate",
               "uci697_gdp": "GDP"}[name]
        nm = {"uci697_apporder": "HE-Dropout-AppOrder",
              "uci697_fatherqual": "HE-Dropout-FatherQual",
              "uci697_motherocc": "HE-Dropout-MotherOcc",
              "uci697_unemp": "HE-Dropout-Unemp",
              "uci697_infl": "HE-Dropout-Infl",
              "uci697_gdp": "HE-Dropout-GDP"}[name]
        r = _read_uci("uci697.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([[float(x["Admission grade"]) for x in r],
                             [float(x["Curricular units 1st sem (approved)"]) for x in r],
                             [float(x["Curricular units 1st sem (grade)"]) for x in r]])
        m = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
        y = np.array([m[x["Target"]] for x in r], dtype=np.int64)
        return dict(name=nm, X=X, y=y, task="cls", n_cons=3,
                    feature_names=["Admission grade", "1st sem units approved", "1st sem grade"],
                    groups=np.array([x[col] for x in r]),
                    source=f"UCI 697, grouped by {col}")

    if name in ("uci697_ev1sem", "uci697_ev2sem", "uci697_en1sem",
                "uci697_en2sem", "uci697_ap2sem", "uci697_cr1sem",
                "uci697_cr2sem", "uci697_we1sem", "uci697_we2sem",
                "uci697_faocc", "uci697_nac", "uci697_marital"):
        # uci697 第三批 12 个分组轴（v14 轮 S5 语义距离扩轴用）。
        # 来源：全 37 列扫描的 22 个 ★ 候选（唯一值>=3、可用折>=3、排除 Target/
        # 3 个 X 特征/Admission grade 等 600+ 唯一值过度离散列/Age 33 折过碎），
        # 扣除已用的 10 个（Course/AppMode/PrevQual/MotherQual + 六轴扩充的 6 个）
        # 后剩余的 12 个。与 dropout_cls 共享同一份 X/y，仅 groups 不同。
        col = {"uci697_ev1sem": "Curricular units 1st sem (evaluations)",
               "uci697_ev2sem": "Curricular units 2nd sem (evaluations)",
               "uci697_en1sem": "Curricular units 1st sem (enrolled)",
               "uci697_en2sem": "Curricular units 2nd sem (enrolled)",
               "uci697_ap2sem": "Curricular units 2nd sem (approved)",
               "uci697_cr1sem": "Curricular units 1st sem (credited)",
               "uci697_cr2sem": "Curricular units 2nd sem (credited)",
               "uci697_we1sem": "Curricular units 1st sem (without evaluations)",
               "uci697_we2sem": "Curricular units 2nd sem (without evaluations)",
               "uci697_faocc": "Father's occupation",
               "uci697_nac": "Nacionality",
               "uci697_marital": "Marital Status"}[name]
        nm = {"uci697_ev1sem": "HE-Dropout-1stEval",
              "uci697_ev2sem": "HE-Dropout-2ndEval",
              "uci697_en1sem": "HE-Dropout-1stEnrolled",
              "uci697_en2sem": "HE-Dropout-2ndEnrolled",
              "uci697_ap2sem": "HE-Dropout-2ndApproved",
              "uci697_cr1sem": "HE-Dropout-1stCredited",
              "uci697_cr2sem": "HE-Dropout-2ndCredited",
              "uci697_we1sem": "HE-Dropout-1stNoEval",
              "uci697_we2sem": "HE-Dropout-2ndNoEval",
              "uci697_faocc": "HE-Dropout-FatherOcc",
              "uci697_nac": "HE-Dropout-Nacionality",
              "uci697_marital": "HE-Dropout-Marital"}[name]
        r = _read_uci("uci697.csv", sep=",", enc="utf-8-sig")
        X = np.column_stack([[float(x["Admission grade"]) for x in r],
                             [float(x["Curricular units 1st sem (approved)"]) for x in r],
                             [float(x["Curricular units 1st sem (grade)"]) for x in r]])
        m = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
        y = np.array([m[x["Target"]] for x in r], dtype=np.int64)
        return dict(name=nm, X=X, y=y, task="cls", n_cons=3,
                    feature_names=["Admission grade", "1st sem units approved", "1st sem grade"],
                    groups=np.array([x[col] for x in r]),
                    source=f"UCI 697, grouped by {col}")

    raise ValueError(f"unknown dataset: {name}")


ALL = ["por_reg", "mat_reg", "por_early_cls", "dropout_cls", "hese_reg"]


def describe():
    """打印 5 个数据集的概览（样本量、任务、类别分布）。"""
    out = []
    for k in ALL:
        d = load(k)
        n = len(d["y"])
        if d["task"] == "cls":
            cnt = np.bincount(d["y"], minlength=d["n_cons"])
            extra = "class dist " + "/".join(str(int(c)) for c in cnt)
        else:
            extra = f"y {d['y'].min():.1f}..{d['y'].max():.1f} mean {d['y'].mean():.2f}"
        out.append(f"{k:<15} {d['name']:<16} n={n:<5} attrs={len(d['feature_names'])} "
                   f"{d['task']}  {extra}")
    return "\n".join(out)


if __name__ == "__main__":
    print(describe())
