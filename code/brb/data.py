"""教育数据集加载。数据源：UCI Student Performance (Portuguese, 649 样本)。"""
import csv
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_por():
    """返回 (G1, G2, G3, studytime, absences)，均为 float 数组。"""
    path = os.path.join(DATA_DIR, "student-por.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    g1 = np.array([float(r["G1"]) for r in rows])
    g2 = np.array([float(r["G2"]) for r in rows])
    g3 = np.array([float(r["G3"]) for r in rows])
    st = np.array([float(r["studytime"]) for r in rows])
    ab = np.array([float(r["absences"]) for r in rows])
    return g1, g2, g3, st, ab


def split(n, n_train, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return idx[:n_train], idx[n_train:]


def metrics(y, yhat):
    """MAE / MSE / RMSE / R2 / VAF(%) / P10(%)。"""
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    err = yhat - y
    mae = np.mean(np.abs(err))
    mse = np.mean(err ** 2)
    rmse = np.sqrt(mse)
    sse = np.sum(err ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - sse / sst if sst > 0 else float("nan")
    vaf = (1 - np.var(err) / np.var(y)) * 100 if np.var(y) > 0 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(y) > 1e-9, np.abs(err) / np.abs(y), np.where(np.abs(err) <= 1e-6, 0.0, np.inf))
    p10 = np.mean(rel <= 0.10) * 100
    return dict(MAE=mae, MSE=mse, RMSE=rmse, R2=r2, VAF=vaf, P10=p10)
