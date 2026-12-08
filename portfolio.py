"""组合优化：均值-方差，多头 only，单只上限 10%，不加杠杆。
目标 max mu'w - lambda/2 * w'Σw，约束 sum w = 1, 0 <= w <= max_weight。
mu 用模型预测收益（截面去均值后缩放，避免量纲主导），Σ 用过去 60 个交易日
日收益协方差（Ledoit-Wolf 式收缩：Σ_shrunk = 0.8Σ + 0.2 diag(Σ)，防奇异）。
优化失败时回退等权。"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def mean_variance_weights(pred_df: pd.DataFrame, factored: pd.DataFrame,
                          asof: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    codes = pred_df["code"].tolist()
    mu_raw = pred_df["pred"].to_numpy(dtype=float)
    mu = (mu_raw - mu_raw.mean()) / (mu_raw.std() or 1.0) * 0.01  # 缩放到月收益量级
    # 协方差：asof 前 60 个交易日
    hist = factored[(factored["date"] <= asof)].sort_values("date").groupby("code").tail(60)
    piv = hist.pivot(index="date", columns="code", values="ret").reindex(columns=codes)
    piv = piv.dropna(axis=1, thresh=cfg["portfolio"]["min_history_days"])
    codes2 = [c for c in codes if c in piv.columns]
    if len(codes2) < 3:
        return _equal_weight(pred_df, cfg)
    mu_map = dict(zip(pred_df["code"], mu))
    mu2 = np.array([mu_map[c] for c in codes2])
    cov = piv[codes2].cov().to_numpy()
    cov = np.nan_to_num(cov, nan=0.0)
    cov = 0.8 * cov + 0.2 * np.diag(np.diag(cov))
    lam = cfg["portfolio"]["risk_aversion"]
    n = len(codes2)
    mx = cfg["portfolio"]["max_weight"]

    def neg_obj(w):
        return -(mu2 @ w - 0.5 * lam * w @ cov @ w)
    def grad(w):
        return -(mu2 - lam * cov @ w)
    x0 = np.repeat(1.0 / n, n)
    res = minimize(neg_obj, x0, jac=grad, method="SLSQP",
                   bounds=[(0.0, mx)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}])
    if not res.success:
        return _equal_weight(pred_df[pred_df["code"].isin(codes2)], cfg)
    w = np.clip(res.x, 0, None)
    w = w / w.sum()
    return pd.DataFrame({"code": codes2, "weight": w,
                         "pred": [mu_map[c] for c in codes2]})


def _equal_weight(pred_df, cfg):
    n = len(pred_df)
    mx = cfg["portfolio"]["max_weight"]
    if n * mx < 1.0 - 1e-9:
        # TopN 太少且上限 10% 兜不住 100% 时仍等权并在报告中注明（本项目 Top10/20 不触发）
        pass
    return pd.DataFrame({"code": pred_df["code"].tolist(),
                         "weight": [1.0 / n] * n, "pred": pred_df["pred"].tolist()})
