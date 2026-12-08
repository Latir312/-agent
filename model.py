"""随机森林预测下月收益：时间顺序切分，不打乱。"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

FEATURES = ["mom20", "mom60", "vol20", "turnover", "size", "value_pe", "value_pb"]
# 默认/基线仍用 FEATURES（7 个），历史数字不动。
# ALL_FEATURES = 全部能算的因子池（23 个）；策略模式 train() 可传 features 参数
# 只训选中的子集，build_training_samples 的行里 23 列都带上（新因子早期为 NA，
# train()/evaluate 按实际 feats dropna，不影响默认模式）。
from factors import ALL_FACTORS as ALL_FEATURES  # noqa: E402  (factors.py 只依赖 numpy/pandas，无循环引用)


def build_training_samples(factored, rebalance_dates):
    """每个调仓日（训练期）生成样本：因子截面 + 下月收益标签。
    标签 = 下个调仓日之前最后一个交易日收盘价 / 本调仓日收盘价 - 1，
    其中本调仓日收盘价取 asof 当日或之前最近交易日收盘价。"""
    from factors import snapshot_factors
    rows = []
    for i, d in enumerate(rebalance_dates):
        if i + 1 >= len(rebalance_dates):
            break
        nxt = rebalance_dates[i + 1]
        snap = snapshot_factors(factored, d)
        if snap.empty:
            continue
        # 预取本期价格段，避免逐只全表扫描
        seg = factored[(factored["date"] > d) & (factored["date"] < nxt)]
        base_map = {}
        for code, grp in factored[factored["date"] <= d].groupby("code"):
            base_map[code] = grp.sort_values("date").iloc[-1]["close"]
        end_map = {}
        for code, grp in seg.groupby("code"):
            end_map[code] = grp.sort_values("date").iloc[-1]["close"]
        for _, r in snap.iterrows():
            if r["code"] not in end_map or r["code"] not in base_map:
                continue
            p0, p1 = base_map[r["code"]], end_map[r["code"]]
            if p0 and p0 > 0:
                row = {"date": d, "code": r["code"], "label": p1 / p0 - 1}
                for f in ALL_FEATURES:
                    row[f] = r[f]
                rows.append(row)
    df = pd.DataFrame(rows)
    # size 全缺（Baostock）时去掉该列，避免全 NA 特征
    return df


def train(df: pd.DataFrame, cfg: dict, features=None):
    """features 为 None 时用默认 FEATURES（7 个，基线口径）；
    策略模式由引擎传选中因子列表，只训那几列。"""
    use = list(features) if features is not None else FEATURES
    feats = [f for f in use if f in df.columns and df[f].notna().any()]
    dropped = [f for f in use if f not in feats]
    if dropped:
        # 大声报错而不是静默丢列：2026-11-12 教训——训练期 turnover/size/value
        # 全缺时模型实际只剩 3 个因子，却按 7 因子汇报，两个月没人发现。
        print("=" * 70)
        print(f"WARNING: 以下宣称的因子在训练样本里全是缺失，已被丢弃：{dropped}")
        print(f"实际用于训练的因子只有：{feats}，请核对数据源是否缺失！")
        print("=" * 70)
    df = df.dropna(subset=feats).copy()
    df = df.sort_values("date")
    n = len(df)
    cut = int(n * 0.8)
    tr, va = df.iloc[:cut], df.iloc[cut:]
    m = RandomForestRegressor(
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        min_samples_leaf=cfg["model"]["min_samples_leaf"],
        random_state=cfg["model"]["random_state"], n_jobs=-1)
    m.fit(tr[feats], tr["label"])
    pred_va = m.predict(va[feats]) if len(va) else np.array([])
    metrics = {
        "n_train": int(len(tr)), "n_valid": int(len(va)),
        "valid_rmse": float(np.sqrt(mean_squared_error(va["label"], pred_va))) if len(va) else None,
        "valid_corr": float(np.corrcoef(va["label"], pred_va)[0, 1]) if len(va) > 2 else None,
        "features": feats,
        "importance": dict(zip(feats, [float(x) for x in m.feature_importances_])),
    }
    # 用全部训练样本重训最终模型（验证仅用于报告指标）
    m.fit(df[feats], df["label"])
    return m, feats, metrics


def predict(model, feats, snap: pd.DataFrame) -> pd.DataFrame:
    d = snap.dropna(subset=feats).copy()
    d["pred"] = model.predict(d[feats])
    return d.sort_values("pred", ascending=False).reset_index(drop=True)
