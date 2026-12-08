"""补充（补全版）：对固定切分里看起来转正的候选做滚动向前验证，
看是不是 2 个月验证窗口的偶然。EXT 组与 TRUE7 组（真正 7 因子）各跑
LGBM-clf / RF-rank / LGBM-rel 三种。输入为 daily_tushare_filled.parquet。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import model_trial_filled as mt
from factors import add_raw_factors
from backtest import rebalance_dates
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb

cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
daily = pd.read_parquet(ROOT / cfg["data"]["cache_dir"] / "daily_tushare_filled.parquet")
daily["date"] = pd.to_datetime(daily["date"])
factored = mt.add_ext_factors(add_raw_factors(daily, cfg))
all_rebal = rebalance_dates(daily, cfg["data"]["train_start"], "2025-06-30")
samples_ext = mt.build_samples(factored, all_rebal, mt.PRICE_EXT, mt.SIGN)
feats_ext = mt.avail_feats(samples_ext, mt.PRICE_EXT)
samples_true7 = mt.build_samples(factored, all_rebal, mt.TRUE7, mt.TRUE7_SIGN)
feats_7 = mt.avail_feats(samples_true7, mt.TRUE7)
print(f"EXT 样本 {len(samples_ext)} 条，可用因子 {feats_ext}；"
      f"TRUE7 样本 {len(samples_true7)} 条，可用因子 {feats_7}", flush=True)

rf_kw = dict(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                                 random_state=42, n_jobs=-1)
lgb_kw = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                                 min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                                                 random_state=42, n_jobs=-1, verbose=-1)
def wf(name, mode, samples, feats):
                dates = sorted(samples["date"].unique())
                ics, pearsons = [], []
                for k in range(6, len(dates)):
                                tr = samples[samples["date"] < dates[k]].dropna(subset=feats).copy()
                                va = samples[samples["date"] == dates[k]].dropna(subset=feats).copy()
                                if len(va) < 50 or len(tr) < 500:
                                                continue
                                if mode == "clf":
                                                med = tr.groupby("date")["label"].transform("median")
                                                y_tr = (tr["label"] > med).astype(int)
                                                m = lgb.LGBMClassifier(**{**lgb_kw, "objective": "binary"})
                                                m.fit(tr[feats], y_tr)
                                                pred = m.predict_proba(va[feats])[:, 1]
                                elif mode == "rank":
                                                tr["rank_label"] = tr.groupby("date")["label"].rank(pct=True)
                                                m = RandomForestRegressor(**rf_kw)
                                                m.fit(tr[feats], tr["rank_label"])
                                                pred = m.predict(va[feats])
                                elif mode == "rel":
                                                tr["rel_label"] = tr["label"] - tr.groupby("date")["label"].transform("mean")
                                                m = lgb.LGBMRegressor(**lgb_kw)
                                                m.fit(tr[feats], tr["rel_label"])
                                                pred = m.predict(va[feats])
                                if len(va) > 10:
                                                ics.append(float(pd.Series(va["label"].values).corr(
                                                                pd.Series(pred), method="spearman")))
                                                pearsons.append(float(np.corrcoef(va["label"], pred)[0, 1]))
                print(f"WF-{name}: 月数 {len(ics)}，平均 Pearson={np.mean(pearsons):.4f}，"
                                        f"平均 Spearman IC={np.mean(ics):.4f}，"
                                        f"正相关月 {sum(1 for x in pearsons if x > 0)}/{len(pearsons)}，"
                                        f"逐月 Pearson={[round(x, 3) for x in pearsons]}", flush=True)

wf("LGBM-clf-ext", "clf", samples_ext, feats_ext)
wf("RF-rank-ext", "rank", samples_ext, feats_ext)
wf("LGBM-rel-ext", "rel", samples_ext, feats_ext)
wf("LGBM-clf-7", "clf", samples_true7, feats_7)
wf("RF-rank-7", "rank", samples_true7, feats_7)
wf("LGBM-rel-7", "rel", samples_true7, feats_7)
