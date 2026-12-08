"""模型选型试验：在与生产完全相同的验证口径下比较候选模型/因子集。
主指标为验证集 Pearson 相关系数（与报告里 -0.021 同口径），另附逐月 Spearman IC 均值；
另做滚动向前（walk-forward）验证：每月用之前月份训练、预测当月，取 6 个月的平均 IC，
因为固定切分的验证集只有约 2-3 个月，单月噪声大。

重要发现（2026-11-12 核查）：生产模型实际只用了 3 个因子（mom20/mom60/vol20），
不是简历写的 7 个。原因：daily_basic 只在快照日 2025-06-03 调过 1 次，
PE/PB/总市值/换手率在训练期（2024-06 至 2025-05）全是 NA，前向填充也只从快照日往后填。
训练样本里 turnover/size/value_pe/value_pb 四列 100% 缺失，model.train 会自动丢掉这些列。
因此本试验的候选只分两组：PRICE3（生产实际用的 3 个价量因子）与 PRICE_EXT
（再加 6 个纯价量因子，全由缓存日线算出，无缺失）。
验证集约 1136 条，相关系数标准误约 1/sqrt(n) ≈ 0.03，+0.03 以内都可能是噪声。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PRICE3 = ["mom20", "mom60", "vol20"]
PRICE_EXT = PRICE3 + ["mom120", "ret5", "vol60", "amihud", "hl20", "volratio"]
SIGN = {"mom20": 1, "mom60": 1, "vol20": -1, "mom120": 1, "ret5": 1, "vol60": -1,
                                 "amihud": -1, "hl20": -1, "volratio": 1}


def add_ext_factors(factored):
                """只用价量字段（close/high/low/volume/amount）算扩展因子，无缺失。"""
                df = factored.sort_values(["code", "date"]).copy()
                g = df.groupby("code")
                df["mom120"] = g["close"].transform(lambda s: s / s.shift(120) - 1)
                df["ret5"] = g["close"].transform(lambda s: s / s.shift(5) - 1)
                df["vol60"] = g["ret"].transform(lambda s: s.rolling(60).std())
                amt = pd.to_numeric(df["amount"], errors="coerce") if "amount" in df.columns else np.nan
                df["amihud"] = (df["ret"].abs() / amt.replace(0, np.nan)).groupby(df["code"]).transform(
                                lambda s: s.rolling(20).mean())
                df["hl20"] = ((df["high"] - df["low"]) / df["close"]).groupby(df["code"]).transform(
                                lambda s: s.rolling(20).mean())
                df["volratio"] = df["volume"] / g["volume"].transform(lambda s: s.rolling(20).mean())
                return df


def snapshot_general(factored, asof, features, signs):
                """截面 winsorize 1%/99% + z-score（与 factors.snapshot_factors 同逻辑，通用因子列表）。"""
                sub = factored[factored["date"] <= asof].copy()
                if sub.empty:
                                return pd.DataFrame(columns=["code", "date"] + features)
                last = sub.sort_values("date").groupby("code").tail(1).copy()
                avail = [f for f in features if last[f].notna().any()]
                req = [f for f in avail if f != "size"] + (
                                ["size"] if "size" in avail and last["size"].notna().any() else [])
                last = last.dropna(subset=req)
                out = last[["code", "date"]].copy()
                for f in features:
                                if f not in avail:
                                                out[f] = np.nan
                                                continue
                                s = last[f].astype(float)
                                lo, hi = s.quantile(0.01), s.quantile(0.99)
                                s = s.clip(lo, hi)
                                out[f] = signs[f] * (s - s.mean()) / (s.std(ddof=0) or 1.0)
                return out.reset_index(drop=True)


def build_samples(factored, rebalance_dates, features, signs):
                """与 model.build_training_samples 同逻辑：调仓日因子截面 + 下月收益标签。"""
                rows = []
                for i, d in enumerate(rebalance_dates):
                                if i + 1 >= len(rebalance_dates):
                                                break
                                nxt = rebalance_dates[i + 1]
                                snap = snapshot_general(factored, d, features, signs)
                                if snap.empty:
                                                continue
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
                                                                for f in features:
                                                                                row[f] = r[f]
                                                                rows.append(row)
                return pd.DataFrame(rows)


def eval_metrics(df_valid, pred, is_score=False):
                """验证集指标：pooled Pearson 相关系数（主指标）、逐月 Spearman IC 均值、RMSE。"""
                y = df_valid["label"].to_numpy(dtype=float)
                p = np.asarray(pred, dtype=float)
                pearson = float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else float("nan")
                rmse = float(np.sqrt(np.mean((y - p) ** 2))) if not is_score else None
                tmp = pd.DataFrame({"date": df_valid["date"].values, "y": y, "p": p})
                ics = []
                for _, grp in tmp.groupby("date"):
                                if len(grp) > 10:
                                                ics.append(grp["y"].corr(grp["p"], method="spearman"))
                return {
                                "pearson": pearson,
                                "mean_monthly_spearman_ic": float(np.mean(ics)) if ics else None,
                                "rmse": rmse,
                                "n_valid": int(len(y)),
                                "n_valid_months": len(ics),
                                "corr_se": float(1.0 / np.sqrt(len(y))) if len(y) > 0 else None,
                }


def avail_feats(df, feats):
                """与 model.train 一致：只保留在样本里有非缺失值的因子。"""
                return [f for f in feats if f in df.columns and df[f].notna().any()]


def time_split(df, feats):
                """与 model.train 一致：按时间排序，前 80% 训练、后 20% 验证；丢弃任一特征缺失的行。"""
                feats = avail_feats(df, feats)
                df = df.dropna(subset=feats).copy().sort_values("date")
                n = len(df)
                cut = int(n * 0.8)
                return df.iloc[:cut], df.iloc[cut:], feats


def main():
                cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
                daily = pd.read_parquet(ROOT / cfg["data"]["cache_dir"] / "daily_tushare.parquet")
                daily["date"] = pd.to_datetime(daily["date"])
                print(f"日线 {len(daily)} 行，{daily['date'].min().date()} 至 {daily['date'].max().date()}，"
                                        f"{daily['code'].nunique()} 只", flush=True)

                from factors import add_raw_factors
                from backtest import rebalance_dates

                factored = add_raw_factors(daily, cfg)
                factored = add_ext_factors(factored)
                all_rebal = rebalance_dates(daily, cfg["data"]["train_start"], "2025-06-30")
                print(f"训练调仓日 {len(all_rebal)} 个", flush=True)

                samples3 = build_samples(factored, all_rebal, PRICE3, SIGN)
                samples_ext = build_samples(factored, all_rebal, PRICE_EXT, SIGN)
                print(f"PRICE3 样本：{len(samples3)} 条；PRICE_EXT 样本：{len(samples_ext)} 条",
                                        flush=True)
                for name, df, feats in [("PRICE3", samples3, PRICE3),
                                                                                                            ("PRICE_EXT", samples_ext, PRICE_EXT)]:
                                print(f"{name} 缺失率："
                                                        f"{ {f: round(float(df[f].isna().mean()), 3) for f in feats} }",
                                                        flush=True)

                tr3, va3, feats3 = time_split(samples3, PRICE3)
                tr_ext, va_ext, feats_ext = time_split(samples_ext, PRICE_EXT)
                print(f"PRICE3：训练 {len(tr3)} / 验证 {len(va3)}，实际用因子 {feats3}；"
                                        f"PRICE_EXT：训练 {len(tr_ext)} / 验证 {len(va_ext)}，实际用因子 {feats_ext}",
                                        flush=True)

                from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
                from sklearn.linear_model import Ridge
                from sklearn.metrics import roc_auc_score
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                import lightgbm as lgb

                rf_kw = dict(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                                                random_state=42, n_jobs=-1)
                lgb_kw = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                                                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                                                                random_state=42, n_jobs=-1, verbose=-1)

                results = {}

                def run_reg(name, model, tr, va, feats):
                                model.fit(tr[feats], tr["label"])
                                pred = model.predict(va[feats])
                                results[name] = eval_metrics(va, pred)
                                print(f"{name}: pearson={results[name]['pearson']:.4f} "
                                                        f"月均Spearman IC={results[name]['mean_monthly_spearman_ic']:.4f} "
                                                        f"rmse={results[name]['rmse']:.4f}", flush=True)

                # 固定切分（与生产同口径）：1. 基线 RF PRICE3（生产实际同款）
                run_reg("RF-3（基线，生产实际同款）",
                                        RandomForestRegressor(**rf_kw), tr3, va3, feats3)
                run_reg("LGBM-reg-3", lgb.LGBMRegressor(**lgb_kw), tr3, va3, feats3)
                run_reg("HistGBR-3",
                                        HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                                                                                                                max_depth=6, min_samples_leaf=20,
                                                                                                                                                                random_state=42),
                                        tr3, va3, feats3)
                run_reg("Ridge-3（线性）",
                                        make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                                        tr3, va3, feats3)
                run_reg("RF-3-shallow（浅树，防过拟合）",
                                        RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=50,
                                                                                                                        random_state=42, n_jobs=-1),
                                        tr3, va3, feats3)
                run_reg("RF-ext（加 6 个价量因子）",
                                        RandomForestRegressor(**rf_kw), tr_ext, va_ext, feats_ext)
                run_reg("LGBM-reg-ext（加 6 个价量因子）",
                                        lgb.LGBMRegressor(**lgb_kw), tr_ext, va_ext, feats_ext)

                # 分类：标签=下月收益是否高于当月截面中位数
                def run_clf(name, tr, va, feats):
                                med = tr.groupby("date")["label"].transform("median")
                                y_tr = (tr["label"] > med).astype(int)
                                med_va = va.groupby("date")["label"].transform("median")
                                y_va = (va["label"] > med_va).astype(int)
                                clf = lgb.LGBMClassifier(**{**lgb_kw, "objective": "binary"})
                                clf.fit(tr[feats], y_tr)
                                score = clf.predict_proba(va[feats])[:, 1]
                                m = eval_metrics(va, score, is_score=True)
                                m["auc"] = float(roc_auc_score(y_va, score))
                                results[name] = m
                                print(f"{name}: pearson(score,收益)={m['pearson']:.4f} "
                                                        f"月均Spearman IC={m['mean_monthly_spearman_ic']:.4f} "
                                                        f"AUC={m['auc']:.4f}", flush=True)

                run_clf("LGBM-clf-ext（涨跌分类+加因子）", tr_ext, va_ext, feats_ext)

                # 目标改为截面排名分位数
                def run_rank(name, tr, va, feats):
                                tr = tr.copy()
                                va = va.copy()
                                tr["rank_label"] = tr.groupby("date")["label"].rank(pct=True)
                                va["rank_label"] = va.groupby("date")["label"].rank(pct=True)
                                m = RandomForestRegressor(**rf_kw)
                                m.fit(tr[feats], tr["rank_label"])
                                pred = m.predict(va[feats])
                                results[name] = eval_metrics(va, pred, is_score=True)
                                print(f"{name}: pearson={results[name]['pearson']:.4f} "
                                                        f"月均Spearman IC={results[name]['mean_monthly_spearman_ic']:.4f}",
                                                        flush=True)

                run_rank("RF-rank-ext（目标=截面排名）", tr_ext, va_ext, feats_ext)

                # 目标改为相对收益（标签减当月截面均值）
                def run_rel(name, tr, va, feats):
                                tr = tr.copy()
                                va = va.copy()
                                tr["rel_label"] = tr["label"] - tr.groupby("date")["label"].transform("mean")
                                va["rel_label"] = va["label"] - va.groupby("date")["label"].transform("mean")
                                m = lgb.LGBMRegressor(**lgb_kw)
                                m.fit(tr[feats], tr["rel_label"])
                                pred = m.predict(va[feats])
                                results[name] = eval_metrics(va, pred, is_score=True)
                                print(f"{name}: pearson={results[name]['pearson']:.4f} "
                                                        f"月均Spearman IC={results[name]['mean_monthly_spearman_ic']:.4f}",
                                                        flush=True)

                run_rel("LGBM-rel-ext（目标=相对收益）", tr_ext, va_ext, feats_ext)

                # 滚动向前验证：每月用之前月份训练、预测当月，6 个月平均 IC
                def walk_forward(name, samples, feats, make_model):
                                dates = sorted(samples["date"].unique())
                                feats = avail_feats(samples, feats)
                                ics, pearsons = [], []
                                for k in range(6, len(dates)):
                                                tr = samples[samples["date"] < dates[k]].dropna(subset=feats)
                                                va = samples[samples["date"] == dates[k]].dropna(subset=feats)
                                                if len(va) < 50 or len(tr) < 500:
                                                                continue
                                                m = make_model()
                                                m.fit(tr[feats], tr["label"])
                                                pred = m.predict(va[feats])
                                                if len(va) > 10:
                                                                ics.append(float(pd.Series(va["label"].values).corr(
                                                                                pd.Series(pred), method="spearman")))
                                                                pearsons.append(float(np.corrcoef(va["label"], pred)[0, 1]))
                                wf = {"mean_spearman_ic": float(np.mean(ics)) if ics else None,
                                                         "mean_pearson": float(np.mean(pearsons)) if pearsons else None,
                                                         "n_months": len(ics),
                                                         "monthly_pearson": [round(x, 3) for x in pearsons],
                                                         "positive_months": int(sum(1 for x in pearsons if x > 0))}
                                results[f"WF-{name}"] = wf
                                print(f"WF-{name}: 6 个月平均 Pearson={wf['mean_pearson']:.4f} "
                                                        f"平均 Spearman IC={wf['mean_spearman_ic']:.4f} "
                                                        f"正收益月 {wf['positive_months']}/{wf['n_months']}，"
                                                        f"逐月 Pearson={wf['monthly_pearson']}", flush=True)

                walk_forward("RF-3", samples3, PRICE3,
                                                            lambda: RandomForestRegressor(**rf_kw))
                walk_forward("LGBM-3", samples3, PRICE3,
                                                            lambda: lgb.LGBMRegressor(**lgb_kw))
                walk_forward("RF-ext", samples_ext, PRICE_EXT,
                                                            lambda: RandomForestRegressor(**rf_kw))
                walk_forward("LGBM-ext", samples_ext, PRICE_EXT,
                                                            lambda: lgb.LGBMRegressor(**lgb_kw))

                json.dump(results, open(ROOT / "model_trial_results.json", "w", encoding="utf-8"),
                                                ensure_ascii=False, indent=2)
                lines = ["# 模型选型试验结果",
                                                 "",
                                                 "## 关键发现：生产模型实际只用了 3 个因子",
                                                 "daily_basic 只在快照日 2025-06-03 调过 1 次，PE/PB/总市值/换手率在训练期"
                                                 "（2024-06 至 2025-05）全是 NA，前向填充只从快照日往后填。训练样本里"
                                                 "turnover/size/value_pe/value_pb 四列 100% 缺失，model.train 自动丢列，"
                                                 "特征重要性只剩 mom20/mom60/vol20。简历写的 7 因子，训练时实际是 3 因子。",
                                                 "",
                                                 f"验证集 n={len(va3)}，相关系数标准误约 {1.0 / np.sqrt(len(va3)):.3f}，"
                                                 "+0.03 以内都可能是噪声；固定切分验证月数约 "
                                                 f"{results['RF-3（基线，生产实际同款）']['n_valid_months']} 个月。",
                                                 "",
                                                 "## 固定切分（前 80% 训练、后 20% 验证，与生产同口径）",
                                                 "",
                                                 "| 候选 | 验证 Pearson 相关系数 | 月均 Spearman IC | RMSE |",
                                                 "|---|---|---|---|"]
                for name, m in results.items():
                                if name.startswith("WF-"):
                                                continue
                                rmse = f"{m['rmse']:.4f}" if m.get("rmse") is not None else "-"
                                lines.append(f"| {name} | {m['pearson']:.4f} | "
                                                                                f"{m['mean_monthly_spearman_ic']:.4f} | {rmse} |")
                lines += ["", "## 滚动向前验证（每月用之前月份训练、预测当月，6 个月）", "",
                                                 "| 候选 | 6 个月平均 Pearson | 6 个月平均 Spearman IC | 正相关月份 |",
                                                 "|---|---|---|---|"]
                for name, m in results.items():
                                if not name.startswith("WF-"):
                                                continue
                                lines.append(f"| {name[3:]} | {m['mean_pearson']:.4f} | "
                                                                                f"{m['mean_spearman_ic']:.4f} | "
                                                                                f"{m['positive_months']}/{m['n_months']} |")
                lines += ["", "结论：以滚动向前平均 IC 为准（验证月数更多、更可信）；"
                                                         "若无候选明显转正（> +0.05），说明月频收益预测本身信号极弱，"
                                                         "下一步要么补拉 daily_basic 把 7 个因子真正补全（需多次调接口、受 1 次/小时限制），"
                                                         "要么换预测目标/ horizon，要么接受纯因子策略而非预测模型。"]
                open(ROOT / "model_trial_results.md", "w", encoding="utf-8").write("\n".join(lines))
                print("完成：model_trial_results.json / model_trial_results.md", flush=True)


if __name__ == "__main__":
                main()
