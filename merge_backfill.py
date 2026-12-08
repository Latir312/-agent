"""把补拉的 daily_basic 快照并入日线，生成补全版数据文件。
对每个有快照的日期（14 个补拉日期 + 已有的 2025-06-03 快照），用快照的
turnover_rate/pe/pb/total_mv 覆盖 daily_tushare.parquet 里对应 (ts_code, date) 行的同名字段。
然后按股票前向填充（ffill）：快照日之间的日期沿用最近一次快照的值。
只向前填、不向后填（bfill），因此不含任何未来数据；2024-06-03 之前仍为 NA。
同时丢弃原文件里的代理换手率公式值与 2025-06-03 旧快照的前向填充值，
使四个字段全部来自 15 次真实快照（回测期的代理换手率也被快照真值替换）。
原文件不动；输出 daily_tushare_filled.parquet，并打印各阶段缺失率。
用法：.venv/bin/python merge_backfill.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SNAP_DIR = ROOT / "data" / "cache" / "daily_basic_by_date"
CACHE = ROOT / "data" / "cache"
COLS = ["turnover_rate", "pe", "pb", "total_mv"]
FIRST_SNAP = pd.Timestamp("2024-06-03")


def miss(df):
                return {c: round(float(df[c].isna().mean()), 3) for c in COLS}


def main():
                daily = pd.read_parquet(CACHE / "daily_tushare.parquet")
                daily["date"] = pd.to_datetime(daily["date"])
                n0 = len(daily)
                print(f"原日线 {n0} 行；补全前缺失率：{miss(daily)}")
                train0 = daily[daily["date"] < "2025-06-01"]
                print(f"训练期（<2025-06-01）补全前缺失率：{miss(train0)}")
                # 先清零：丢弃原文件里的代理换手率公式值与 2025-06-03 旧快照的前向填充值，
                # 使四个字段只来自 15 次真实快照；随后合并快照、再按股票前向填充。
                daily[COLS] = np.nan
                snap_files = sorted(SNAP_DIR.glob("*.parquet"))
                snap_0603 = CACHE / "snapshot_basic.parquet"
                total_covered = 0
                for f in snap_files:
                                df = pd.read_parquet(f)
                                date = pd.to_datetime(df["trade_date"].iloc[0], format="%Y%m%d")
                                n = merge_one(daily, df, date)
                                total_covered += n
                                print(f"{date.date()}：覆盖 {n} 个字段值")
                if snap_0603.exists():
                                df = pd.read_parquet(snap_0603)
                                date = pd.to_datetime(df["trade_date"].iloc[0], format="%Y%m%d")
                                n = merge_one(daily, df, date)
                                total_covered += n
                                print(f"{date.date()}（已有快照）：覆盖 {n} 个字段值")
                print(f"仅快照日有值时缺失率：{miss(daily)}")
                # 前向填充：每只股票沿用最近一次快照的值；不向后填，不引入未来数据。
                daily = daily.sort_values(["code", "date"]).reset_index(drop=True)
                for c in COLS:
                                daily[c] = daily.groupby("code")[c].transform(lambda s: s.ffill())
                print(f"前向填充后缺失率：{miss(daily)}")
                train = daily[daily["date"] < "2025-06-01"]
                print(f"训练期（<2025-06-01）前向填充后缺失率：{miss(train)}")
                assert len(daily) == n0, f"行数变化：{n0} -> {len(daily)}"
                pre = daily[daily["date"] < FIRST_SNAP]
                assert all(pre[c].isna().all() for c in COLS), "2024-06-03 之前不应有基本面值（前视泄漏）"
                out = CACHE / "daily_tushare_filled.parquet"
                daily.to_parquet(out, index=False)
                print(f"已写 {out}，共 {len(daily)} 行，覆盖 {total_covered} 个字段值")
                print(f"最终缺失率：{miss(daily)}；训练期：{miss(train)}")


def merge_one(daily, snap, date):
                snap = snap[["ts_code"] + COLS].copy()
                snap["date"] = date
                key = ["ts_code", "date"]
                merged = daily.merge(snap, on=key, how="left", suffixes=("", "_new"))
                n = 0
                for c in COLS:
                                mask = merged[f"{c}_new"].notna()
                                merged.loc[mask, c] = merged.loc[mask, f"{c}_new"]
                                n += int(mask.sum())
                                merged = merged.drop(columns=[f"{c}_new"])
                daily.drop(columns=[c for c in COLS if c in daily.columns], inplace=True)
                for c in COLS:
                                daily[c] = merged[c].values
                return n


if __name__ == "__main__":
                main()
