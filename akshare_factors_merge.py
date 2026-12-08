"""把东财季度财务 + 新浪分红事件合并成时点对齐的新因子面板。

输出：data/cache/akshare_factors_panel.parquet，列：
  code, ts_code, date（调仓日）,
  quality_roe, quality_roa, quality_pm, quality_gm, growth_rev, growth_profit,
  value_ps, dividend
口径（全部只用调仓日收盘后可得的数据，不前视）：
- 质量/成长：取 NOTICE_DATE <= 调仓日的最新一期季报（ROEJQ/ZZCJLL/XSJLL/XSMLL/
  TOTALOPERATEREVETZ/PARENTNETPROFITTZ；银行无毛利率，为 NA）。
- value_ps = -log(PS_ttm)，PS_ttm = 总市值 / TTM 营收；TTM 营收 = 最近 4 个已公告
  单季营收之和，单季 = 当季累计 - 同年上一季累计（Q1 单季即累计值）。
  总市值取调仓日 Tushare 补全版 total_mv。
- dividend = TTM 股息率 = 过去 12 个月内除权除息的派息之和 / 10 / 调仓日收盘价；
  派息为新浪明细的税前每 10 股派息；窗口内无分红记 0（有信息，不是缺失）。
调仓日：训练期每月调仓日（与 backtest.rebalance_dates 同口径）+ 回测期 3 个调仓日。
用法：.venv/bin/python akshare_factors_merge.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
FIN_DIR = ROOT / "data" / "cache" / "akshare_financial"
DIV_DIR = ROOT / "data" / "cache" / "akshare_dividend"
OUT = ROOT / "data" / "cache" / "akshare_factors_panel.parquet"

NEW = ["quality_roe", "quality_roa", "quality_pm", "quality_gm",
       "growth_rev", "growth_profit", "value_ps", "dividend"]


def single_quarter_revenue(fin):
    """单季营收：累计值减同年上一季累计值（Q1 即累计值）。"""
    f = fin.sort_values("REPORT_DATE").copy()
    f["q"] = pd.to_datetime(f["REPORT_DATE"]).dt.quarter
    f["y"] = pd.to_datetime(f["REPORT_DATE"]).dt.year
    f["prev_cum"] = f.groupby("y")["TOTALOPERATEREVE"].shift(1)
    f["single"] = f["TOTALOPERATEREVE"] - f["prev_cum"].fillna(0)
    return f


def ttm_revenue(fin_announced):
    """最近 4 个已公告单季营收之和；不足 4 个或任一缺失/<=0 则为 NA。"""
    f = single_quarter_revenue(fin_announced)
    last4 = f.tail(4)
    if len(last4) < 4:
        return np.nan
    vals = last4["single"].to_numpy(dtype=float)
    if np.isnan(vals).any() or (vals <= 0).any():
        return np.nan
    return float(vals.sum())


def main():
    import yaml
    from backtest import rebalance_dates
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    daily = pd.read_parquet(ROOT / "data" / "cache" / "daily_tushare_filled.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    train_rebal = rebalance_dates(daily, cfg["data"]["train_start"], "2025-06-30")
    backtest_rebal = [pd.Timestamp("2025-06-03"), pd.Timestamp("2025-07-01"),
                      pd.Timestamp("2025-08-01")]
    dates = sorted(set(train_rebal) | set(backtest_rebal))
    print(f"调仓日 {len(dates)} 个：{dates[0].date()} 至 {dates[-1].date()}")
    code_map = daily[["code", "ts_code"]].drop_duplicates()
    rows = []
    missing_fin, missing_div = [], []
    for _, r in code_map.iterrows():
        code, ts = r["code"], r["ts_code"]
        fpath = FIN_DIR / f"{ts.replace('.', '_')}.parquet"
        dpath = DIV_DIR / f"{ts.replace('.', '_')}.parquet"
        fin = None
        if fpath.exists():
            fin = pd.read_parquet(fpath)
            fin["REPORT_DATE"] = pd.to_datetime(fin["REPORT_DATE"])
            fin["NOTICE_DATE"] = pd.to_datetime(fin["NOTICE_DATE"])
            fin = fin.sort_values(["NOTICE_DATE", "REPORT_DATE"])
        else:
            missing_fin.append(ts)
        div = None
        if dpath.exists():
            div = pd.read_parquet(dpath)
            div["除权除息日"] = pd.to_datetime(div["除权除息日"], errors="coerce")
            div["派息"] = pd.to_numeric(div["派息"], errors="coerce")
        else:
            missing_div.append(ts)
        sub = daily[daily["code"] == code].sort_values("date")
        for d in dates:
            announced = None
            if fin is not None:
                ann = fin[fin["NOTICE_DATE"] <= d]
                if not ann.empty:
                    announced = ann.iloc[-1]
            row = {"code": code, "ts_code": ts, "date": d}
            for f, col in [("quality_roe", "ROEJQ"), ("quality_roa", "ZZCJLL"),
                           ("quality_pm", "XSJLL"), ("quality_gm", "XSMLL"),
                           ("growth_rev", "TOTALOPERATEREVETZ"),
                           ("growth_profit", "PARENTNETPROFITTZ")]:
                row[f] = float(announced[col]) if announced is not None \
                    and pd.notna(announced[col]) else np.nan
            # value_ps：TTM 营收 + 调仓日总市值
            ps = np.nan
            if fin is not None and announced is not None:
                ann_all = fin[fin["NOTICE_DATE"] <= d]
                ttm = ttm_revenue(ann_all)
                mv_row = sub[sub["date"] <= d]
                mv = np.nan
                if not mv_row.empty:
                    mv = mv_row.iloc[-1]["total_mv"]
                if pd.notna(ttm) and ttm > 0 and pd.notna(mv) and mv > 0:
                    ps = -np.log(mv * 1e4 / ttm)  # total_mv 单位万元，营收单位元
            row["value_ps"] = ps
            # dividend：过去 12 个月除权除息的派息之和 / 10 / 收盘价
            y = np.nan
            if div is not None:
                w = div[(div["除权除息日"] > d - pd.Timedelta(days=365))
                        & (div["除权除息日"] <= d)]
                tot = w["派息"].sum(min_count=1)
                px_row = sub[sub["date"] <= d]
                if pd.notna(tot) and not px_row.empty:
                    px = px_row.iloc[-1]["close"]
                    if px and px > 0:
                        y = float(tot) / 10.0 / float(px)
                elif not px_row.empty:
                    y = 0.0
            row["dividend"] = y
            rows.append(row)
    panel = pd.DataFrame(rows)
    panel.to_parquet(OUT, index=False)
    print(f"已写 {OUT}，{len(panel)} 行")
    for c in NEW:
        print(f"{c}: 非缺 {panel[c].notna().mean():.2%}")
    if missing_fin:
        print("缺财务文件：", len(missing_fin))
    if missing_div:
        print("缺分红文件：", len(missing_div))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
