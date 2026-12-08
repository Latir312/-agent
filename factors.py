"""因子构建：只用调仓日前的数据，避免前视偏差。

因子（均为调仓日收盘后可得）：
- mom20: 过去 20 个交易日收益率 close / close.shift(20) - 1
- mom60: 过去 60 个交易日收益率
- vol20: 过去 20 个交易日日收益率标准差（用 pct_chg，若缺失则用 close 推算）
- turnover: 当日换手率（turnover_rate）；若某日缺失用过去 20 日均值
- size: log(总市值 total_mv)；Baostock 无总市值时为 NA
- value_pe: -log(PE)，PE<=0 或缺失为 NA（负值表示更便宜，符号统一为越大越好）
- value_pb: -log(PB)，同理
- mom120: 过去 120 个交易日收益率（长期动量）
- rev20: 短期反转 = -(过去 20 个交易日收益率)，即 -mom20；与 mom20 完全负相关，
  单用是反转视角，与 mom20 同用不增加信息
- vol60: 过去 60 个交易日日收益率标准差（长期波动）
- turnover20: 过去 20 个交易日平均换手率
- amihud: Amihud 非流动性 = 过去 20 日 |日收益|/成交额 均值，建模前取负号（流动性越好越大越好）
- maxret20: 过去 20 个交易日最大单日收益率，建模前取负号（MAX 因子：单日暴涨过的股票
  未来收益偏低，Bali et al. 2011）
- bias20: 乖离率 = close / 过去 20 日均价 - 1（价格相对 20 日均线的位置）
- rsi14: 14 日 RSI（Wilder，EMA 平滑），建模前取负号（超买视角：RSI 越高越超买）
- quality_roe: 加权 ROE（ROEJQ，%），最新已公告季报（NOTICE_DATE <= 调仓日）
- quality_roa: 总资产净利率（ZZCJLL，%），同上；银行等金融股有值
- quality_pm: 销售净利率（XSJLL，%），同上
- quality_gm: 销售毛利率（XSMLL，%），同上；银行等金融股为 NA（无毛利率）
- growth_rev: 营业总收入同比增长（TOTALOPERATEREVETZ，%），同上
- growth_profit: 归母净利润同比增长（PARENTNETPROFITTZ，%），同上
- value_ps: -log(PS_ttm)，PS_ttm = 总市值 / TTM 营收；TTM 营收 = 最近 4 个已公告
  单季营收之和（单季 = 当季累计 - 同年上一季累计），总市值取调仓日值
- dividend: TTM 股息率 = 过去 12 个月内除权除息的派息（税前，元/10 股）之和 / 10 / 调仓日收盘价；
  窗口内无分红记 0（有信息，不是缺失）
质量/成长/PS/股息这 8 个因子来自 AkShare 新拉的数据（东财季度财务 + 新浪分红事件），
单独存在 data/cache/akshare_factors_panel.parquet（按调仓日、按公告日对齐，不前视），
add_raw_factors 只做左连接 + 按股票前向填充（ffill，不 bfill）；面板文件不存在时这 8 列全为 NA，
不影响原有 15 个因子和默认口径。
所有因子在截面内做 winsorize（1%/99%）+ z-score 标准化（只在调仓日截面内做，
不跨时间、不跨股票池外），缺失因子不填补：任一核心因子缺失则该股票该月不参与。
"""
import numpy as np
import pandas as pd
from pathlib import Path

# AkShare 新因子面板（东财季度财务 + 新浪分红事件，按调仓日时点对齐）。
AK_PANEL_PATH = (Path(__file__).resolve().parent
                 / "data" / "cache" / "akshare_factors_panel.parquet")
AK_FACTORS = ["quality_roe", "quality_roa", "quality_pm", "quality_gm",
              "growth_rev", "growth_profit", "value_ps", "dividend"]

CORE_FACTORS = ["mom20", "mom60", "vol20", "turnover", "size", "value_pe", "value_pb"]
# 核心因子（CORE_FACTORS）= 快照里“缺失即不参与”的必填集，扩池不动它，
# 默认模式的训练集/持仓口径才和以前完全一致。
# ALL_FACTORS = 全部能算的因子池（23 个），select_factors 只能从这里选。
ALL_FACTORS = CORE_FACTORS + ["mom120", "rev20", "vol60", "turnover20",
                              "amihud", "maxret20", "bias20", "rsi14"] + AK_FACTORS
# vol 越小越好：建模前取负号，使全部因子“越大越好”
SIGN = {"mom20": 1, "mom60": 1, "vol20": -1, "turnover": 1, "size": -1,
        "value_pe": 1, "value_pb": 1, "mom120": 1, "rev20": 1, "vol60": -1,
        "turnover20": 1, "amihud": -1, "maxret20": -1, "bias20": 1,
        "rsi14": -1, "quality_roe": 1, "quality_roa": 1, "quality_pm": 1,
        "quality_gm": 1, "growth_rev": 1, "growth_profit": 1,
        "value_ps": 1, "dividend": 1}  # size 取 -1：小市值因子（A股常见），README 写明
# 新 8 个因子已按“越大越好”取向：ROE/ROA/毛利率/净利率/增速越高越好；
# value_ps 已取 -log(PS)，越便宜越大越好；股息率越高越大越好。


def add_raw_factors(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = daily.sort_values(["code", "date"]).copy()
    df["ret"] = df.groupby("code")["close"].pct_change()
    # 若 pct_chg 列缺失/为 0 填充，用 close 推算的日收益补
    if "pct_chg" in df.columns:
        df["ret"] = df["ret"].fillna(df["pct_chg"] / 100.0)
    w20, w60 = cfg["factors"]["mom20_window"], cfg["factors"]["mom60_window"]
    vw = cfg["factors"]["vol20_window"]
    g = df.groupby("code")
    df["mom20"] = g["close"].transform(lambda s: s / s.shift(w20) - 1)
    df["mom60"] = g["close"].transform(lambda s: s / s.shift(w60) - 1)
    df["vol20"] = g["ret"].transform(lambda s: s.rolling(vw).std())
    df["turnover"] = df["turnover_rate"]
    df["turnover"] = g["turnover"].transform(lambda s: s.fillna(s.rolling(20).mean()))
    if "total_mv" in df.columns:
        mv = pd.to_numeric(df["total_mv"], errors="coerce")
        df["size"] = np.log(mv.where(mv > 0))
    else:
        df["size"] = np.nan
    pe = pd.to_numeric(df["pe"], errors="coerce") if "pe" in df.columns else np.nan
    pb = pd.to_numeric(df["pb"], errors="coerce") if "pb" in df.columns else np.nan
    df["value_pe"] = -np.log(pe.where(pe > 0))
    df["value_pb"] = -np.log(pb.where(pb > 0))
    # --- 扩池新增的 8 个因子（只用缓存里已有的列，不新拉数据）---
    fcfg = cfg.get("factors", {})
    w120 = fcfg.get("mom120_window", 120)
    w60v = fcfg.get("vol60_window", 60)
    w20t = fcfg.get("turnover20_window", 20)
    wami = fcfg.get("amihud_window", 20)
    wmax = fcfg.get("maxret20_window", 20)
    wbias = fcfg.get("bias20_window", 20)
    wrsi = fcfg.get("rsi14_window", 14)
    df["mom120"] = g["close"].transform(lambda s: s / s.shift(w120) - 1)
    df["rev20"] = -df["mom20"]
    df["vol60"] = g["ret"].transform(lambda s: s.rolling(w60v).std())
    df["turnover20"] = g["turnover"].transform(lambda s: s.rolling(w20t).mean())
    amt = pd.to_numeric(df["amount"], errors="coerce") if "amount" in df.columns else np.nan
    _ami_ratio = df["ret"].abs() / amt.where(amt > 0)
    df["amihud"] = _ami_ratio.groupby(df["code"]).transform(
        lambda s: s.rolling(wami).mean())
    df["maxret20"] = g["ret"].transform(lambda s: s.rolling(wmax).max())
    df["bias20"] = g["close"].transform(
        lambda s: s / s.rolling(wbias).mean() - 1)
    gain = df["ret"].clip(lower=0)
    loss = -df["ret"].clip(upper=0)
    avg_gain = gain.groupby(df["code"]).transform(
        lambda s: s.ewm(alpha=1.0 / wrsi, adjust=False).mean())
    avg_loss = loss.groupby(df["code"]).transform(
        lambda s: s.ewm(alpha=1.0 / wrsi, adjust=False).mean())
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi14"] = 100 - 100 / (1 + rs)
    df.loc[avg_loss == 0, "rsi14"] = 100.0
    # --- AkShare 新因子（质量/成长/PS/股息，8 个）---
    # 面板只在调仓日有值：左连接 + 按股票 ffill（不 bfill，面板首日之前无值是 NA，
    # 不把未来的公告值提前）。面板文件不存在时这 8 列全为 NA，原有口径不受影响。
    if AK_PANEL_PATH.exists():
        panel = pd.read_parquet(AK_PANEL_PATH)[["code", "date"] + AK_FACTORS]
        panel["date"] = pd.to_datetime(panel["date"])
        df = df.merge(panel, on=["code", "date"], how="left")
        df = df.sort_values(["code", "date"])
        df[AK_FACTORS] = df.groupby("code")[AK_FACTORS].ffill()
    else:
        for f in AK_FACTORS:
            df[f] = np.nan
    return df


def snapshot_factors(factored: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """取 <= asof 的最近一个交易日的因子截面，winsorize + z-score。"""
    sub = factored[factored["date"] <= asof].copy()
    if sub.empty:
        return pd.DataFrame(columns=["code", "date"] + ALL_FACTORS)
    last = sub.sort_values("date").groupby("code").tail(1).copy()
    # 该月不参与：任一核心因子缺失（size 在 Baostock 下全体缺失时除外——
    # 此时 size 列全 NA，drop 该列后其余因子仍可打分，并在报告中注明）
    # 注意：必填集只看 CORE_FACTORS（7 个），扩池的新因子只影响输出列，
    # 不参与“缺失即不参与”的判定，默认模式的口径才和以前完全一致。
    avail = [f for f in CORE_FACTORS if last[f].notna().any()]
    last = last.dropna(subset=[f for f in avail if f != "size"] + (["size"] if "size" in avail and last["size"].notna().any() else []))
    # 上面 dropna 逻辑等价于：对实际可用的因子要求非缺失；size 全缺时不要求
    out = last[["code", "date"]].copy()
    for f in ALL_FACTORS:
        if f not in last.columns or not last[f].notna().any():
            out[f] = np.nan
            continue
        s = last[f].astype(float)
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        s = s.clip(lo, hi)
        out[f] = SIGN[f] * (s - s.mean()) / (s.std(ddof=0) or 1.0)
    out["asof"] = pd.to_datetime(asof)
    return out.reset_index(drop=True)


def next_month_return(daily: pd.DataFrame, code: str, asof: pd.Timestamp):
    """下月收益标签：从 asof 后第一个交易日收盘到下月同调仓日前一交易日收盘。
    由调用方按调仓日历切分，这里给单只股票算（用于训练样本构造）。"""
    sub = daily[(daily["code"] == code) & (daily["date"] > asof)].sort_values("date")
    return sub
