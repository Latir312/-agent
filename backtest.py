"""回测：月初调仓、持有至下月调仓日，每日净值。
交易成本：调仓日按换手率（新旧权重绝对差之和 / 2）* 单边成本率扣除，
在调仓当日净值中一次性扣（假设，见 config）。
基准：沪深300指数同期日收益。
指标：总收益、超额收益、年化夏普（日收益、rf=0，年化 sqrt(252)）、
最大回撤、日胜率、平均月换手。
"""
import numpy as np
import pandas as pd


def rebalance_dates(daily: pd.DataFrame, start: str, end: str):
    """每月第一个交易日。"""
    days = sorted(daily["date"].drop_duplicates())
    days = [d for d in days if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    out, seen = [], set()
    for d in days:
        key = (d.year, d.month)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def run(daily, benchmark, holdings_by_date, start, end, cost_rate):
    """holdings_by_date: {调仓日 Timestamp: DataFrame[code, weight]}。
    返回 (nav_df, metrics, monthly_holdings)。"""
    days = sorted(daily["date"].drop_duplicates())
    days = [d for d in days if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    if not days:
        raise RuntimeError("回测区间内无交易日")
    daily = daily.copy()
    if "ret" not in daily.columns:
        daily = daily.sort_values(["code", "date"])
        daily["ret"] = daily.groupby("code")["close"].pct_change()
    # 每只股票日收益矩阵
    piv = daily.pivot(index="date", columns="code", values="ret")
    # 基准日收益
    bench = benchmark.set_index("date")["pct_chg"] / 100.0
    bench = bench.reindex(days)
    nav, bench_nav = [1.0], [1.0]
    prev_w, turnover_list = {}, []
    rebal_set = sorted(holdings_by_date.keys())
    for i, d in enumerate(days):
        if d in holdings_by_date:
            new_w = dict(zip(holdings_by_date[d]["code"], holdings_by_date[d]["weight"]))
            codes = set(prev_w) | set(new_w)
            turnover = sum(abs(new_w.get(c, 0) - prev_w.get(c, 0)) for c in codes) / 2
            turnover_list.append(turnover)
            cost = turnover * cost_rate
            nav[-1] *= (1 - cost)  # 成本在调仓日扣除（对当日净值）
            prev_w = new_w
        if i == 0:
            continue
        # 当日组合收益 = 权重 * 当日个股收益；缺失收益的股票当日按 0 计并在报告中说明覆盖
        rets = piv.loc[d] if d in piv.index else pd.Series(dtype=float)
        r = sum(prev_w.get(c, 0) * (rets.get(c, 0.0) if pd.notna(rets.get(c, np.nan)) else 0.0)
                for c in prev_w)
        nav.append(nav[-1] * (1 + r))
        b = bench.loc[d] if pd.notna(bench.loc[d]) else 0.0
        bench_nav.append(bench_nav[-1] * (1 + b))
    # nav 长度与 days 对齐：首日为 1.0
    nav_df = pd.DataFrame({"date": days, "nav": nav, "benchmark_nav": bench_nav})
    nav_df["strategy_ret"] = nav_df["nav"].pct_change().fillna(0)
    nav_df["benchmark_ret"] = nav_df["benchmark_nav"].pct_change().fillna(0)
    metrics = compute_metrics(nav_df, turnover_list)
    return nav_df, metrics


def compute_metrics(nav_df, turnover_list):
    s = nav_df["strategy_ret"].to_numpy()
    b = nav_df["benchmark_ret"].to_numpy()
    total = float(nav_df["nav"].iloc[-1] / nav_df["nav"].iloc[0] - 1)
    bench_total = float(nav_df["benchmark_nav"].iloc[-1] / nav_df["benchmark_nav"].iloc[0] - 1)
    vol = float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
    sharpe = float(np.mean(s) / vol * np.sqrt(252)) if vol > 0 else None
    peak = nav_df["nav"].cummax()
    dd = nav_df["nav"] / peak - 1
    mdd = float(dd.min())
    return {
        "total_return": total,
        "benchmark_return": bench_total,
        "excess_return": total - bench_total,
        "annualized_sharpe": sharpe,
        "max_drawdown": mdd,
        "daily_win_rate": float(np.mean(s[1:] > 0)) if len(s) > 1 else None,
        "avg_turnover_per_rebalance": float(np.mean(turnover_list)) if turnover_list else None,
        "n_rebalances": len(turnover_list),
        "n_days": int(len(nav_df)),
    }
