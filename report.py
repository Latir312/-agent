"""出图 + 写 report.md（Agent 自动生成的报告）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_nav(long_nav, short_nav, path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for nav, label in [(long_nav, "Long Top20"), (short_nav, "Short Top10")]:
        axes[0].plot(nav["date"], nav["nav"], label=f"Strategy {label}")
    axes[0].plot(long_nav["date"], long_nav["benchmark_nav"], label="HS300 benchmark", linestyle="--")
    axes[0].set_title("NAV comparison (2025.06-2025.08, rebased to 1.0)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    for nav, label in [(long_nav, "Long"), (short_nav, "Short")]:
        dd = nav["nav"] / nav["nav"].cummax() - 1
        axes[1].plot(nav["date"], dd, label=f"Drawdown {label}")
    axes[1].set_title("Drawdown"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt_pct(x):
    return f"{x:.2%}" if x is not None else "—"


def write_report(path, *, source, universe_info, coverage, metrics_long, metrics_short,
                 model_metrics, train_info, holdings_long, holdings_short,
                 interp_long, interp_short, cost_rate, resume_numbers):
    def table(m):
        return (f"| 总收益 | {fmt_pct(m['total_return'])} |\n"
                f"| 基准（沪深300）收益 | {fmt_pct(m['benchmark_return'])} |\n"
                f"| 超额收益 | {fmt_pct(m['excess_return'])} |\n"
                f"| 年化夏普 | {m['annualized_sharpe']:.2f} |" if m['annualized_sharpe'] is not None else "| 年化夏普 | — |\n"
                + f"\n| 最大回撤 | {fmt_pct(m['max_drawdown'])} |\n"
                f"| 日胜率 | {fmt_pct(m['daily_win_rate'])} |\n"
                f"| 平均每次调仓换手 | {fmt_pct(m['avg_turnover_per_rebalance'])} |\n"
                f"| 调仓次数 | {m['n_rebalances']} |\n"
                f"| 交易日数 | {m['n_days']} |")
    md = f"""# 量化选股 Agent 复现 — 回测报告（Agent 自动生成）

- 数据源：{source}（核实日期 2026-11-10）
- 回测区间：2025-06-01 至 2025-08-29；训练窗口 2024-06 至 2025-05；每月月初调仓
- 交易成本假设：单边 {cost_rate:.2%}（假设，见 README）
- 股票池：{universe_info}
- 数据覆盖：{coverage}

## 长线场景（月频持有 Top20）

{table(metrics_long)}

## 短线场景（月频调仓 Top10，更集中）

{table(metrics_short)}

## 模型

- 训练样本：{train_info}
- 验证集 RMSE / 相关系数：{model_metrics.get('valid_rmse')} / {model_metrics.get('valid_corr')}
- 特征重要性：{model_metrics.get('importance')}

## 持仓（最后一次调仓 2025-08-01）

长线 Top5：{holdings_long}
短线 Top5：{holdings_short}

## 解读

### 长线

{interp_long}

### 短线

{interp_short}

## 与简历数字对比

简历（2025.6–2025.8 短线）写：总收益 21.45%，超额 12.80%，年化夏普 1.52，最大回撤 9.6% 以内。
本次真实复现短线结果：总收益 {fmt_pct(metrics_short['total_return'])}，超额 {fmt_pct(metrics_short['excess_return'])}，
年化夏普 {metrics_short['annualized_sharpe']:.2f}，最大回撤 {fmt_pct(metrics_short['max_drawdown'])}。
差异原因见 README：简历数字是 2026-11-10 当天为“看起来合理”改的，非真实回测结果；
本次为 3 个月短窗口真实回测，不可直接对标长期业绩，任何调参凑数均未做。
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
    return md
