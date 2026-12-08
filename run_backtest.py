"""一键跑通：拉数据 -> 建因子 -> 训练 -> 选股 -> 优化 -> 回测 -> 出报告。
用法：
  .venv/bin/python run_backtest.py [--source auto|tushare|baostock] [--smoke] [--outdir DIR]
  --smoke：只跑 2025-08 一个月、TopN 减半，用于冒烟验证管线。
  --outdir：输出目录（默认 outputs；补全版用 outputs_filled）。
  补全版回测：TUSHARE_DAILY_FILE=daily_tushare_filled.parquet 时读补全版日线，
  写回也只写该文件，不动原 daily_tushare.parquet。
Tushare token 只从环境变量 TUSHARE_TOKEN 读；没有则用 Baostock fallback。
日志同时写 stdout 与 run.log。
"""
import argparse, logging, os, sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(ROOT / "run.log", mode="w", encoding="utf-8")])
log = logging.getLogger("quant-agent")


def load_data(cfg, source, cache_dir):
    from data import baostock_source, tushare_source
    u_date = cfg["data"]["universe_date"]
    s, e = cfg["data"]["start"], cfg["data"]["end"]
    if source == "tushare" or (source == "auto" and os.environ.get("TUSHARE_TOKEN")):
        log.info("数据源：Tushare（token 来自环境变量 TUSHARE_TOKEN）")
        return tushare_source.load_all(u_date, s, e, cache_dir=cache_dir)
    if source == "tushare":
        raise RuntimeError("指定 --source tushare 但未设置 TUSHARE_TOKEN")
    log.info("数据源：Baostock fallback（未设置 TUSHARE_TOKEN）")
    return baostock_source.load_all(u_date, s, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto", choices=["auto", "tushare", "baostock"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--outdir", default="outputs",
                    help="输出目录（默认 outputs；补全版用 outputs_filled）")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    if args.smoke:
        cfg["data"]["backtest_start"] = "2025-08-01"
        cfg["portfolio"]["long_topn"] = 10
        cfg["portfolio"]["short_topn"] = 5
        log.info("SMOKE 模式：仅回测 2025-08，TopN 减半")

    from factors import add_raw_factors, snapshot_factors
    from model import build_training_samples, train, predict
    from portfolio import mean_variance_weights
    from backtest import rebalance_dates, run as run_bt
    from report import plot_nav, write_report
    from llm_client import interpret

    cache = ROOT / cfg["data"]["cache_dir"]
    cache.mkdir(parents=True, exist_ok=True)
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_data(cfg, args.source, cache)
    source = data["source"]
    uni, daily, bench = data["universe"], data["daily"], data["benchmark"]
    n_hs = int((uni["index_code"] == "HS300_PROXY").sum()) if "HS300_PROXY" in set(uni["index_code"]) else int((uni["index_code"] == "000300.SH").sum())
    n_star = int((uni["index_code"] == "STAR200_PROXY").sum()) if "STAR200_PROXY" in set(uni["index_code"]) else int((uni["index_code"] != "000300.SH").sum())
    log.info("股票池：%d 只（沪深300代理 %d 只，科创200代理 %d 只）；日线 %d 行，%s 至 %s；基准 %d 行",
             len(uni), n_hs, n_star, len(daily),
             daily["date"].min(), daily["date"].max(), len(bench))
    daily_out = os.environ.get("TUSHARE_DAILY_FILE") or f"daily_{source}.parquet"
    daily.to_parquet(cache / daily_out, index=False)
    uni.to_csv(cache / f"universe_{source}.csv", index=False)
    bench.to_csv(cache / f"benchmark_{source}.csv", index=False)

    factored = add_raw_factors(daily, cfg)
    log.info("因子构建完成：%d 行；size 缺失率 %.1f%%，PE 缺失率 %.1f%%",
             len(factored), factored["size"].isna().mean() * 100,
             factored["value_pe"].isna().mean() * 100)

    # 训练样本：调仓日 2024-06..2025-05（每月第一个交易日，另加 2025-06-02 作为标签终点）
    all_rebal = rebalance_dates(daily, cfg["data"]["train_start"], "2025-06-30")
    train_samples = build_training_samples(factored, all_rebal)
    log.info("训练样本：%d 条，%s 至 %s", len(train_samples),
             train_samples["date"].min(), train_samples["date"].max())
    model, feats, mmetrics = train(train_samples, cfg)
    log.info("模型：特征 %s；验证 RMSE=%.4f 相关系数=%.3f；重要性 %s",
             feats, mmetrics["valid_rmse"], mmetrics["valid_corr"], mmetrics["importance"])

    # 回测调仓日
    bt_rebal = rebalance_dates(daily, cfg["data"]["backtest_start"], cfg["data"]["backtest_end"])
    log.info("回测调仓日：%s", [str(d.date()) for d in bt_rebal])
    holdings = {"long": {}, "short": {}}
    for d in bt_rebal:
        snap = snapshot_factors(factored, d)
        pred = predict(model, feats, snap)
        for scene, topn in [("long", cfg["portfolio"]["long_topn"]),
                            ("short", cfg["portfolio"]["short_topn"])]:
            w = mean_variance_weights(pred.head(topn), factored, d, cfg)
            holdings[scene][d] = w
            log.info("%s %s 选股 Top%d -> 实际持仓 %d 只，最大权重 %.1f%%",
                     d.date(), scene, topn, len(w), w["weight"].max() * 100)

    cost = cfg["backtest"]["cost_rate_one_way"]
    nav_long, met_long = run_bt(daily, bench, holdings["long"],
                                cfg["data"]["backtest_start"], cfg["data"]["backtest_end"], cost)
    nav_short, met_short = run_bt(daily, bench, holdings["short"],
                                  cfg["data"]["backtest_start"], cfg["data"]["backtest_end"], cost)
    log.info("长线：%s", met_long)
    log.info("短线：%s", met_short)

    nav_long.to_csv(outdir / "nav_long.csv", index=False)
    nav_short.to_csv(outdir / "nav_short.csv", index=False)
    rows = []
    for scene, h in holdings.items():
        for d, w in h.items():
            for _, r in w.iterrows():
                rows.append({"scene": scene, "date": d, "code": r["code"], "weight": r["weight"], "pred": r["pred"]})
    pd.DataFrame(rows).to_csv(outdir / "holdings.csv", index=False)

    plot_nav(nav_long, nav_short, outdir / "nav_comparison.png")

    last = bt_rebal[-1]
    def top5(scene):
        w = holdings[scene][last].sort_values("weight", ascending=False).head(5)
        return ", ".join(f"{c} {x:.1%}" for c, x in zip(w["code"], w["weight"]))
    ctx = lambda key, label, m: {"period": "2025-06-01 至 2025-08-29", "scene": label,
                            "metrics": m, "feature_importance": mmetrics["importance"],
                            "top_holdings": [(c, float(w)) for c, w in
                                             zip(holdings[key][last].sort_values("weight", ascending=False).head(5)["code"],
                                                 holdings[key][last].sort_values("weight", ascending=False).head(5)["weight"])]}
    interp_long = interpret(ctx("long", "长线 Top20", met_long), cfg["llm"]["mode"])
    interp_short = interpret(ctx("short", "短线 Top10", met_short), cfg["llm"]["mode"])

    n_codes = daily["code"].nunique()
    coverage = (f"日线覆盖 {n_codes} 只股票（股票池 {len(uni)} 只），"
                f"{daily['date'].min().date()} 至 {daily['date'].max().date()}，共 {len(daily)} 行；"
                f"size 缺失率 {factored['size'].isna().mean():.1%}，"
                f"PE 缺失率 {factored['value_pe'].isna().mean():.1%}，"
                f"PB 缺失率 {factored['value_pb'].isna().mean():.1%}")
    uni_info = data.get("universe_info") or (
        "沪深300 + 科创200 成分（2025-06-02 快照）" if source == "tushare"
        else "沪深300成分 + 科创板全部股票（Baostock 无科创200成分接口，替代口径）")
    write_report(outdir / "report.md", source=source, universe_info=uni_info,
                 coverage=coverage, metrics_long=met_long, metrics_short=met_short,
                 model_metrics=mmetrics,
                 train_info=f"{len(train_samples)} 条样本，{train_samples['date'].min().date()} 至 {train_samples['date'].max().date()}",
                 holdings_long=top5("long"), holdings_short=top5("short"),
                 interp_long=interp_long, interp_short=interp_short,
                 cost_rate=cost, resume_numbers=None)
    log.info("完成：%s/nav_long.csv, nav_short.csv, holdings.csv, nav_comparison.png, report.md",
             args.outdir)
    print(f"LONG  total={met_long['total_return']:.2%} excess={met_long['excess_return']:.2%} "
          f"sharpe={met_long['annualized_sharpe']:.2f} mdd={met_long['max_drawdown']:.2%}")
    print(f"SHORT total={met_short['total_return']:.2%} excess={met_short['excess_return']:.2%} "
          f"sharpe={met_short['annualized_sharpe']:.2f} mdd={met_short['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
