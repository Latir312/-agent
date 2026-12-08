"""用 AkShare（东财 datacenter JSON 接口）拉 482 只股票的季度财务指标。

来源：akshare.stock_financial_analysis_indicator_em（按报告期），
单次请求拿一只股票全部历史季度（约 5 秒/只），含 NOTICE_DATE（公告日），
可做时点对齐、不引入前视。只读、不写回 Tushare 缓存；新数据单独存
data/cache/akshare_financial/{ts_code}.parquet，断点续跑。
用法：.venv/bin/python akshare_financial_pull.py
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "cache" / "akshare_financial"
STATE = OUT / "state.json"
KEEP = ["SECURITY_CODE", "SECURITY_NAME_ABBR", "REPORT_DATE", "REPORT_TYPE",
        "NOTICE_DATE", "UPDATE_DATE", "ROEJQ", "ROEKCJQ", "ZZCJLL", "XSJLL",
        "XSMLL", "TOTALOPERATEREVE", "PARENTNETPROFIT", "TOTALOPERATEREVETZ",
        "PARENTNETPROFITTZ", "ROIC", "ZCFZL"]
MAX_WORKERS = 6


def load_state():
    if STATE.exists():
        return json.load(open(STATE, encoding="utf-8"))
    return {"done": {}, "failed": {}}


def save_state(state):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(state, open(STATE, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def fetch_one(code):
    import akshare as ak
    OUT.mkdir(parents=True, exist_ok=True)  # 线程先跑时目录可能还没建（2026-11-30 教训：前 20 只因此失败）
    df = ak.stock_financial_analysis_indicator_em(
        symbol=code, indicator="按报告期")
    if df is None or df.empty:
        return code, 0, "empty"
    cols = [c for c in KEEP if c in df.columns]
    df = df[cols].copy()
    df["ts_code"] = code
    out = OUT / f"{code.replace('.', '_')}.parquet"
    df.to_parquet(out, index=False)
    return code, len(df), ""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(ROOT / "data" / "cache" / "daily_tushare_filled.parquet")
    codes = sorted(daily["ts_code"].unique().tolist())
    state = load_state()
    done = state.get("done", {})
    todo = [c for c in codes if c not in done
            and not (OUT / f"{c.replace('.', '_')}.parquet").exists()]
    print(f"universe {len(codes)} 只，已完成 {len(codes) - len(todo)} 只，待拉 {len(todo)} 只")
    if not todo:
        print("ALL DONE")
        return 0
    fails = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fetch_one, c): c for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            code = futs[fut]
            try:
                c, n, err = fut.result()
            except Exception as e:  # noqa: BLE001 - 单只失败记下来继续跑
                c, n, err = code, 0, str(e)[:200]
            if n > 0:
                done[c] = {"rows": n, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            else:
                fails[c] = err
            if i % 20 == 0 or i == len(todo):
                state["done"] = done
                state["failed"] = fails
                save_state(state)
                el = time.time() - t0
                print(f"{i}/{len(todo)} 只，用时 {el:.0f}s，失败 {len(fails)} 只",
                      flush=True)
    state["done"] = done
    state["failed"] = fails
    save_state(state)
    print(f"DONE: 成功 {len(done)} 只，失败 {len(fails)} 只，"
          f"用时 {time.time() - t0:.0f}s")
    if fails:
        print("失败列表（下次重跑会自动重试）：", list(fails)[:10])
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
