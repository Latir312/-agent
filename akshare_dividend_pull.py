"""用 AkShare（新浪分红明细页）拉 482 只股票的历史分红事件。

来源：akshare.stock_history_dividend_detail（分红），每只 1 次请求，
返回 公告日期/送股/转增/派息（税前，元/10股）/进度/除权除息日/股权登记日。
TTM 股息率 = 过去 12 个月内除权除息的派息之和 / 10 / 当日收盘价，
按除权除息日对齐，不引入前视。只读、不写回 Tushare 缓存；新数据单独存
data/cache/akshare_dividend/{ts_code}.parquet，断点续跑。
用法：.venv/bin/python akshare_dividend_pull.py
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "cache" / "akshare_dividend"
STATE = OUT / "state.json"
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
    OUT.mkdir(parents=True, exist_ok=True)
    short = code.split(".")[0]
    df = ak.stock_history_dividend_detail(symbol=short, indicator="分红")
    if df is None or df.empty:
        return code, 0, "empty"
    df = df.copy()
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
