"""补拉 daily_basic：每次只拉一个调仓日的全市场基本面（turnover_rate/pe/pb/total_mv/circ_mv）。
限额（试用档实测）：daily_basic 1 次/小时，另有每日次数上限（2026-11-10 曾报 5次/天）。
因此本脚本每轮只做 1 次调用，撞限即停、不重试；每天成功调用上限 4 次（留余量）。
Token 只从环境变量 TUSHARE_TOKEN 读，绝不打印、不写入文件。
目标日期（14 个）：训练期 12 个调仓日 + 回测期 2 个调仓日（2025-07-01、2025-08-01）；
2025-06-03 已有快照缓存（snapshot_basic.parquet），不用再拉。
状态文件：data/cache/daily_basic_backfill/state.json；
快照存 data/cache/daily_basic_by_date/{YYYYMMDD}.parquet。
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "data" / "cache" / "daily_basic_backfill"
SNAP_DIR = ROOT / "data" / "cache" / "daily_basic_by_date"
TARGETS = ["20240603", "20240701", "20240801", "20240902", "20241008",
                                             "20241101", "20241202", "20250102", "20250205", "20250303",
                                             "20250401", "20250506", "20250701", "20250801"]
MAX_PER_DAY = 4
MIN_ROWS = 1000


def load_state():
                if (STATE_DIR / "state.json").exists():
                                return json.load(open(STATE_DIR / "state.json", encoding="utf-8"))
                return {"done": {}, "calls": {}, "errors": []}


def save_state(state):
                STATE_DIR.mkdir(parents=True, exist_ok=True)
                json.dump(state, open(STATE_DIR / "state.json", "w", encoding="utf-8"),
                                                ensure_ascii=False, indent=2)


def main():
                state = load_state()
                today = datetime.now().strftime("%Y-%m-%d")
                done = state.get("done", {})
                calls_today = state.get("calls", {}).get(today, 0)
                remaining = [d for d in TARGETS if d not in done]
                if not remaining:
                                print("BACKFILL DONE: all 14 dates fetched")
                                return 0
                if calls_today >= MAX_PER_DAY:
                                print(f"SKIP: today already {calls_today} calls (cap {MAX_PER_DAY})")
                                return 0
                date = remaining[0]
                token = os.environ.get("TUSHARE_TOKEN")
                if not token:
                                print("ERROR: TUSHARE_TOKEN not set")
                                return 2
                import tushare as ts
                pro = ts.pro_api(token)
                try:
                                df = pro.daily_basic(
                                                trade_date=date,
                                                fields="ts_code,trade_date,turnover_rate,pe,pb,total_mv,circ_mv")
                except Exception as e:
                                print(f"FAIL {date}: {e}")
                                state.setdefault("errors", []).append(
                                                {"date": date, "at": datetime.now().isoformat(timespec="seconds"),
                                                     "error": str(e)[:300]})
                                save_state(state)
                                return 1
                if df is None or df.empty or len(df) < MIN_ROWS:
                                n = 0 if df is None else len(df)
                                print(f"FAIL {date}: only {n} rows (expected >={MIN_ROWS})")
                                state.setdefault("errors", []).append(
                                                {"date": date, "at": datetime.now().isoformat(timespec="seconds"),
                                                     "error": f"only {n} rows"})
                                save_state(state)
                                return 1
                SNAP_DIR.mkdir(parents=True, exist_ok=True)
                df.to_parquet(SNAP_DIR / f"{date}.parquet", index=False)
                done[date] = {"rows": int(len(df)),
                                                                 "at": datetime.now().isoformat(timespec="seconds")}
                state["done"] = done
                state.setdefault("calls", {})[today] = calls_today + 1
                save_state(state)
                print(f"OK {date}: {len(df)} rows, {len(remaining) - 1} remaining, "
                                        f"calls today {calls_today + 1}/{MAX_PER_DAY}")
                return 0


if __name__ == "__main__":
                sys.exit(main())
