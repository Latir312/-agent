"""高频补拉 daily_basic（用户 2026-11-12 要求换个拉法、试试高频）：
按 state.json 里未完成的日期顺序拉，每两个调用之间只隔 120 秒。
遇到任何报错（频限/IP 超限/空返回）立刻停手，不重试——2026-11-10 的教训：
反复撞限可能延长封禁，所以只探一次、见好就收或见限就停。
Token 只从环境变量 TUSHARE_TOKEN 读，绝不打印、不写入文件。
与 daily_basic_backfill.py 共用 state.json（断点续跑、互不重复）。
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "data" / "cache" / "daily_basic_backfill"
SNAP_DIR = ROOT / "data" / "cache" / "daily_basic_by_date"
TARGETS = ["20240603", "20240701", "20240801", "20240902", "20241008",
                                             "20241101", "20241202", "20250102", "20250205", "20250303",
                                             "20250401", "20250506", "20250701", "20250801"]
SLEEP_S = 120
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
                token = os.environ.get("TUSHARE_TOKEN")
                if not token:
                                print("ERROR: TUSHARE_TOKEN not set")
                                return 2
                import tushare as ts
                pro = ts.pro_api(token)
                done = state.get("done", {})
                remaining = [d for d in TARGETS if d not in done]
                print(f"待拉 {len(remaining)} 个日期：{remaining}", flush=True)
                for i, date in enumerate(remaining):
                                if i > 0:
                                                print(f"等待 {SLEEP_S} 秒再拉下一个……", flush=True)
                                                time.sleep(SLEEP_S)
                                try:
                                                df = pro.daily_basic(
                                                                trade_date=date,
                                                                fields="ts_code,trade_date,turnover_rate,pe,pb,total_mv,circ_mv")
                                except Exception as e:
                                                print(f"STOP {date}: {e}", flush=True)
                                                state.setdefault("errors", []).append(
                                                                {"date": date, "at": datetime.now().isoformat(timespec="seconds"),
                                                                     "error": str(e)[:300], "mode": "fast"})
                                                save_state(state)
                                                return 1
                                if df is None or df.empty or len(df) < MIN_ROWS:
                                                n = 0 if df is None else len(df)
                                                print(f"STOP {date}: only {n} rows", flush=True)
                                                state.setdefault("errors", []).append(
                                                                {"date": date, "at": datetime.now().isoformat(timespec="seconds"),
                                                                     "error": f"only {n} rows", "mode": "fast"})
                                                save_state(state)
                                                return 1
                                SNAP_DIR.mkdir(parents=True, exist_ok=True)
                                df.to_parquet(SNAP_DIR / f"{date}.parquet", index=False)
                                done[date] = {"rows": int(len(df)),
                                                                                 "at": datetime.now().isoformat(timespec="seconds"),
                                                                                 "mode": "fast"}
                                state["done"] = done
                                today = datetime.now().strftime("%Y-%m-%d")
                                state.setdefault("calls", {})[today] = state.get("calls", {}).get(today, 0) + 1
                                save_state(state)
                                print(f"OK {date}: {len(df)} rows, 还剩 {len(remaining) - i - 1} 个",
                                                        flush=True)
                print("FAST BACKFILL DONE: all 14 dates fetched", flush=True)
                return 0


if __name__ == "__main__":
                sys.exit(main())
