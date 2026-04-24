# probe_files.py
from pathlib import Path

TICKERS = ['META','AAPL','AMZN','NFLX','GOOG','NVDA','TSLA','PG','JPM','XOM']
BASE_DIR = Path(__file__).resolve().parent  # 文件所在目录；在 Jupyter 用 Path.cwd()

print("Base dir:", BASE_DIR)
ok = True
for t in TICKERS:
    ind = BASE_DIR / f"{t}_indicators.xlsx"
    his = BASE_DIR / f"{t}_history.xlsx"
    print(f"{t:5s}  indicators: {ind.exists():5} -> {ind}")
    print(f"{'':5s}  history   : {his.exists():5} -> {his}")
    if not (ind.exists() and his.exists()):
        ok = False

if not ok:
    print("\n>> At least one pair is missing (False). "
          "If paths look wrong, you're running from a different directory.\n"
          "Run the script from this folder or switch to BASE_DIR above.")
else:
    print("\nAll pairs detected. Proceed to merge script.")
