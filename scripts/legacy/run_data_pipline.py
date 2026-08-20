from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import urllib.request

import pandas as pd
import yfinance as yf


# A broad, liquid large-cap candidate universe.
# We rank this set by recent dollar volume and keep the top N names.
DEFAULT_CANDIDATE_SYMBOLS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "LLY",
    "V", "XOM", "UNH", "WMT", "MA", "COST", "NFLX", "ORCL", "JNJ", "HD",
    "ABBV", "BAC", "PG", "KO", "CRM", "CVX", "AMD", "MRK", "CSCO", "PEP",
    "TMO", "WFC", "LIN", "ACN", "MCD", "ADBE", "ABT", "GE", "INTU", "DIS",
    "QCOM", "PM", "TXN", "IBM", "CAT", "NOW", "AMGN", "PLTR", "BKNG", "GS",
]
WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _download_panel(symbols: list[str], start: str, end: str | None) -> pd.DataFrame:
    data = yf.download(
        tickers=symbols,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        actions=False,
        repair=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if data is None or data.empty:
        raise RuntimeError("No market data returned from yfinance.")
    return data


def load_candidate_symbols(explicit_symbols: list[str] | None = None) -> list[str]:
    if explicit_symbols:
        return explicit_symbols

    try:
        request = urllib.request.Request(
            WIKIPEDIA_SP500_URL,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(request) as response:
            html = response.read().decode("utf-8")
        tables = pd.read_html(io.StringIO(html))
        constituents = tables[0]["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
        if constituents:
            return constituents
    except Exception:
        pass

    return DEFAULT_CANDIDATE_SYMBOLS


def _extract_field(panel: pd.DataFrame, field: str) -> pd.DataFrame:
    if field not in panel.columns.get_level_values(0):
        raise KeyError(f"Field {field!r} not found in downloaded panel.")
    df = panel[field].copy()
    if isinstance(df, pd.Series):
        df = df.to_frame()
    return df


def rank_by_liquidity(symbols: list[str], lookback_days: int, end: str | None) -> pd.DataFrame:
    start = (pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=max(lookback_days * 3, 120))).strftime("%Y-%m-%d")
    panel = _download_panel(symbols=symbols, start=start, end=end)
    close = _extract_field(panel, "Close").tail(lookback_days)
    volume = _extract_field(panel, "Volume").tail(lookback_days)

    dollar_volume = close * volume
    stats = pd.DataFrame(
        {
            "avg_dollar_volume": dollar_volume.mean(axis=0, skipna=True),
            "median_dollar_volume": dollar_volume.median(axis=0, skipna=True),
            "avg_volume": volume.mean(axis=0, skipna=True),
            "obs": volume.notna().sum(axis=0),
        }
    )
    stats.index.name = "symbol"
    stats = stats.dropna(subset=["avg_dollar_volume"]).sort_values(
        by=["avg_dollar_volume", "median_dollar_volume"],
        ascending=False,
    )
    return stats


def build_long_dataset(symbols: list[str], years: int, end: str | None) -> pd.DataFrame:
    start_ts = pd.Timestamp.utcnow().normalize() - pd.DateOffset(years=years)
    start = start_ts.strftime("%Y-%m-%d")
    panel = _download_panel(symbols=symbols, start=start, end=end)

    frames = []
    for field_name, output_name in [
        ("Open", "open"),
        ("High", "high"),
        ("Low", "low"),
        ("Close", "close"),
        ("Volume", "volume"),
    ]:
        field_df = _extract_field(panel, field_name)
        stacked = field_df.stack(dropna=False).rename(output_name)
        stacked.index.names = ["date", "symbol"]
        frames.append(stacked)

    dataset = pd.concat(frames, axis=1).reset_index()
    dataset["date"] = pd.to_datetime(dataset["date"]).dt.tz_localize(None)
    dataset = dataset.sort_values(["symbol", "date"]).reset_index(drop=True)
    dataset["returns"] = dataset.groupby("symbol", sort=False)["close"].pct_change()
    dataset["dollar_volume"] = dataset["close"] * dataset["volume"]
    dataset = dataset.dropna(subset=["close"]).reset_index(drop=True)
    return dataset


def write_outputs(dataset: pd.DataFrame, liquidity_table: pd.DataFrame, selected_symbols: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(output_path, index=False)

    meta = {
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "symbols": selected_symbols,
        "n_symbols": len(selected_symbols),
        "date_min": dataset["date"].min().strftime("%Y-%m-%d"),
        "date_max": dataset["date"].max().strftime("%Y-%m-%d"),
        "rows": int(len(dataset)),
        "columns": list(dataset.columns),
    }

    metadata_path = output_path.with_suffix(".metadata.json")
    liquidity_path = output_path.with_suffix(".liquidity.csv")
    metadata_path.write_text(json.dumps(meta, indent=2))
    liquidity_table.to_csv(liquidity_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download long-history daily data for the top-N most liquid symbols and save as parquet."
    )
    parser.add_argument("--top-n", type=int, default=200, help="Number of most liquid symbols to keep.")
    parser.add_argument("--years", type=int, default=20, help="Number of years of daily history to download.")
    parser.add_argument(
        "--liquidity-lookback-days",
        type=int,
        default=60,
        help="Recent daily bars used to rank liquidity by dollar volume.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/equities_top200_liquidity_20y.parquet",
        help="Parquet output path.",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Optional exclusive end date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--symbols",
        nargs="*",
        default=None,
        help="Candidate symbols to rank before keeping the most liquid names.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate_symbols = load_candidate_symbols(args.symbols)
    liquidity_table = rank_by_liquidity(
        symbols=candidate_symbols,
        lookback_days=args.liquidity_lookback_days,
        end=args.end,
    )
    selected_symbols = liquidity_table.head(min(args.top_n, len(liquidity_table))).index.tolist()
    dataset = build_long_dataset(symbols=selected_symbols, years=args.years, end=args.end)
    write_outputs(
        dataset=dataset,
        liquidity_table=liquidity_table,
        selected_symbols=selected_symbols,
        output_path=Path(args.output),
    )

    print(f"Saved parquet: {args.output}")
    print(f"Selected symbols: {', '.join(selected_symbols)}")
    print(
        "Date range: "
        f"{dataset['date'].min().strftime('%Y-%m-%d')} -> {dataset['date'].max().strftime('%Y-%m-%d')}"
    )
    print(f"Rows: {len(dataset)}")


if __name__ == "__main__":
    main()
