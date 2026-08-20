def get_universe_symbols(config: dict) -> list[str]:
    return config.get("symbols", [])


def filter_universe(df, symbols: list[str], symbol_col: str = "symbol"):
    return df[df[symbol_col].isin(symbols)].copy()