import pandas as pd


def align_on_datetime(data_map: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    common_index = None
    for _, df in data_map.items():
        idx = df.index
        common_index = idx if common_index is None else common_index.intersection(idx)

    return {k: v.loc[common_index].copy() for k, v in data_map.items()}


def align_columns(df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df[required_cols].copy()