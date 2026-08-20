import pandas as pd


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, pd.NA)
    return df.sub(mean, axis=0).div(std, axis=0)


def winsorize(df: pd.DataFrame, lower: float = 0.05, upper: float = 0.95) -> pd.DataFrame:
    lower_q = df.quantile(lower, axis=1)
    upper_q = df.quantile(upper, axis=1)
    clipped = df.clip(lower=lower_q, upper=upper_q, axis=0)
    return clipped


def neutralize_sector(df: pd.DataFrame, sector_map: pd.Series | dict[str, str]) -> pd.DataFrame:
    if isinstance(sector_map, dict):
        sector_map = pd.Series(sector_map, name="sector")

    sector_map = sector_map.reindex(df.columns)
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)

    for sector_name, members in sector_map.groupby(sector_map):
        columns = members.index.tolist()
        if not columns:
            continue
        sector_slice = df[columns]
        out[columns] = sector_slice.sub(sector_slice.mean(axis=1), axis=0)

    missing = sector_map[sector_map.isna()].index.tolist()
    if missing:
        out[missing] = df[missing].sub(df[missing].mean(axis=1), axis=0)
    return out


def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    return zscore(df)
