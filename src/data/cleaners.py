import pandas as pd


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates()


def fill_missing(df: pd.DataFrame, method: str = "ffill") -> pd.DataFrame:
    if method == "ffill":
        return df.ffill()
    if method == "bfill":
        return df.bfill()
    return df


def clip_outliers(df: pd.DataFrame, lower=0.01, upper=0.99) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        lo = df[col].quantile(lower)
        hi = df[col].quantile(upper)
        df[col] = df[col].clip(lo, hi)
    return df