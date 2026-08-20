import pandas as pd


def spearman_ic(signal: pd.Series, future_returns: pd.Series) -> float:
    aligned = pd.concat([signal, future_returns], axis=1).dropna()
    if len(aligned) < 2:
        return float("nan")
    signal_rank = aligned.iloc[:, 0].rank(method="average")
    returns_rank = aligned.iloc[:, 1].rank(method="average")
    if signal_rank.nunique(dropna=True) < 2 or returns_rank.nunique(dropna=True) < 2:
        return float("nan")
    return float(signal_rank.corr(returns_rank))


def icir(ic_series: pd.Series) -> float:
    return ic_series.mean() / ic_series.std() if ic_series.std() != 0 else float("nan")


def cross_sectional_ic_series(signal_df: pd.DataFrame, future_returns_df: pd.DataFrame) -> pd.Series:
    signal_df, future_returns_df = signal_df.align(future_returns_df, join="inner", axis=0)
    signal_df, future_returns_df = signal_df.align(future_returns_df, join="inner", axis=1)

    valid = signal_df.notna() & future_returns_df.notna()
    signal_rank = signal_df.where(valid).rank(axis=1, method="average")
    returns_rank = future_returns_df.where(valid).rank(axis=1, method="average")

    signal_centered = signal_rank.sub(signal_rank.mean(axis=1), axis=0).where(valid)
    returns_centered = returns_rank.sub(returns_rank.mean(axis=1), axis=0).where(valid)
    numerator = (signal_centered * returns_centered).sum(axis=1)
    denominator = ((signal_centered * signal_centered).sum(axis=1) * (returns_centered * returns_centered).sum(axis=1)) ** 0.5

    ic = numerator / denominator.replace(0, float("nan"))
    ic = ic.where(valid.sum(axis=1) >= 2)
    return ic.astype(float).rename("ic").sort_index()
