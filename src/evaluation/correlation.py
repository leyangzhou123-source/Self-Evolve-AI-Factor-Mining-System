import pandas as pd


def factor_correlation(sig1, sig2):
    if isinstance(sig1, pd.DataFrame) and isinstance(sig2, pd.DataFrame):
        sig1, sig2 = sig1.align(sig2, join="inner", axis=0)
        sig1, sig2 = sig1.align(sig2, join="inner", axis=1)
        valid = sig1.notna() & sig2.notna()
        if int(valid.to_numpy().sum()) < 2:
            return float("nan")
        left = sig1.to_numpy()[valid.to_numpy()]
        right = sig2.to_numpy()[valid.to_numpy()]
        left_rank = pd.Series(left).rank(method="average")
        right_rank = pd.Series(right).rank(method="average")
        return float(left_rank.corr(right_rank))

    if isinstance(sig1, pd.DataFrame):
        sig1 = sig1.stack(future_stack=True).dropna()
    if isinstance(sig2, pd.DataFrame):
        sig2 = sig2.stack(future_stack=True).dropna()

    aligned = pd.concat([sig1, sig2], axis=1).dropna()
    if aligned.empty:
        return float("nan")
    return aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="spearman")
