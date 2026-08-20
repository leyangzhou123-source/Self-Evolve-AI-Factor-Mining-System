import pandas as pd


def equal_weight_combine(signal_df: pd.DataFrame) -> pd.Series:
    return signal_df.mean(axis=1)