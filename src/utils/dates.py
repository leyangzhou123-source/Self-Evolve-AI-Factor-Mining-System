import pandas as pd


def to_datetime_index(df, col="date"):
    df[col] = pd.to_datetime(df[col])
    return df.set_index(col)