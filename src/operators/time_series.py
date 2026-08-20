import numpy as np
import pandas as pd


def delay(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.shift(n)


def delta(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x - x.shift(n)


def ts_mean(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).mean()


def ts_std(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).std()


def ts_min(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).min()


def ts_max(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).max()


def sma(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return ts_mean(x, n)


def ema(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def wma(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    weights = np.arange(1, n + 1, dtype=float)
    denominator = float(weights.sum())

    def _weighted_mean(values) -> float:
        return float(np.dot(values, weights) / denominator)

    return x.rolling(window=n, min_periods=n).apply(_weighted_mean, raw=True)


def ts_median(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).median()


def ts_rank(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    def _window_rank(values) -> float:
        last = values[-1]
        equal = np.sum(values == last)
        return float((np.sum(values < last) + (equal + 1) / 2) / len(values))

    return x.rolling(window=n, min_periods=n).apply(_window_rank, raw=True)


def ts_argmax(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    def _argmax(values) -> float:
        return float(np.argmax(values) + 1)

    return x.rolling(window=n, min_periods=n).apply(_argmax, raw=True)


def ts_corr(x: pd.Series | pd.DataFrame, y: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).corr(y)


def ts_cov(x: pd.Series | pd.DataFrame, y: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).cov(y)


def ts_skew(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).skew()


def ts_kurt(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    return x.rolling(window=n, min_periods=n).kurt()


def ts_slope(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    index = np.arange(n, dtype=float)
    x_mean = float(index.mean())
    denominator = float(((index - x_mean) ** 2).sum())

    def _slope(values) -> float:
        return float(np.dot(index - x_mean, values - values.mean()) / denominator)

    return x.rolling(window=n, min_periods=n).apply(_slope, raw=True)


def ts_rsquare(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    index = np.arange(n, dtype=float)
    x_centered = index - index.mean()
    x_ss = float(np.dot(x_centered, x_centered))

    def _rsquare(values) -> float:
        y_centered = values - values.mean()
        y_ss = float(np.dot(y_centered, y_centered))
        if y_ss == 0:
            return float("nan")
        corr = float(np.dot(x_centered, y_centered) / ((x_ss * y_ss) ** 0.5))
        return corr * corr

    return x.rolling(window=n, min_periods=n).apply(_rsquare, raw=True)


def ts_residual(x: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    index = np.arange(n, dtype=float)
    x_mean = float(index.mean())
    denominator = float(((index - x_mean) ** 2).sum())

    def _residual(values) -> float:
        slope = float(np.dot(index - x_mean, values - values.mean()) / denominator)
        intercept = float(values.mean() - slope * x_mean)
        fitted_last = intercept + slope * float(n - 1)
        return float(values[-1] - fitted_last)

    return x.rolling(window=n, min_periods=n).apply(_residual, raw=True)
