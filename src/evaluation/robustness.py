def subperiod_scores(score_series, split_dates):
    out = {}
    for name, (start, end) in split_dates.items():
        out[name] = score_series.loc[start:end].mean()
    return out