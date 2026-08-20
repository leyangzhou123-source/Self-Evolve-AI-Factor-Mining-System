import pandas as pd


def build_yearly_batches(index: pd.Index | pd.DatetimeIndex) -> list[dict]:
    dates = pd.DatetimeIndex(pd.to_datetime(index)).sort_values().unique()
    if len(dates) == 0:
        return []

    years = sorted({date.year for date in dates})
    batches = []

    for year in years:
        year_dates = dates[dates.year == year]
        if len(year_dates) < 120:
            continue

        train_end = year_dates[0] + pd.DateOffset(months=6) - pd.Timedelta(days=1)
        valid_end = train_end + pd.DateOffset(months=3)

        train_dates = year_dates[year_dates <= train_end]
        valid_dates = year_dates[(year_dates > train_end) & (year_dates <= valid_end)]
        test_dates = year_dates[year_dates > valid_end]

        if len(train_dates) == 0 or len(valid_dates) == 0 or len(test_dates) == 0:
            continue

        batches.append(
            {
                "batch_id": f"{year}",
                "train_dates": train_dates,
                "valid_dates": valid_dates,
                "test_dates": test_dates,
            }
        )

    return batches
