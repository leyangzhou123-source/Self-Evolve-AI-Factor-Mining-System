def split_train_test(df, split_date):
    train = df.loc[:split_date].copy()
    test = df.loc[split_date:].copy()
    return train, test