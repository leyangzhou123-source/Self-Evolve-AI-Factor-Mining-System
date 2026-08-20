def orthogonal_weight_combine(signal_df, weights):
    return signal_df.mul(weights, axis=1).sum(axis=1)