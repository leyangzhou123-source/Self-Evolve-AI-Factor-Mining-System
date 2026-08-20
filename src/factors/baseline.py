from src.factors.expression import FactorExpression


TRADING_WINDOWS = [10, 20, 60, 200, 252]


def build_baseline_factors(windows: list[int] | None = None) -> list[FactorExpression]:
    windows = windows or TRADING_WINDOWS
    factors: list[FactorExpression] = []

    for window in windows:
        horizon_label = "1y" if window == 252 else f"{window}d"

        factors.extend(
            [
                FactorExpression(
                    name=f"momentum_{horizon_label}",
                    formula=f"(close / Delay(close, {window})) - 1",
                    metadata={"family": "momentum", "window": window},
                ),
                FactorExpression(
                    name=f"reversal_{horizon_label}",
                    formula=f"-(Delta(close, {window}) / Delay(close, {window}))",
                    metadata={"family": "reversal", "window": window},
                ),
                FactorExpression(
                    name=f"volatility_{horizon_label}",
                    formula=f"-Std(returns, {window})",
                    metadata={"family": "volatility", "window": window},
                ),
                FactorExpression(
                    name=f"volume_surge_{horizon_label}",
                    formula=f"(volume / Mean(volume, {window})) - 1",
                    metadata={"family": "volume", "window": window},
                ),
            ]
        )

    factors.extend(
        [
            FactorExpression(
                name="momentum_20d_sector_neutral",
                formula="NeutralizeSector((close / Delay(close, 20)) - 1, sector_map)",
                metadata={"family": "momentum", "window": 20, "sector_neutral": True},
            ),
            FactorExpression(
                name="momentum_60d_winsorized",
                formula="Winsorize((close / Delay(close, 60)) - 1)",
                metadata={"family": "momentum", "window": 60, "winsorized": True},
            ),
            FactorExpression(
                name="trend_strength_200d",
                formula="ZScore((Mean(close, 20) / Mean(close, 200)) - 1)",
                metadata={"family": "trend", "window": 200},
            ),
            FactorExpression(
                name="price_position_1y",
                formula="TsRank(close, 252)",
                metadata={"family": "trend", "window": 252},
            ),
        ]
    )
    return factors
