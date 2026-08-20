import pandas as pd


def build_panel_context(
    market_data: pd.DataFrame,
    fields: list[str] | None = None,
    sector_map: pd.Series | dict[str, str] | None = None,
) -> dict[str, object]:
    fields = fields or ["open", "high", "low", "close", "volume", "returns", "dollar_volume"]
    context: dict[str, object] = {}

    sorted_data = market_data.copy()
    sorted_data["date"] = pd.to_datetime(sorted_data["date"])
    sorted_data = sorted_data.sort_values(["date", "symbol"]).reset_index(drop=True)

    for field in fields:
        if field not in sorted_data.columns:
            continue
        matrix = sorted_data.pivot(index="date", columns="symbol", values=field).sort_index()
        context[field] = matrix

    columns = context.get("close")
    if sector_map is None and columns is not None:
        sector_map = pd.Series("market", index=columns.columns, name="sector")
    elif isinstance(sector_map, dict):
        sector_map = pd.Series(sector_map, name="sector")

    if sector_map is not None:
        context["sector_map"] = sector_map.reindex(columns.columns if columns is not None else sector_map.index)

    return context
