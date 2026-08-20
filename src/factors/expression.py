from dataclasses import dataclass


@dataclass
class FactorExpression:
    name: str
    formula: str
    metadata: dict | None = None