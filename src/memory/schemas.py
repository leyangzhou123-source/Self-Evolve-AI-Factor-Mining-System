from dataclasses import dataclass


@dataclass
class SuccessfulPattern:
    formula: str
    reason: str


@dataclass
class ForbiddenRegion:
    formula: str
    reason: str