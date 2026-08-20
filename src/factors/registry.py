class FactorRegistry:
    def __init__(self):
        self._factors = {}

    def register(self, factor_expr):
        self._factors[factor_expr.name] = factor_expr

    def get(self, name: str):
        return self._factors[name]

    def list_all(self):
        return list(self._factors.values())

    def register_many(self, factor_exprs):
        for factor_expr in factor_exprs:
            self.register(factor_expr)
