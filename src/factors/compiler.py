class FactorCompiler:
    def __init__(self, operator_registry: dict):
        self.operator_registry = operator_registry

    def compile(self, formula: str):
        def _compiled(context: dict):
            namespace = {"__builtins__": {}}
            namespace.update(self.operator_registry)
            namespace.update(context)
            return eval(formula, namespace, {})
        return _compiled
