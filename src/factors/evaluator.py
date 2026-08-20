class FactorEvaluator:
    def __init__(self, compiler):
        self.compiler = compiler

    def evaluate(self, expression, context: dict):
        fn = self.compiler.compile(expression.formula)
        return fn(context)