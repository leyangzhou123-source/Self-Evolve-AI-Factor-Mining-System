from abc import ABC, abstractmethod


class Operator(ABC):
    name: str = "base_operator"
    arity: int = 1

    @abstractmethod
    def __call__(self, *args, **kwargs):
        pass