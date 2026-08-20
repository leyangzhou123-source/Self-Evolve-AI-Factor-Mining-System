import numpy as np


def add(x, *others):
    result = x
    for value in others:
        result = result + value
    return result


def sub(x, y):
    return x - y


def mul(x, *others):
    result = x
    for value in others:
        result = result * value
    return result


def div(x, y):
    return x / y


def abs_value(x):
    return np.abs(x)


def log1p(x):
    return np.log1p(x)


def log(x):
    return np.log(x)


def signed_power(x, p: float):
    return np.sign(x) * (np.abs(x) ** p)


def negate(x):
    return -x


def sign(x):
    return np.sign(x)


def min2(x, y):
    return np.minimum(x, y)


def max2(x, y):
    return np.maximum(x, y)
