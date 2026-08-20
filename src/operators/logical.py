import numpy as np


def if_else(cond, x, y):
    if hasattr(x, "where"):
        return x.where(cond, y)
    return np.where(cond, x, y)


def greater(x, y):
    return x > y


def less(x, y):
    return x < y


def equal(x, y):
    return x == y


def logical_and(x, y):
    return np.logical_and(x, y)


def logical_or(x, y):
    return np.logical_or(x, y)
