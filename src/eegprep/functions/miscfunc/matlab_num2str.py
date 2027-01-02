"""MATLAB scalar number formatting used in event labels and commands."""

import math

import numpy as np


def _event_type_is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _matlab_num2str(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    if isinstance(value, str):
        return value
    if not _event_type_is_number(value):
        if value is None or (isinstance(value, np.ndarray) and value.size == 0):
            return ""
        return str(value)
    number = float(value)
    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "Inf" if number > 0 else "-Inf"
    magnitude = abs(number)
    if number == math.trunc(number) and math.ulp(magnitude) <= 1:
        return str(int(number))
    return format(number, f".{_num2str_significant_digits(magnitude)}g")


def _num2str_significant_digits(magnitude: float) -> int:
    """``num2str`` precision: ``min(12, max(1, floor(log10(|x|))+1)) + 4``."""
    exponent = math.floor(math.log10(magnitude))
    power = 10.0**exponent
    if power > magnitude:
        exponent -= 1
    elif 10.0 ** (exponent + 1) <= magnitude:
        exponent += 1
    return min(12, max(1, exponent + 1)) + 4
