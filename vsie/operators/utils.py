"""
Module has aditional functions to calculate the VSIE operators.
"""

import numpy as _np
from numba import jit

@jit(nopython=True)
def _norm(vector):
    aux = 0
    for i in range(len(vector)):
        aux += vector[i] * vector[i]
    return aux**0.5

@jit(nopython=True)
def _dot(vector1, vector2):
    aux = 0
    for i in range(len(vector1)):
        aux += vector1[i] * vector2[i]
    return aux
