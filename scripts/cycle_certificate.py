"""Prove a local period-four orbit of the real Muon quintic using rationals.

No floating-point iteration, GPU or third-party dependencies. Each input
interval is positive. Bound p' term by term, check monotonicity, and round
endpoint images OUTWARDS on a decimal grid to limit denominator growth.
"""
import ast
from fractions import Fraction as Q
from itertools import combinations
from math import ceil, floor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = 10**14
INITIAL = (Q('0.68191931'), Q('0.68191933'))


def coefficients():
    tree = ast.parse((ROOT / 'steepest/polar.py').read_text(encoding='utf-8'))
    (values,) = [ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and any(
                     isinstance(t, ast.Name) and t.id == 'NS_QUINTIC' for t in n.targets)]
    if values != (3.4445, -4.7750, 2.0315):
        raise ValueError('quintic has changed')
    return tuple(Q(str(v)) for v in values)


def advance(interval, coeffs):
    lo, hi = interval
    a, b, c = coeffs
    if not (0 < lo <= hi and b < 0 < c):
        raise ValueError('outside derivative bound assumptions')
    left = a + 3*b*hi**2 + 5*c*lo**4
    right = a + 3*b*lo**2 + 5*c*hi**4
    if left <= 0 <= right:
        raise ValueError('monotonicity not certified')
    u, v = sorted(x*(a + x*x*(b + x*x*c)) for x in (lo, hi))
    return (Q(floor(u*GRID), GRID), Q(ceil(v*GRID), GRID)), max(abs(left), abs(right))


def certify(initial=INITIAL):
    coeffs = coefficients()
    boxes, bound = [initial], Q(1)
    for _ in range(4):
        box, slope = advance(boxes[-1], coeffs)
        boxes.append(box)
        bound *= slope
    if not (initial[0] < box[0] <= box[1] < initial[1] and bound < Q('0.143')):
        raise ValueError('return map is not certified to contract into the initial interval')
    for (a,b),(c,d) in combinations(boxes[:4], 2):
        if not (b < c or d < a):
            raise ValueError('shorter period not excluded')
    # Demonstrate one point in the basin without conflating it with all inputs.
    box = (Q(1,2), Q(1,2))
    for k in range(101):
        if initial[0] <= box[0] and box[1] <= initial[1]:
            return boxes, bound, k
        box, _ = advance(box, coeffs)
    raise ValueError('entry of 1/2 into the interval not certified')


def decimal(x):
    integer, rest = divmod(x*GRID, 1)
    if rest:
        raise ValueError('value is off the decimal grid')
    return f'{integer//GRID}.{integer%GRID:014d}'


if __name__ == '__main__':
    boxes, bound, k = certify()
    print('VERIFIED local certificate for the real polynomial in steepest/polar.py')
    for j,(lo,hi) in enumerate(boxes):
        print(f'I{j}  [{decimal(lo)}, {decimal(hi)}]')
    print('Product of derivative suprema <=', decimal(Q(ceil(bound*GRID), GRID)))
    print(f'1/2 enters I0 after {k} iterations. I4 lies strictly inside I0.')
    print('The first four boxes are disjoint. The attracting orbit has least period 4.')
