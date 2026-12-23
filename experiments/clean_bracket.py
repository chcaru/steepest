"""Re-establish both arms' lr brackets under DETERMINISM, at one seed.

Two defects in the H128 bracket made this necessary, both found by re-running
a control and not recognising the number that came back.

1. MIXED SEEDS INSIDE ONE BRACKET. results/h128_champ_lin.json holds
   lr=0.006 and lr=0.0075 at seed 5300 but lr=0.009 and lr=0.012 at seed 5301.
   The champion's "interior optimum at 0.0075" therefore compares 0.94645
   (s5300) against 0.94728 (s5301), and s5300 runs systematically lower than
   s5301 on this cell (0.94645 vs 0.94699). Part of the apparent rise to the
   right of the optimum is a seed change, not an lr change.
   results/h128_muon_lin.json records no seed at all.

2. NO REPRODUCIBILITY FLOOR. Repeating the champion's own bracket cell three
   times at fixed seed gave 0.94696 / 0.94745 / 0.94714, spread 4.87e-4. The
   bracket's lr differences are ~8e-4, i.e. under 2x the run-to-run spread.

Both are fixed here: one seed throughout, and train.enable_determinism() so
repeats are bit-identical and every difference below is caused by lr alone.

This does NOT threaten the headline. The champion-vs-Muon gap is 4.9e-3, about
20x the run sd, and 'linear beats cosine' was 2.8e-3 on the champion. What it
threatens is the precise LOCATION of each arm's optimum, which is exactly what
a fair gap requires -- both arms must sit at a strictly interior optimum before
any gap is quoted.

Numbers here are NOT comparable to older ledger rows: determinism forces the
math SDPA kernel, which changes the arithmetic. Both arms are re-measured in
the new regime so the comparison stays within it.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steepest import train as T

STEPS = 9600
B2 = 1.0 - 192.0 / STEPS
CHAMP = 'wd:0.05:mp:32:b2:%g:eqns:m:ema:0.75:ns4' % B2
MUON = 'wd:0.05:muon'

ARMS = {
    'champ': (CHAMP, 0.006, (0.0045, 0.006, 0.0075, 0.009, 0.012)),
    'muon': (MUON, 0.012, (0.006, 0.0075, 0.009, 0.012, 0.015)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, default=5300)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    T.enable_determinism()
    spec, lr_a, grid = ARMS[a.arm]
    out = []
    try:
        for lr in grid:
            r = T.run(spec, lr, lr_a=lr_a, steps=STEPS, seed=a.seed,
                      shape='lin', quiet=True)
            out.append(dict(arm=a.arm, lr=lr, seed=a.seed, val=r['val'],
                            wall=r['wall'], det=r['det']))
            print('%-6s lr=%-8g %.5f' % (a.arm, lr, r['val']), flush=True)
    finally:
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=1)
    if out:
        b = min(out, key=lambda r: r['val'])
        i = [r['lr'] for r in out].index(b['lr'])
        interior = 0 < i < len(out) - 1
        print('BEST lr=%g -> %.5f  %s' % (
            b['lr'], b['val'],
            'INTERIOR' if interior else 'AT GRID EDGE -- extend the grid'),
            flush=True)


if __name__ == '__main__':
    main()
