"""Where does this harness sit, relative to how Muon is actually deployed?

Round 01's matched-compute study found AdamW beating Muon outright on wall
clock. Before that becomes a claim about Muon it has to be checked against an
obvious confound: Muon's overhead is a *fixed* cost per matrix per step, while
the gradient cost grows with the number of tokens in the batch. So the
orthogonalisation overhead is not a property of Muon, it is a property of the
tokens-per-step of the harness you measure it on.

This harness runs 48 x 256 = 12,288 tokens per step. Production language-model
training runs on the order of 0.5M. If the overhead ratio is strongly
batch-dependent then a matched-compute comparison at bs=48 says very little
about matched-compute at realistic scale, and the honest move is either to
report the ratio alongside the result or to move the harness.

    python experiments/cost_ratio.py
    python experiments/cost_ratio.py --batches 24,48,96,192,384 --specs adamw,muon,ns:2
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import torch

from steepest.data import download_text8
from steepest.train import get_data, measure_step_cost


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batches', default='12,24,48,96,192,384')
    ap.add_argument('--specs', default='adamw,muon,ns:1,ns:2,ns:3')
    ap.add_argument('--seq', type=int, default=256)
    ap.add_argument('--corpus', default=None)
    ap.add_argument('--download', action='store_true')
    a = ap.parse_args()
    if a.download:
        download_text8(a.corpus)
    specs = a.specs.split(',')
    Bs = [int(x) for x in a.batches.split(',')]

    print(f"{'tokens/step':>12} {'batch':>6} " +
          ' '.join(f'{s:>9}' for s in specs) + '   overhead vs adamw')
    rows = []
    for B in Bs:
        data = get_data(a.corpus, a.seq, B)
        ms = []
        for s in specs:
            try:
                dt = measure_step_cost(s, 1e-2 if s != 'adamw' else 1e-3, 3e-3,
                                       data, cal=25, warm=10)
                ms.append(dt * 1e3)
            except torch.cuda.OutOfMemoryError:
                ms.append(float('nan'))
            torch.cuda.empty_cache()
        base = ms[0]
        over = ' '.join(f'{m/base:>5.2f}x' for m in ms[1:])
        print(f"{B*a.seq:>12,} {B:>6} " +
              ' '.join(f'{m:>9.2f}' for m in ms) + f'   {over}', flush=True)
        rows.append((B, ms))

    print("\nms/step, measured warm (10 warmup + 25 timed steps).")
    print("The rightmost columns are each spec's cost as a multiple of AdamW's.")
    print("A matched-compute comparison is only meaningful alongside this "
          "ratio: it is the exchange rate between 'a step' and 'a second'.")
    print("For reference, production LLM training runs 1e5-1e6 tokens/step, "
          "where the Newton-Schulz cost is a small percentage rather than a "
          "multiple.")


if __name__ == '__main__':
    main()
