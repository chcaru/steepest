"""Single training run: one optimizer spec at one learning rate.

    python experiments/train.py --opt muon  --lr 1e-2 --steps 1200 --seed 0
    python experiments/train.py --opt adamw --lr 1e-3 --steps 1200 --seed 0
    python experiments/train.py --download --steps 0        # just fetch the corpus

Appends one row to results/ledger.jsonl (override with --ledger) and prints a
one-line result table. Optimizer specs: adamw, muon, shape:MODE:P:LAM,
shrink:LAM:RENORM, tr:TRUST.
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from steepest.data import download_text8, load_text8, resolve_corpus_path
from steepest.train import run

DEFAULT_LEDGER = os.path.join(REPO_ROOT, 'results', 'ledger.jsonl')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--opt', '--spec', dest='opt', default='muon',
                    help='optimizer spec (adamw, muon, shape:.., shrink:.., tr:..)')
    ap.add_argument('--lr', type=float, default=0.02, help='main (matrix) learning rate')
    ap.add_argument('--lr-aux', type=float, default=3e-3,
                    help='AdamW lr for embeddings / head / 1D params')
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--corpus', default=None, help='path to a text8 corpus file')
    ap.add_argument('--download', action='store_true', help='fetch text8 if missing')
    ap.add_argument('--ledger', default=DEFAULT_LEDGER,
                    help='append the run record here (default results/ledger.jsonl)')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    if a.steps == 0:
        # Corpus-provisioning mode: fetch/cache the corpus and exit.
        if a.download:
            download_text8(a.corpus)
        load_text8(a.corpus)  # builds the .npy cache
        print(f"corpus ready ({resolve_corpus_path(a.corpus)}); "
              f"nothing to train at --steps 0")
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.ledger)), exist_ok=True)
    rec = run(a.opt, a.lr, lr_a=a.lr_aux, steps=a.steps, seed=a.seed,
              log=a.ledger, quiet=a.quiet, corpus=a.corpus, download=a.download)

    print()
    print(f"{'spec':>16} {'lr':>9} {'seed':>5} {'steps':>7} {'val':>9} {'wall(s)':>9}")
    print(f"{rec['spec']:>16} {rec['lr']:>9g} {rec['seed']:>5} {rec['steps']:>7} "
          f"{rec['val']:>9.4f} {rec['wall']:>9.1f}")
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
