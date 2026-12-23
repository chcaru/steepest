"""Round 01. Four studies, each runnable on its own.

    python experiments/round_01.py --study gain       # H6/H7: the gain curve
    python experiments/round_01.py --study structure  # is it shape, or noise?
    python experiments/round_01.py --study compute    # matched compute
    python experiments/round_01.py --study ordering   # momentum before polar?

What each one is for
--------------------

**gain** -- Muon's quintic has no fixed point at 1. Its iterates land on a
2-cycle near {0.68, 1.13}, so the gain applied to a singular value depends on
the parity of how many iterations it took to reach the attractor, i.e. on
log(sigma). The result is a log-periodic ripple across the spectrum, not a
uniform under-convergence. `gain:alpha` interpolates linearly from that curve
(alpha=0, which *is* Muon in float32) to the exact polar factor (alpha=1). If
alpha=1 wins, Muon is leaving performance on the table and the answer is a
better polar iteration. If alpha=0 wins, the ripple is doing work.

**structure** -- if the ripple does work, what kind? Three arms hold different
things fixed:
  shuffle      Muon's exact multiset of gains, randomly reassigned across
               singular values. Kills the sigma <-> gain correspondence and
               nothing else.
  jitter:0.25  flat gains times uniform noise of matched amplitude. Kills the
               correspondence *and* the distribution.
  band:f       hard rank mask, top f of directions at gain 1 and the rest at
               zero -- the clean tail ablation the round-00 shrinkage arms
               were not, since a soft ridge attenuates every direction.
  bandinv:f    the complement, as a sanity check that the top matters at all.

**compute** -- the round-00 headline is a matched-*step* result and Muon costs
~2.2x AdamW per step, so it hands Muon 2.2x the compute. This re-runs both
under a wall-clock budget, with each arm's step count set by its own measured
throughput and each arm's lr swept at its own horizon.

**ordering** -- 2606.03899 argues the momentum EMA is itself the denoiser, so
orthogonalizing before averaging wastes it. `preorth` and `polaronly` test
that at this scale. An absent effect here would itself be informative.

Every run appends one row to results/ledger.jsonl.
"""
import argparse
import datetime
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import torch

from steepest.data import corpus_tag, download_text8
from steepest.train import run
from steepest import gpulock

DEFAULT_LEDGER = os.path.join(REPO_ROOT, 'results', 'ledger.jsonl')
HARNESS_FMT = 'gpt-6L-384d-6h-text8-char-seq256-bs{B}'
DEVICE = 'rtx5090'


def harness_label(B, d=384, nl=6, nh=6, T=256, corpus=None):
    """The ledger's `harness` field, derived from the shape actually trained.

    This used to be a constant format string with the model shape baked in,
    which meant `go()` could not vary the model at all -- and worse, that a
    caller who reached past `go()` into `run(d=512)` would emit a row labelled
    `384d`. Two model sizes would then share one harness string, and the rule
    that makes every comparison in this program legible ("never compare across
    harnesses") would silently have nothing to bite on.

    The corpus is in here for exactly that reason. It was a hardcoded `text8`
    until fil9 arrived. The *step budget* was left out of this label and had to
    be found and fixed four separate times, each time because two runs that
    differed in an invisible axis got pooled; a corpus that is invisible here
    would be the fifth. `corpus_tag(None)` is `text8`, so every historical row
    keeps its own label byte-for-byte.

    Defaults reproduce the historical string byte-for-byte, so no existing row
    is orphaned. `scripts/harness_wiring.py` pins that against the ledger.
    """
    return f'gpt-{nl}L-{d}d-{nh}h-{corpus_tag(corpus)}-char-seq{T}-bs{B}'


# lr grids. Muon's optimum at this harness is 1e-2 with 5e-3 and 2e-2 both
# costing ~0.015, so this brackets it on both sides -- round 00's mistake was
# grids that only went upward, which left four arms' optima unbracketed.
MUON_LRS = [5e-3, 1e-2, 2e-2, 4e-2]
ADAMW_LRS = [5e-4, 1e-3, 2e-3]


def emit(rec, study, ledger, B, extra=None, rnd='01',
         d=384, nl=6, nh=6, T=256, corpus=None):
    row = dict(round=rnd, harness=harness_label(B, d, nl, nh, T, corpus),
               device=DEVICE,
               study=study, ts=datetime.datetime.now().isoformat(timespec='seconds'))
    row.update(rec)
    if extra:
        row.update(extra)
    # newline='\n' explicitly: on Windows a bare text-mode append writes CRLF,
    # while every one of the 945 rows committed before this fix is LF. That
    # mixture is not merely cosmetic -- repair_ledger.py rewrites the file with
    # newline='\n', so if it ever fired it would silently normalise the CRLF
    # rows and show up as deletions in a data file whose whole audit story is
    # "appends only, zero deletions".
    with open(ledger, 'a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(row) + '\n')
    return row



def go(spec, lr, ledger, study, seeds, steps=1200, corpus=None, budget=None,
       lr_a=None, B=48, rnd='01', d=384, nl=6, nh=6, T=256):
    # Single-holder GPU lock. Two concurrent training jobs contend for the
    # device and append duplicate ledger rows for the same (spec, lr, seed);
    # that happened once and was caught only by an adversarial audit, not by
    # the operator discipline that was supposed to prevent it. See
    # steepest/gpulock.py.
    gpulock.acquire(f'{spec} @ {lr} study={study} seeds={list(seeds)}')
    out = []
    for sd in seeds:
        la = lr if (lr_a is None and spec == 'adamw') else (lr_a or 3e-3)
        t0 = time.perf_counter()
        r = run(spec, lr, lr_a=la, steps=steps, seed=sd, quiet=True,
                corpus=corpus, budget=budget, B=B, d=d, nl=nl, nh=nh, T=T,
                extra=dict(batch=B, lr_a=la))
        emit(r, study, ledger, B, rnd=rnd, d=d, nl=nl, nh=nh, T=T,
             corpus=corpus)
        print(f"  {spec:>14} lr={lr:<8g} seed={sd} steps={r['steps']:<5d} "
              f"val={r['val']:.4f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
        out.append(r)
        torch.cuda.empty_cache()
    return out


def best_of(rows):
    return min(rows, key=lambda r: r['val'])


def report(title, table, baseline=None):
    print(f"\n=== {title} ===")
    print(f"{'arm':>16} {'best lr':>9} {'val (mean)':>11} {'sd':>8} {'n':>3} "
          f"{'steps':>7}")
    for arm, rows in table.items():
        by_lr = {}
        for r in rows:
            by_lr.setdefault(r['lr'], []).append(r['val'])
        blr = min(by_lr, key=lambda k: sum(by_lr[k]) / len(by_lr[k]))
        vs = by_lr[blr]
        mean = sum(vs) / len(vs)
        sd = (sum((v - mean) ** 2 for v in vs) / max(1, len(vs) - 1)) ** 0.5
        sts = [r['steps'] for r in rows if r['lr'] == blr]
        lo, hi = min(by_lr), max(by_lr)
        flag = ' BOUNDARY' if blr in (lo, hi) else ''
        print(f"{arm:>16} {blr:>9g} {mean:>11.4f} {sd:>8.4f} {len(vs):>3d} "
              f"{sum(sts)//len(sts):>7d}{flag}")
    if baseline and baseline in table:
        paired(table, baseline)
    print("Read the BOUNDARY flag as 'this optimum is an upper bound, not a "
          "measurement'. Run-to-run nondeterminism at this harness is sd ~ "
          "0.0011 at matched steps; genuine seed-to-seed spread is arm-"
          "dependent and has been as high as 0.008 (adamw). Trust the paired "
          "block over the marginal means where both are present.")


def paired(table, baseline):
    """Per-(lr, seed) differences against a baseline arm.

    Worth more than the marginal means. At matched steps and matched seed
    every arm sees the same data order AND the same eval draw, so the cell
    difference cancels both the eval offset and most of the seed effect. This
    is why a study can resolve ~0.001 with two seeds when the between-arm
    spread alone would need dozens.
    """
    base = {(r['lr'], r['seed']): r['val'] for r in table[baseline]}
    if len(set(r['steps'] for rows in table.values() for r in rows)) > 1:
        print(f"\n(no paired block: step counts differ across arms, so cells "
              f"are not comparable)")
        return
    print(f"\n{'arm':>16} {'mean d':>9} {'se':>9} {'t':>7} {'n':>3}   "
          f"(vs {baseline}, paired by lr+seed)")
    for arm, rows in table.items():
        if arm == baseline:
            continue
        ds = [r['val'] - base[(r['lr'], r['seed'])] for r in rows
              if (r['lr'], r['seed']) in base]
        if len(ds) < 2:
            continue
        m = sum(ds) / len(ds)
        sd = (sum((d - m) ** 2 for d in ds) / (len(ds) - 1)) ** 0.5
        se = sd / len(ds) ** 0.5
        print(f"{arm:>16} {m:>+9.5f} {se:>9.5f} {m/se if se else 0:>7.2f} "
              f"{len(ds):>3d}")


def study_gain(a, ledger):
    table = {}
    for al in [float(x) for x in a.alphas.split(',')]:
        spec = f'gain:{al:g}'
        rows = []
        for lr in MUON_LRS:
            rows += go(spec, lr, ledger, 'gain', a.seeds, a.steps, a.corpus)
        table[spec] = rows
    # bf16 reference: alpha=0 is the same operator in float32, so the gap
    # between them is precision, not shape.
    rows = []
    for lr in MUON_LRS:
        rows += go('muon', lr, ledger, 'gain', a.seeds, a.steps, a.corpus)
    table['muon (bf16)'] = rows
    report('gain curve: Muon (alpha=0) -> exact polar (alpha=1)', table,
           baseline='gain:0')


def study_structure(a, ledger):
    table = {}
    specs = ['gain:0', 'gain:1', 'shuffle', 'jitter:0.25']
    specs += [f'band:{f}' for f in a.bands.split(',')]
    specs += ['bandinv:0.25']
    for spec in specs:
        rows = []
        for lr in a.lrs_structure:
            rows += go(spec, lr, ledger, 'structure', a.seeds, a.steps, a.corpus)
        table[spec] = rows
    report('is the ripple structure, or just perturbation?', table)


def study_compute(a, ledger):
    """Matched wall clock, at whatever batch size --batch says.

    The result of this study is meaningless without the corresponding row of
    `experiments/cost_ratio.py`, because Muon's per-step overhead is a fixed
    cost per matrix while the gradient cost scales with tokens per step. At
    bs=48 Muon costs 2.20x AdamW; at bs=768 it costs 1.06x. So "matched
    compute" is a completely different bargain at the two ends, and a result at
    one says nothing about the other.
    """
    table = {}
    for spec, lrs in (('muon', a.lrs or MUON_LRS),
                      ('adamw', a.lrs_adamw or ADAMW_LRS)):
        rows = []
        for lr in lrs:
            rows += go(spec, lr, ledger, 'compute', a.seeds, a.steps, a.corpus,
                       budget=a.budget, B=a.batch)
        table[spec] = rows
    report(f'matched compute ({a.budget:g}s/run, batch {a.batch}, '
           f'{a.batch*256:,} tokens/step)', table)


def study_ordering(a, ledger):
    table = {}
    for spec in a.specs.split(',') if a.specs else ('muon', 'preorth', 'polaronly'):
        rows = []
        for lr in (a.lrs or MUON_LRS):
            rows += go(spec, lr, ledger, 'ordering', a.seeds, a.steps, a.corpus)
        table[spec] = rows
    report('momentum then polar, or polar then momentum?', table,
           baseline='muon')


def study_cheap(a, ledger):
    """How little orthogonalisation is enough?

    This study only makes sense if `gain` comes back null. If the exact polar
    factor is worth nothing over Muon's 5-step approximation, then accuracy is
    not what Muon is buying, and the interesting direction is the opposite one:
    spend *less*. Under a wall-clock budget a cheaper step buys more steps, so
    a worse orthogonalisation can win outright.

    k=1 is a bare scaled gradient (one quintic step is just a polynomial in
    G G^T applied once, nowhere near orthogonal); k=5 is Muon; k=8 is past the
    point where the iterates have reached the 2-cycle. If k=2 or 3 matches k=5
    at matched compute, the deployed default is over-provisioned.
    """
    table = {}
    for k in [int(x) for x in a.ns.split(',')]:
        spec = f'ns:{k}'
        rows = []
        for lr in (a.lrs or MUON_LRS):
            rows += go(spec, lr, ledger, 'cheap', a.seeds, a.steps, a.corpus,
                       budget=a.budget)
        table[spec] = rows
    rows = []
    for lr in (a.lrs_adamw or ADAMW_LRS):
        rows += go('adamw', lr, ledger, 'cheap', a.seeds, a.steps, a.corpus,
                   budget=a.budget)
    table['adamw'] = rows
    report(f'how few Newton-Schulz steps suffice? ({a.budget:g} s per run)',
           table)


def study_accum(a, ledger):
    """Muon's momentum coefficient, and whether Nesterov earns its place.

    Both are inherited defaults, not measured ones. The reason to expect them
    to be wrong for Muon specifically: orthogonalisation applies roughly equal
    gain to every singular direction, including the noise-dominated tail that a
    non-orthogonalising method leaves small. That amplification has to be paid
    for somewhere, and the natural place is a longer averaging window. If so,
    Muon's optimal beta should sit above AdamW's, and above its own default.

    This costs nothing extra per step, which makes it the cheapest place in the
    whole program where a real improvement could be hiding.
    """
    table = {}
    for b in [float(x) for x in a.betas.split(',')]:
        spec = f'mom:{b:g}'
        rows = []
        for lr in (a.lrs or MUON_LRS):
            rows += go(spec, lr, ledger, 'accum', a.seeds, a.steps, a.corpus,
                       B=a.batch, budget=a.budget if a.budgeted else None)
        table[spec] = rows
    rows = []
    for lr in (a.lrs or MUON_LRS):
        rows += go('nonesterov', lr, ledger, 'accum', a.seeds, a.steps,
                   a.corpus, B=a.batch, budget=a.budget if a.budgeted else None)
    table['nonesterov'] = rows
    report(f'momentum coefficient and Nesterov (batch {a.batch})', table,
           baseline='mom:0.95')


STUDIES = dict(gain=study_gain, structure=study_structure,
               compute=study_compute, ordering=study_ordering,
               cheap=study_cheap, accum=study_accum)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--study', default='gain', help=f"{'|'.join(STUDIES)}|all")
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--alphas', default='0,0.25,0.5,0.75,1')
    ap.add_argument('--bands', default='0.25,0.5')
    ap.add_argument('--ns', default='1,2,3,5,8',
                    help='Newton-Schulz step counts, for --study cheap')
    ap.add_argument('--betas', default='0.8,0.9,0.95,0.98,0.99',
                    help='momentum coefficients, for --study accum')
    ap.add_argument('--budgeted', action='store_true',
                    help='run --study accum under the wall-clock budget too')
    ap.add_argument('--budget', type=float, default=32.0,
                    help='wall-clock seconds per run, for --study compute')
    ap.add_argument('--batch', type=int, default=48,
                    help='batch size; sets tokens/step, which sets the '
                         'Newton-Schulz overhead ratio (see cost_ratio.py)')
    ap.add_argument('--corpus', default=None)
    ap.add_argument('--specs', default=None,
                    help='comma-separated spec override (ordering study)')
    ap.add_argument('--lrs', default=None,
                    help='comma-separated lr override, for extending a grid '
                         'whose optimum landed on the boundary')
    ap.add_argument('--lrs-adamw', default=None,
                    help='comma-separated lr override for the adamw arm')
    ap.add_argument('--download', action='store_true')
    ap.add_argument('--ledger', default=DEFAULT_LEDGER)
    a = ap.parse_args()
    a.seeds = tuple(int(x) for x in a.seeds.split(',') if x.strip())
    a.lrs = [float(x) for x in a.lrs.split(',')] if a.lrs else None
    a.lrs_adamw = ([float(x) for x in a.lrs_adamw.split(',')]
                   if a.lrs_adamw else None)
    # the decomposition-based arms cost ~14x Muon per step, so their grid is
    # narrower on purpose; it is still bracketed around Muon's optimum
    a.lrs_structure = [5e-3, 1e-2, 2e-2]

    os.makedirs(os.path.dirname(os.path.abspath(a.ledger)), exist_ok=True)
    if a.download:
        download_text8(a.corpus)

    names = list(STUDIES) if a.study == 'all' else a.study.split(',')
    t0 = time.perf_counter()
    for n in names:
        print(f"\n######## study: {n} ########", flush=True)
        STUDIES[n](a, a.ledger)
    print(f"\ntotal {time.perf_counter()-t0:.0f}s")


if __name__ == '__main__':
    main()
