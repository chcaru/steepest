"""Regenerate every round-01 statistic from the ledger.

The point of this file is that no number in the writeup should exist only in a
log. If a claim cannot be reproduced by `python scripts/analyze.py`, it is not
a result. This is the tool that catches the four failure modes that have
actually bitten this project:

  1. an lr optimum sitting on the edge of its grid (an upper bound reported as
     a measurement) -- flagged BOUNDARY;
  2. rows from before and after the fixed-eval change pooled into one mean --
     refused outright;
  3. a between-arm gap quoted without the paired statistic that a matched-step
     design makes available -- printed automatically when the design allows;
  4. an arm compared against another at a different batch size or budget --
     grouped separately;
  5. a wall-clock-budgeted study whose arms did not all run at the same
     steps/s, so machine load has been read as an arm effect -- flagged
     THROUGHPUT(cell) per run and THROUGHPUT(arm) per cohort.

Usage:
    python scripts/analyze.py                  # every round-01 study
    python scripts/analyze.py --study compute  # one study
    python scripts/analyze.py --round 00
"""
import argparse
import collections
import itertools
import json
import math
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(REPO_ROOT, 'results', 'ledger.jsonl')

# --- calibration for arm_throughput_check() ---------------------------------
# LOAD_NOISE_FLOOR is the largest *within-cell* throughput spread anywhere in
# the budgeted ledger: identical spec, identical lr, differing only by seed, so
# nothing but machine load can move it. MEASURED 2026-08-09 over the 144
# multi-run cells in results/ledger.jsonl -- max 6.4% (accum, bs=48, mom:0.9,
# lr=0.08), median 0.4%, and every value above 6.4% belongs to a *matched-step*
# cohort, which this check never looks at. It is a floor, not a threshold: a
# cohort whose own cells are noisier than this raises its own bar.
LOAD_NOISE_FLOOR = 0.064
# How far above the noise floor across-arm spread has to sit before it is
# called an effect rather than noise. The three calibration cohorts, MEASURED
# 2026-08-09 with the study exemptions below disabled:
#   accum bs=384 budgeted   across  4.5%   floor 6.4%   ratio 0.71  -> clean
#   compute bs=384 budgeted across  7.3%   floor 6.4%   ratio 1.14  -> clean
#   accum bs=48 budgeted    across 21.1%   floor 6.4%   ratio 3.28  -> FLAG
# Every margin in (1.14, 3.28) gives those three verdicts, so 1.5 is a choice
# inside a wide plateau rather than a tuned constant; the ratio is printed so
# a reader can apply their own. Those ratios move as the ledger grows, which
# is why the self-test asserts the verdicts and not the numbers.
ARM_SPREAD_MARGIN = 1.5
# Studies whose arms are *not* isocost, where a large across-arm throughput
# spread is the experiment rather than a fault. Opt-out by name with a reason,
# because "does this arm change the FLOPs per step?" is a fact about the design
# that the ledger cannot infer -- an automatic rule would have to guess, and a
# guard that cries wolf on the two studies whose whole point is cost is a guard
# that gets ignored. Default for an unlisted study is to CHECK it: a new
# cost-varying study should fail loudly once and be declared here, rather than
# a new contaminated study passing silently.
COST_VARYING_STUDIES = {
    'cheap': 'arms are Newton-Schulz iteration counts (k=1..8) plus adamw; '
             'per-step cost is the independent variable (measured 176% '
             'across-arm spread at bs=48)',
    'compute': 'arms are different optimizers (muon vs adamw) compared at '
               'matched wall clock; the cost gap is the point of the study '
               '(measured 119% across-arm spread at bs=48)',
}


def load(path=LEDGER):
    return [json.loads(l) for l in open(path) if l.strip()]


def mean_sd(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return m, sd


def rel_spread(xs):
    """max/min - 1: the spread convention used for throughput everywhere here.

    A ratio rather than sd/mean because the quantity being guarded is "how many
    more steps did the luckiest arm get than the unluckiest", which is exactly
    what a wall-clock budget converts into loss, and because it is the
    convention LOAD_NOISE_FLOOR was measured with. Fewer than two positive
    values is not a spread of zero, it is the absence of one; both return 0.0
    and callers must not read that as "clean" without checking n.
    """
    xs = [x for x in xs if x > 0]
    if len(xs) < 2:
        return 0.0
    return max(xs) / min(xs) - 1.0


def _ranks(xs):
    """1-based ranks, ties sharing their average rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs, ys):
    """Rank correlation, or None where it is not defined.

    Used on per-arm (throughput, best val) pairs, where n is the number of arms
    -- 2 to 6 here. Rank rather than Pearson because the question is only
    "did the faster arms also win", and None below n=3 because with two arms
    the answer is +-1 by construction and carries no information.
    """
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sxy / (sxx * syy) ** 0.5


def welch(a, b):
    """Returns (diff, se, t, df). diff is mean(a) - mean(b)."""
    ma, sa = mean_sd(a)
    mb, sb = mean_sd(b)
    va, vb = sa ** 2 / len(a), sb ** 2 / len(b)
    se = (va + vb) ** 0.5
    if se == 0:
        return ma - mb, 0.0, float('nan'), 0.0
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return ma - mb, se, (ma - mb) / se, df


def perm_p(a, b, limit=200000):
    """Exact two-sided permutation p on the difference of means.

    Used instead of a t-test wherever n is small enough to enumerate, which is
    everywhere in this project. With n=6 vs n=6 there are only 924 splits, so
    'p = 0.002' means complete separation and nothing more -- worth knowing
    before quoting a t of 10 as if it were a z of 10.
    """
    pool = a + b
    na = len(a)
    obs = abs(sum(a) / na - sum(b) / len(b))
    combos = list(itertools.combinations(range(len(pool)), na))
    if len(combos) > limit:
        return None, len(combos)
    hits = 0
    total = sum(pool)
    for idx in combos:
        s = sum(pool[i] for i in idx)
        d = abs(s / na - (total - s) / (len(pool) - na))
        if d >= obs - 1e-12:
            hits += 1
    return hits / len(combos), len(combos)


def cells(rows):
    """Collapse replicate runs of the same (lr, seed) cell into one value.

    Same unit-of-replication argument as by_seed(). The dict comprehension this
    replaces silently kept the last duplicate, so a repeated cell entered a
    paired test once for the base arm and twice for every other arm: n doubled,
    se shrank by ~sqrt(2), t grew by ~sqrt(2).
    """
    g = collections.defaultdict(list)
    for r in rows:
        g[(r['lr'], r['seed'])].append(r['val'])
    return {k: sum(v) / len(v) for k, v in g.items()}


def by_seed(rows):
    """Collapse replicate runs of the same seed into one value.

    The seed is the unit of replication, not the run. Two runs at the same seed
    differ only by CUDA nondeterminism (sd ~ 0.0011) and are not independent
    evidence about the arm; pooling them as if they were deflates the sd and
    inflates every t built from it. Round 00's headline reported n=4 from three
    seeds and did exactly that.
    """
    g = collections.defaultdict(list)
    for r in rows:
        g[r['seed']].append(r['val'])
    return [sum(v) / len(v) for _, v in sorted(g.items())]


def analyze_study(name, rows, quiet=False):
    """One study, split into comparable cohorts before anything is averaged."""
    cohorts = collections.defaultdict(list)
    for r in rows:
        cohorts[(r.get('eval', 'live-gen'), r.get('batch'),
                 r.get('budget'))].append(r)

    for (ev, batch, budget), crows in sorted(
            cohorts.items(), key=lambda kv: str(kv[0])):
        by_arm = collections.defaultdict(list)
        for r in crows:
            by_arm[r['spec']].append(r)
        tag = (f"eval={ev}  batch={batch}  "
               f"budget={'matched-steps' if budget is None else str(budget)+'s'}")
        print(f"\n{'='*78}\n  study {name}   [{tag}]\n{'='*78}")
        print(f"{'arm':>14} {'best lr':>9} {'val':>9} {'sd':>8} {'n':>3} "
              f"{'steps':>7}  grid")

        best = {}
        for arm, arows in sorted(by_arm.items()):
            by_lr = collections.defaultdict(list)
            for r in arows:
                by_lr[r['lr']].append(r)
            blr = min(by_lr, key=lambda k: sum(x['val'] for x in by_lr[k])
                      / len(by_lr[k]))
            vals = by_seed(by_lr[blr])
            nruns = len(by_lr[blr])
            m, sd = mean_sd(vals)
            grid = sorted(by_lr)
            # A one-point grid is not a boundary, it is the absence of a grid:
            # the optimum is unbracketed on both sides at once, so it gets a
            # louder marker of its own rather than passing clean.
            edge = ('  <-- UNBRACKETED (single-lr grid)' if len(grid) == 1
                    else '  <-- BOUNDARY(low)' if blr == grid[0]
                    else '  <-- BOUNDARY(high)' if blr == grid[-1]
                    else '')
            if nruns > len(vals):
                edge += f'  [{nruns} runs collapsed to {len(vals)} seeds]'
            sts = [x['steps'] for x in by_lr[blr]]
            print(f"{arm:>14} {blr:>9g} {m:>9.4f} {sd:>8.4f} "
                  f"{len(vals):>3d} {sum(sts)//len(sts):>7d}  "
                  f"{[f'{g:g}' for g in grid]}{edge}")
            best[arm] = (blr, vals)

        stepset = set(r['steps'] for r in crows)
        matched_steps = len(stepset) == 1
        if budget is not None:
            throughput_check(crows)
            arm_throughput_check(name, crows)
        if matched_steps and len(by_arm) > 1:
            paired_block(by_arm)
        elif len(by_arm) > 1:
            print(f"\n  (step counts vary: {min(stepset)}-{max(stepset)}; "
                  f"cells are not paired, using unpaired tests)")
            unpaired_block(best)


def throughput_check(crows, tol=0.06):
    """Flag budgeted runs whose step count is anomalously low.

    A wall-clock budget converts machine contention directly into fewer
    optimizer steps and therefore into a worse loss, which is indistinguishable
    from a real effect at the arm level. The trap is broader than it looks: it
    is not only GPU contention. MEASURED during round 01's `accum` sweep, a
    CPU-only float64 linear-algebra script running in another shell starved the
    host side of the training loop and cost one cell ~9% of its steps
    (908 vs ~1000 for its own seed pair) and ~0.012 of loss -- ten times the
    effect the study was trying to resolve.

    Step counts legitimately vary across arms with different per-step costs, so
    the comparison is *within* arm and lr, against that group's own median. A
    single cohort-wide median cannot do this job: a wall-clock budget hands the
    slower arm fewer steps by construction, so it flagged all six ns:5 cells of
    the `cheap` headline as contamination, and it goes quiet in the one case
    that matters most, a whole cohort starved uniformly.

    That last sentence came true. MEASURED 2026-08-09, `accum` at bs=48: the
    sweep ran block-ordered on a machine that got ~20% faster partway through,
    so `mom:0.6` sat at 32.0 st/s and `mom:0.95` at 38.5 -- and *every* cell of
    `mom:0.6` was uniformly slow, so every one of them agreed with its own
    group median and this check said nothing, while the arm as a whole was 20%
    short and posted the worst loss. The blind spot is not only "a whole cohort
    starved uniformly"; it is **any load that is uniform within a group**, and
    block ordering makes arm-length load exactly that. The guard named its own
    failure mode in writing and then fell through it, which is why the second
    layer below is a test and not another paragraph.

    This layer is unchanged by that incident and stays as it is. It is the only
    one that can name a *cell*, and it is still finding true positives that the
    across-arm layer cannot see: `mom:0.95 lr=0.02 seed=0`, 908 steps against
    its group's 1002, is cited in docs/findings-round-02.md and is pinned as a
    regression test in scripts/analyze_selftest.py. Run both layers; they fail
    in opposite directions and neither subsumes the other.
    """
    by_group = collections.defaultdict(list)
    by_spec = collections.defaultdict(list)
    for r in crows:
        by_group[(r['spec'], r['lr'])].append(r)
        by_spec[r['spec']].append(r)
    bad = []
    for (spec, _lr), grows in by_group.items():
        # A group of one says nothing about its own throughput, so fall back to
        # the arm's other lrs: per-step cost is a property of the arm and barely
        # moves with lr. An arm run once anywhere has no reference and is skipped.
        peers = grows if len(grows) > 1 else by_spec[spec]
        if len(peers) < 2:
            continue
        # Upper median (index len//2, not the mean of the middle pair):
        # contamination only removes steps, so a pair has to be judged against
        # its healthy member, or a starved run halves its own threshold and
        # hides itself.
        med = sorted(p['steps'] for p in peers)[len(peers) // 2]
        bad += [(r, med) for r in grows if r['steps'] < med * (1 - tol)]
    if not bad:
        return
    print(f"\n  !! THROUGHPUT(cell): {len(bad)} of {len(crows)} budgeted runs "
          f"are >{tol:.0%} below the median of their own (arm, lr) group.")
    print(f"     Suspect machine contention during the run, not an arm effect. "
          f"Re-run these cells on an idle machine before quoting them.")
    for r, med in sorted(bad, key=lambda x: x[0]['steps']):
        print(f"       {r['spec']:>16} lr={r['lr']:<8g} seed={r.get('seed')} "
              f"steps={r['steps']:<6d} val={r['val']:.4f}  "
              f"({100*(1-r['steps']/med):.0f}% short of {med})  "
              f"{r.get('ts', '')}")


def arm_throughput_check(study, crows, margin=ARM_SPREAD_MARGIN,
                         floor=LOAD_NOISE_FLOOR, exempt=None, quiet=False):
    """Flag a budgeted cohort whose *arms* did not run at the same steps/s.

    The second layer of a two-layer guard; throughput_check() above is the
    first and is not replaced by this. That one compares each run to its own
    (arm, lr) siblings, so it is blind by construction to load that lasts a
    whole arm -- and a block-ordered sweep runs one arm at a time, which is
    exactly the shape machine load has to take to be invisible to it and fatal
    to the result. Its docstring predicted this in writing before it happened.
    MEASURED 2026-08-09, `accum` at bs=48 (kernel-launch-bound, so any CPU load
    on the host costs steps):

        mom:0.6  32.0 st/s   best val 1.0446
        mom:0.7  32.3        1.0351
        mom:0.8  32.6        1.0264
        mom:0.9  33.2        1.0268
        mom:0.95 38.5        1.0138   <-- +20% steps and the best loss
        mom:0.98 39.0        1.0182

    The step change sits *inside* the mom:0.9 arm (lr=0.08: seed 0 at 35.1
    st/s, seed 1 at 37.3, against ~32.5 for the arm's earlier rows), so beta
    cannot be causing it. Momentum does not change the FLOPs of a step; the
    machine got faster partway through the sweep and block ordering handed the
    speedup to the arms that ran last.

    The trigger. Within-cell spread -- same spec, same lr, seeds only -- is
    pure load noise, so it is the natural yardstick. Across every budgeted
    cohort in the ledger that noise is at most LOAD_NOISE_FLOOR = 6.4% and
    typically 2-4%. An isocost study's across-arm spread is drawn from that
    same distribution, so anything materially above it is unexplained:

        flag  <=>  across-arm spread > margin * max(cohort within-cell, 6.4%)

    Calibration, and why the margin is not load-bearing (MEASURED 2026-08-09,
    exemptions disabled so every cohort is scored):

        accum   bs=384 budgeted   4.5% / 6.4% = 0.71x   clean
        compute bs=384 budgeted   7.3% / 6.4% = 1.14x   clean
        accum   bs=48  budgeted  21.1% / 6.4% = 3.28x   FLAGGED

    Any margin in (1.14, 3.28) reproduces all three verdicts. The cohort's own
    within-cell max is used when it exceeds 6.4%, so a cohort that is noisy on
    its own terms cannot flag itself on that noise.

    False positives are the failure mode that matters here, because a guard
    that fires on the studies whose whole point is cost is a guard nobody
    reads. throughput_check() above solves that problem by comparing only
    within (arm, lr); this layer cannot, because comparing across arms *is*
    the job, so it needs an explicit notion of "these arms should cost the
    same". Three ways to express that were available:

      (a) infer it -- decide from the spec string whether the arm can change
          FLOPs. Rejected: `mom:0.9` vs `mom:0.95` is inferable, but `preorth`
          vs `polaronly` vs `ns:3` is not, and an inference that is wrong is
          worse than no check because it is silent either way.
      (b) declare it in the sweep script, next to the arm list. Better placed
          -- the person writing the arms knows -- but the analyzer must work
          on a ledger written months ago by a script that has since changed,
          and the ledger has no field for it. Worth doing later *as well*, as
          a row field; it cannot be done instead.
      (c) declare it here, by exception (chosen). COST_VARYING_STUDIES names
          the studies whose arms differ in cost by design, with a reason each,
          and everything else is assumed isocost and checked.

    (c) is chosen for its default. An opt-*in* isocost list would never produce
    a false positive, and would have caught nothing on 2026-08-09, because
    `accum` would not have been on it -- a guard that is silent until someone
    remembers to enable it is the failure this whole exercise is about. Under
    (c) a new cost-varying study fails loudly once and gets a line here; under
    the alternative a new contaminated study passes silently forever. Loud and
    wrong is recoverable; quiet and wrong is what published the 20% artifact.

    What this does NOT catch, plainly:

      * **Uniform load.** If the machine is equally slow for every arm, the
        across-arm spread is zero and both layers pass. The cohort is simply
        worse than it should be and nothing here can tell. Only an absolute
        expectation (this harness does ~32 st/s at bs=48, ~8 at bs=384) would
        see it, and the ledger records no such baseline.
      * **Load balanced across arms but uniform within cells.** It cancels in
        the arm means (this layer) and matches each cell's own median (the
        other layer). Interleaved execution makes this *more* likely, not less
        -- it is the price of removing the systematic version.
      * **A wrong declaration.** Adding an isocost study to
        COST_VARYING_STUDIES silences it permanently and no test will notice,
        because the entry looks exactly like a correct one. The reason string
        is mandatory for that reason: it is the thing a reviewer can check.
      * **Arms that are isocost in FLOPs but not in kernel launches.** At bs=48
        this harness is launch-bound, so an arm with more elementwise ops per
        step is legitimately slower at equal FLOPs. `nonesterov` is exactly
        that case -- it drops the Nesterov blend -- so `accum`'s isocost
        assumption is exact across its `mom:*` arms (a beta value cannot change
        the op count) and only approximate for `nonesterov`. The observed 21%
        is far too large for that explanation, but a future 3% would not be.
      * **Which arm is contaminated.** This layer says the cohort is not
        interpretable; it does not and cannot say who was robbed.

    When it fires it also prints the rank correlation between per-arm
    throughput and per-arm best val, because that is what decides whether the
    flag threatens the conclusion. At bs=48 above the two orderings are nearly
    identical: the arm that "won" is the arm that got the most steps.

    Returns the computed quantities (or None if the cohort is too thin), so the
    self-test can assert on numbers rather than on printed text.
    """
    exempt = COST_VARYING_STUDIES if exempt is None else exempt
    per_cell = collections.defaultdict(list)
    per_cell_val = collections.defaultdict(list)
    for r in crows:
        wall, steps = r.get('wall'), r.get('steps')
        if not wall or not steps:
            continue
        per_cell[(r['spec'], r['lr'])].append(steps / wall)
        per_cell_val[(r['spec'], r['lr'])].append(r['val'])
    if len(per_cell) < 2:
        return None

    # Cell-weighted, not run-weighted: an arm that happens to carry a denser lr
    # grid must not pull the cohort's throughput toward its own.
    by_arm = collections.defaultdict(list)
    for (spec, _lr), tps in per_cell.items():
        by_arm[spec].append(sum(tps) / len(tps))
    arm_tp = {a: sum(v) / len(v) for a, v in by_arm.items()}
    if len(arm_tp) < 2:
        return None
    # Best val per arm, chosen the same way the table above chooses it.
    arm_val = {}
    for (spec, _lr), vals in per_cell_val.items():
        m = sum(vals) / len(vals)
        if spec not in arm_val or m < arm_val[spec]:
            arm_val[spec] = m

    # Seeds only: a cell with one run has no within-cell spread to contribute.
    within = [rel_spread(v) for v in per_cell.values() if len(v) > 1]
    noise = max(within) if within else 0.0
    used = max(noise, floor)
    across = rel_spread(list(arm_tp.values()))
    ratio = across / used if used else float('inf')
    reason = exempt.get(study)
    flagged = ratio > margin and reason is None
    order = sorted(arm_tp, key=lambda a: arm_tp[a])
    rho = spearman([arm_tp[a] for a in order], [arm_val[a] for a in order])
    out = dict(study=study, arms=order, arm_tp=arm_tp, arm_val=arm_val,
               across=across, within=noise, floor=used, ratio=ratio,
               flagged=flagged, exempt=reason, rho=rho,
               ncells=len(per_cell), nwithin=len(within))
    if quiet:
        return out

    if reason is not None:
        print(f"\n  throughput(arm): across-arm spread {across:.1%} "
              f"(within-cell noise {noise:.1%}) -- NOT CHECKED, `{study}` is "
              f"declared cost-varying:\n     {reason}")
        return out
    if not flagged:
        print(f"\n  throughput(arm): across-arm spread {across:.1%} vs noise "
              f"floor {used:.1%} ({ratio:.2f}x, flags above {margin:.2f}x) "
              f"-- clean.")
        return out

    print(f"\n  !! THROUGHPUT(arm): across-arm steps/s spread {across:.1%} is "
          f"{ratio:.2f}x the within-cell noise floor {used:.1%}.")
    print(f"     `{study}`'s arms are isocost, so this is machine load, not an "
          f"arm effect -- and under a wall-clock budget load IS steps and "
          f"steps ARE loss.")
    print(f"     {'arm':>16} {'st/s':>8} {'vs slowest':>11} {'best val':>10}")
    slow = arm_tp[order[0]]
    for a in order:
        print(f"     {a:>16} {arm_tp[a]:>8.2f} "
              f"{100*(arm_tp[a]/slow-1):>10.1f}% {arm_val[a]:>10.4f}")
    if rho is None:
        print(f"     (fewer than 3 arms: no rank agreement to report)")
    else:
        verdict = ('the ranking under test IS the throughput ranking; treat '
                   'the arm effect as unproven'
                   if rho <= -0.8 else
                   'the faster arms scored worse, so load is not what produces '
                   'the ordering'
                   if rho >= 0.8 else
                   'only partly aligned with the arm ordering')
        print(f"     Spearman(steps/s, best val) = {rho:+.2f} over "
              f"{len(order)} arms.")
        print(f"       -> {verdict}.")
    print(f"     Re-run this cohort on an idle machine, in an interleaved "
          f"order (experiments/sweep_order.py), before quoting it.")
    return out


def lr_heterogeneity(pairs):
    """Per-lr mean differences, and whether pooling them is defensible.

    paired_block divides the spread of every (lr, seed) difference by sqrt(n),
    which treats learning rates as replicates of one quantity. Where the effect
    is ordered in lr -- gain:1 - gain:0 runs from -0.004 at lr=5e-3 to +0.008 at
    lr=4e-2 -- that spread is the signal, and the pooled t reports a real trend
    as a null. Flagged when both hold:

      (a) the per-lr means disagree in sign, or the largest exceeds twice the
          pooled mean, i.e. there is no one common effect being averaged; and
      (b) the between-lr swing is large next to the within-lr scatter (one-way
          F > 4), so it is a trend and not noise around zero. Without (b) any
          true null trips (a), because signs of near-zero means are arbitrary.

    F > 4 is a lenient screen, not a test -- at these df the 5% critical value
    is 6.6-9.6, and a warning is cheaper than a missed trend. With one run per
    lr there is no within-lr scatter to compare against and the swing is taken
    as unexplained.
    """
    per = collections.defaultdict(list)
    for lr, d in pairs:
        per[lr].append(d)
    means = {lr: sum(v) / len(v) for lr, v in per.items()}
    if len(means) < 2:
        return means, False
    pooled = sum(d for _, d in pairs) / len(pairs)
    signs = set((m > 0) - (m < 0) for m in means.values())
    if not (len([s for s in signs if s]) > 1
            or max(abs(m) for m in means.values()) > 2 * abs(pooled)):
        return means, False
    within = sum((d - means[lr]) ** 2 for lr, v in per.items() for d in v)
    if len(pairs) == len(means) or within == 0:
        return means, True
    between = sum(len(v) * (means[lr] - pooled) ** 2 for lr, v in per.items())
    f = (between / (len(means) - 1)) / (within / (len(pairs) - len(means)))
    return means, f > 4


def paired_block(by_arm):
    """Differences within (lr, seed) cells.

    Legitimate only at matched steps, and that is not a formality: the eval
    draw is a deterministic function of the step count, so equal steps means
    literally the same eval batches, and the cell difference cancels the eval
    offset and the seed effect together.
    """
    arms = sorted(by_arm)
    base = arms[0] if 'muon' not in arms else 'muon'
    if 'gain:0' in arms:
        base = 'gain:0'
    ref = cells(by_arm[base])
    print(f"\n  paired vs {base} (same lr, same seed -> same eval draw):")
    print(f"  {'arm':>14} {'mean d':>10} {'se':>9} {'t':>7} {'n':>3}")
    for arm in arms:
        if arm == base:
            continue
        pairs = [(lr, v - ref[(lr, seed)]) for (lr, seed), v
                 in sorted(cells(by_arm[arm]).items()) if (lr, seed) in ref]
        if len(pairs) < 2:
            continue
        ds = [d for _, d in pairs]
        m, sd = mean_sd(ds)
        se = sd / len(ds) ** 0.5
        t = m / se if se else float('nan')
        means, het = lr_heterogeneity(pairs)
        flag = ('  <-- HETEROGENEOUS across lr; pooled t not interpretable'
                if het else '')
        print(f"  {arm:>14} {m:>+10.5f} {se:>9.5f} {t:>7.2f} {len(ds):>3d}"
              f"{flag}")
        if het:
            print('       per-lr mean d: ' + '   '.join(
                f'{lr:g}: {means[lr]:+.5f}' for lr in sorted(means)))


def unpaired_block(best):
    arms = sorted(best)
    base = 'adamw' if 'adamw' in arms else arms[0]
    print(f"\n  unpaired vs {base}, each arm at its own best lr:")
    print(f"  {'arm':>14} {'diff':>10} {'se':>9} {'t':>7} {'df':>6} "
          f"{'perm p':>8}")
    for arm in arms:
        if arm == base:
            continue
        a, b = best[arm][1], best[base][1]
        if len(a) < 2 or len(b) < 2:
            continue
        d, se, t, df = welch(a, b)
        p, ncomb = perm_p(a, b)
        ps = f'{p:.4f}' if p is not None else f'>{ncomb}'
        print(f"  {arm:>14} {d:>+10.5f} {se:>9.5f} {t:>7.2f} {df:>6.1f} "
              f"{ps:>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ledger', default=LEDGER)
    ap.add_argument('--round', default='01')
    ap.add_argument('--study', default=None)
    a = ap.parse_args()

    rows = [r for r in load(a.ledger) if r.get('round') == a.round]
    by_study = collections.defaultdict(list)
    for r in rows:
        by_study[r.get('study', '(none)')].append(r)
    for name, srows in sorted(by_study.items()):
        if a.study and name != a.study:
            continue
        analyze_study(name, srows)
    print(f"\n{len(rows)} rows in round {a.round}.")


if __name__ == '__main__':
    main()
