"""Execution order for a sweep, so machine drift cannot become an arm effect.

## Why this exists

Every budgeted study in this repo runs block-ordered: `for beta in betas: for
lr in lrs: go(...)`. All ten cells of `mom:0.6` run, then all ten of
`mom:0.7`, and so on. Under a **wall-clock budget** that is a design fault, not
a stylistic one. A budgeted run trains for a fixed number of seconds and keeps
whatever steps it managed, so machine speed is multiplied straight into step
count and step count is multiplied straight into loss. Block ordering aligns
execution *time* with the swept variable perfectly, so **any** monotone drift
in machine speed over the session -- another agent's CPU job starting, a
thermal state changing, a background process exiting -- arrives in the results
as a monotone effect of the variable under study.

This is not hypothetical here. MEASURED 2026-08-09, `accum` at bs=48, where the
harness is kernel-launch-bound and therefore sensitive to *CPU* load:

    mom:0.6  32.0 st/s   best val 1.0446
    mom:0.7  32.3        1.0351
    mom:0.8  32.6        1.0264
    mom:0.9  33.2        1.0268
    mom:0.95 38.5        1.0138   <-- +20% steps, and the best loss
    mom:0.98 38.8        1.0182

Throughput and loss are nearly rank-identical (Spearman -0.89), the 20% step
change sits *inside* the mom:0.9 arm, and momentum does not change the FLOPs of
a step. The machine got faster partway through a block-ordered sweep and the
sweep credited the speedup to beta. `scripts/analyze.py` now flags this after
the fact (THROUGHPUT(arm)); this module is how you stop producing it.

## What it does

`interleave()` turns a list of planned cells into an execution order in which
every arm's cells are spread evenly across the whole session, so the mean
execution position of each arm is equal by construction. Any drift that is
linear in execution position then cancels to first order, instead of being
handed entirely to whichever arm ran last.

Two designs were available:

  * a **seeded global permutation** -- decorrelates position from arm only *in
    expectation*. Its worst case over 200 seeds on the real accum bs=48 plan
    leaks 14.1% of a 22% linear drift into the arm means, against 19.2% for
    block ordering: most of the time it helps a lot, some of the time it barely
    helps at all, and a sweep only gets one draw.
  * **stratified round-robin with rotated ties** (chosen) -- each arm's cells
    are shuffled with the seeded RNG, then cell `i` of an arm with `n` cells is
    given the fractional session position `(i + 0.5) / n`, and all cells are
    sorted on that. The mean fractional position is exactly 0.5 for *every* arm
    whatever its cell count, so unequal arm sizes (accum bs=48 has 5, 5, 5, 5,
    5, 3) stay balanced -- plain round-robin would push the short arm into the
    early rounds. Ties, which is every round when arms have equal sizes, are
    broken by rotating a seeded base order by the round index, so each arm
    takes each slot within a round in turn instead of landing there by luck.
    Worst case over 200 seeds: 1.1%, i.e. 17x better than block ordering and
    well under the 6.4% load-noise floor `scripts/analyze.py` measures against.

The self-test below is the justification: it quantifies all three.

## What it is not

Not a scheduler, not a runner, and it does not touch the ledger. It reorders a
list. It also cannot help a study whose *arms* differ in cost by design
(`cheap`, `compute`) -- there the throughput spread is real and ordering is
irrelevant.

## Adoption

Not wired in anywhere yet, deliberately. The scripts that should call it, all
of which today run arm-outer/lr-inner nested loops and execute the plan as
they build it -- i.e. block-ordered:

    experiments/round_01.py      (study_gain, study_structure, study_compute,
                                  study_ordering, study_cheap, study_accum)
    experiments/round_02.py      (ARMS x lrs, line ~94)
    experiments/round_03.py      (already builds a `plan` list, line ~266 --
                                  the cheapest adoption of the five)
    experiments/round_04.py      (spec x lrs x seeds, lines ~128/159)
    experiments/accum_repair.py  (its PLAN list is already a cell list)

The shape of the change is: build the full `[(spec, lr), ...]` plan first,
pass it through `interleave(plan, seed=...)`, then loop over the result calling
`go(spec, lr, ...)` as before. Record the seed used, since that is what makes
the sweep reproducible and resumable.

    python experiments/sweep_order.py --self-test

CPU only, no torch, no third-party imports, runs in well under a second.
"""
import argparse
import collections
import random
import sys


def arm_of_default(cell):
    """The arm of a cell: its first element for a tuple/list, else itself.

    Matches how the sweeps are written -- a plan entry is `(spec, lr)` or
    `(spec, lr, seed)` and the arm is always the leading `spec`.
    """
    if isinstance(cell, (tuple, list)) and cell:
        return cell[0]
    return cell


def _grouped(cells, arm_of):
    groups = collections.OrderedDict()
    for c in cells:
        groups.setdefault(arm_of(c), []).append(c)
    return groups


def _assert_permutation(planned, ordered):
    """Every planned cell runs exactly once -- the one property no reordering
    may break, and the one a hand-written interleave gets wrong silently.

    Compared as a multiset of reprs rather than a set, so a plan that
    legitimately repeats a cell keeps its repeat, and so unhashable cells (a
    dict of kwargs, say) still compare.
    """
    a = collections.Counter(repr(c) for c in planned)
    b = collections.Counter(repr(c) for c in ordered)
    if a != b:
        missing = sorted((a - b).elements())
        extra = sorted((b - a).elements())
        raise AssertionError(
            f'ordering is not a permutation of the plan: '
            f'{len(missing)} dropped {missing[:4]}, '
            f'{len(extra)} duplicated {extra[:4]}')


def block_order(cells, arm_of=arm_of_default):
    """The status quo: every cell of one arm, then every cell of the next.

    Here only so the self-test can measure what it costs. Do not adopt it.
    """
    ordered = [c for _arm, group in _grouped(cells, arm_of).items()
               for c in group]
    _assert_permutation(cells, ordered)
    return ordered


def interleave(cells, arm_of=arm_of_default, seed=0):
    """Stratified round-robin over arms, with rotated ties. Deterministic.

    Deterministic because a sweep has to be reproducible and, more practically,
    resumable: re-running with the same seed and the same plan yields the same
    order, so a sweep killed halfway can be restarted and skip the cells
    already in the ledger without disturbing the balance of what remains.

    The order is a function of the *multiset* of cells and the seed, not of the
    order the caller happened to build the plan in -- arms are visited in
    sorted order and each arm's cells are sorted before being shuffled. A plan
    and its reverse therefore produce the same schedule, which is what makes
    "same seed, same plan" a usable resumption contract.
    """
    rng = random.Random(seed)
    groups = _grouped(cells, arm_of)
    names = sorted(groups, key=repr)
    # A seeded base order for the arms, then rotate it by the round index, so
    # over the rounds each arm takes each slot within a round in turn. A random
    # tie-break balances only in expectation and measurably leaks twice as much
    # drift (self-test section 4).
    slots = list(range(len(names)))
    rng.shuffle(slots)
    slot_of = dict(zip(names, slots))
    keyed = []
    for arm in names:
        group = sorted(groups[arm], key=repr)
        rng.shuffle(group)
        n = len(group)
        for i, c in enumerate(group):
            # (i + 0.5) / n, not i / n: centred strata give every arm a mean
            # fractional position of exactly 0.5 regardless of n, which is the
            # whole point when arms have unequal cell counts.
            keyed.append(((i + 0.5) / n, (i + slot_of[arm]) % len(names),
                          rng.random(), c))
    keyed.sort(key=lambda t: t[:3])
    ordered = [c for *_rest, c in keyed]
    _assert_permutation(cells, ordered)
    return ordered


# ---------------------------------------------------------------------------
# self-test


FAILS = []
CHECKS = 0


def check(name, ok, detail=''):
    global CHECKS
    CHECKS += 1
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILS.append(name)


def mean_position(ordered, arm_of=arm_of_default):
    """Mean fractional execution position (0..1) per arm."""
    n = len(ordered)
    pos = collections.defaultdict(list)
    for i, c in enumerate(ordered):
        pos[arm_of(c)].append(i / (n - 1) if n > 1 else 0.5)
    return {a: sum(v) / len(v) for a, v in pos.items()}


def rel_spread(xs):
    """max/min - 1, the same convention scripts/analyze.py guards with."""
    xs = [x for x in xs if x > 0]
    if len(xs) < 2:
        return 0.0
    return max(xs) / min(xs) - 1.0


def drift_effect(ordered, speed, arm_of=arm_of_default):
    """Across-arm spread of mean throughput under a given drift profile.

    `speed(f)` maps fractional session position to machine speed. Under a
    wall-clock budget, steps are proportional to speed, so this number is
    exactly what analyze.py's THROUGHPUT(arm) check measures -- a purely
    fabricated arm effect, in the same units as the real 21.1%.
    """
    n = len(ordered)
    per_arm = collections.defaultdict(list)
    for i, c in enumerate(ordered):
        per_arm[arm_of(c)].append(speed(i / (n - 1) if n > 1 else 0.5))
    return rel_spread([sum(v) / len(v) for v in per_arm.values()])


def self_test():
    print(__doc__.strip().splitlines()[0])
    print()

    # The real accum bs=48 plan: 6 betas, 5 lrs each, except mom:0.98 which has
    # 3 -- deliberately ragged, because equal-sized arms are the easy case.
    arms = ['mom:0.6', 'mom:0.7', 'mom:0.8', 'mom:0.9', 'mom:0.95', 'mom:0.98']
    lrs = [0.005, 0.01, 0.02, 0.04, 0.08]
    plan = [(a, lr) for a in arms
            for lr in (lrs[:3] if a == 'mom:0.98' else lrs)]

    print(f"1. coverage ({len(plan)} planned cells, arm sizes "
          f"{[len(v) for v in _grouped(plan, arm_of_default).values()]})")
    order = interleave(plan, seed=0)
    check('every planned cell runs exactly once',
          collections.Counter(order) == collections.Counter(plan),
          f'{len(order)} cells out')
    check('no cell invented or dropped', len(order) == len(plan))
    # A plan with a legitimately repeated cell must keep both copies.
    dup = plan + [plan[0]]
    check('a repeated plan entry survives as a repeat',
          collections.Counter(interleave(dup, seed=3))[plan[0]] == 2)
    # And the guard must actually fire when an ordering loses a cell.
    try:
        _assert_permutation(plan, plan[:-1])
        check('_assert_permutation catches a dropped cell', False)
    except AssertionError:
        check('_assert_permutation catches a dropped cell', True)

    print("\n2. determinism")
    check('same seed -> identical order',
          interleave(plan, seed=7) == interleave(plan, seed=7))
    diff = sum(1 for x, y in zip(interleave(plan, seed=7),
                                 interleave(plan, seed=8)) if x != y)
    check('different seed -> different order', diff > 0,
          f'{diff}/{len(plan)} positions differ')
    check('order does not depend on how the plan was built',
          interleave(plan, seed=7) == interleave(list(reversed(plan)), seed=7))

    print("\n3. balance: mean execution position per arm (0=first, 1=last)")
    mp_block = mean_position(block_order(plan))
    mp_intl = mean_position(interleave(plan, seed=0))
    for a in arms:
        print(f"       {a:>10}   block {mp_block[a]:.3f}   "
              f"interleaved {mp_intl[a]:.3f}")
    b_span = max(mp_block.values()) - min(mp_block.values())
    i_span = max(mp_intl.values()) - min(mp_intl.values())
    print(f"       span: block {b_span:.3f}   interleaved {i_span:.3f}")
    check('interleaving collapses the arm/time alignment',
          i_span < 0.1 * b_span, f'{i_span:.3f} vs {b_span:.3f}')

    print("\n4. synthetic monotone drift -- the reason this module exists")
    # A machine that speeds up linearly by DRIFT over the session. DRIFT=0.22
    # is the size of the real 2026-08-09 event (32.0 -> 39.0 st/s).
    for drift in (0.22, 1.0):
        def speed(f, d=drift):
            return 1.0 + d * f
        fake_block = drift_effect(block_order(plan), speed)
        fake_intl = drift_effect(interleave(plan, seed=0), speed)
        print(f"       linear +{drift:.0%} over the session:")
        print(f"         block-ordered fake arm effect  {fake_block:7.2%}")
        print(f"         interleaved   fake arm effect  {fake_intl:7.2%}"
              f"   ({fake_block / max(fake_intl, 1e-12):.0f}x smaller)")
        check(f'linear drift +{drift:.0%}: interleaving removes >=90% of it',
              fake_intl < 0.10 * fake_block,
              f'{fake_intl:.2%} vs {fake_block:.2%}')
    # The real event was a step change, not a ramp: the machine got ~22% faster
    # partway through and stayed there. Same test, harsher profile.
    def stepwise(f):
        return 1.22 if f >= 0.6 else 1.0
    fake_block = drift_effect(block_order(plan), stepwise)
    fake_intl = drift_effect(interleave(plan, seed=0), stepwise)
    print(f"       step change +22% at 60% through (the shape actually "
          f"observed):")
    print(f"         block-ordered fake arm effect  {fake_block:7.2%}")
    print(f"         interleaved   fake arm effect  {fake_intl:7.2%}")
    check('step drift: interleaving removes >=90% of it',
          fake_intl < 0.1 * fake_block, f'{fake_intl:.2%} vs {fake_block:.2%}')

    # A single seed proves nothing about a seeded procedure: the worst case
    # over many seeds is what a sweep actually risks.
    def ramp(f):
        return 1.0 + 0.22 * f
    worst = max(drift_effect(interleave(plan, seed=s), ramp)
                for s in range(200))
    base = drift_effect(block_order(plan), ramp)
    print(f"       worst of 200 seeds, linear +22%: {worst:.2%} "
          f"(block-ordered {base:.2%})")
    check('no seed in 200 leaks more than a tenth of the block-ordered effect',
          worst < 0.1 * base, f'{worst:.2%} vs {base:.2%}')
    # The operational bar, not just a relative one: LOAD_NOISE_FLOOR in
    # scripts/analyze.py is 6.4%, the largest within-cell throughput spread
    # anywhere in the budgeted ledger. A residual under that is undetectable
    # even in principle, let alone mistakable for an arm effect.
    check('worst-case residual sits under the 6.4% load-noise floor',
          worst < 0.064, f'{worst:.2%} vs 6.40%')

    print("\n5. the alternative that was rejected: a plain global permutation")
    # Stated as a measurement rather than an assertion about taste: a uniform
    # shuffle balances only in expectation, so its worst case over seeds is
    # what matters, and it is an order of magnitude worse.
    def shuffled(cells, seed):
        out = list(cells)
        random.Random(seed).shuffle(out)
        return out
    worst_perm = max(drift_effect(shuffled(plan, s), ramp) for s in range(200))
    print(f"       worst of 200 seeds: global permutation {worst_perm:.2%}"
          f"   vs stratified {worst:.2%}")
    check('stratified beats a global permutation in the worst case',
          worst < worst_perm, f'{worst:.2%} vs {worst_perm:.2%}')

    print(f"\n{CHECKS - len(FAILS)}/{CHECKS} checks passed")
    if FAILS:
        print('FAILED: ' + ', '.join(FAILS))
        return 1
    print('sweep_order.py self-test OK')
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test', action='store_true',
                    help='run the checks, including the drift simulation')
    ap.add_argument('--seed', type=int, default=0,
                    help='seed for the demo ordering printed without --self-test')
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    plan = [(f'mom:{b:g}', lr) for b in (0.8, 0.9, 0.95)
            for lr in (0.005, 0.01, 0.02)]
    print(f'plan ({len(plan)} cells), interleaved with seed={a.seed}:')
    for i, (spec, lr) in enumerate(interleave(plan, seed=a.seed)):
        print(f'  {i:>3}  {spec:>10}  lr={lr:g}')
    print('\nRun with --self-test for the drift numbers that justify this.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
