"""Self-test for scripts/analyze.py.

`analyze.py` is the arbiter of every quantitative claim in this repo: if it is
wrong, every finding built on it is wrong in the same direction and nothing
downstream would notice. Until now it had no test.

This imports the *shipped* functions -- not copies -- and checks them five ways:

  1. against closed forms, on inputs whose answer is known by construction;
  2. against the real ledger, reproducing a number the tool prints today;
  3. as a *negative* control, asserting that the study filter actually matters,
     so that anyone who "simplifies" the grouping in analyze_study() breaks a
     test instead of silently changing every result in the repo;
  4. on the across-arm throughput guard, from synthetic ledger rows whose
     answer is known, plus the real cohorts it was calibrated on;
  5. on both throughput layers at once, pinning a case each one catches and
     the other provably misses.

Section 3 is the point. The bug it guards against was found by committing it:
re-deriving the muon vs gain:0 null from the ledger without filtering on
`study` turned +0.00002 (t = 0.02) into +0.00089 (t = 1.92) -- a pure null
promoted to a marginal effect purely by pooling runs from different studies.

Section 4 guards a bug that also happened: round 01's `accum` sweep at bs=48
ran block-ordered on a machine that got ~20% faster partway through, and under
a wall-clock budget that handed the last arms ~20% more steps and the best
loss. Both halves are tested -- that the guard fires on those numbers, and
that it stays silent on the two studies whose arms are *meant* to differ in
cost.

CPU only, no torch, runs in well under a second. Exits non-zero on any failure.

    python scripts/analyze_selftest.py
"""
import collections
import contextlib
import io
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402  -- the shipped module, deliberately

FAILS = []
CHECKS = 0


def check(name, got, want, tol=1e-9):
    global CHECKS
    CHECKS += 1
    # Booleans compare identically, not numerically: `False == 0` would make
    # `check(..., 0.0, False)` pass for a computed spread of zero, which is the
    # one answer a broken spread computation is most likely to return.
    ok = (got is want) if isinstance(want, bool) else abs(got - want) <= tol
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}: got {got!r} want {want!r}")
    if not ok:
        FAILS.append(name)


print(__doc__.strip().splitlines()[0])
print()

# ---------------------------------------------------------------------------
print("1. closed forms")
# mean_sd uses the n-1 denominator. For [1,2,3,4]: mean 2.5, var 5/3.
m, sd = analyze.mean_sd([1.0, 2.0, 3.0, 4.0])
check("mean_sd mean", m, 2.5)
check("mean_sd sd (n-1)", sd, math.sqrt(5.0 / 3.0))
# A constant vector has zero spread under any denominator.
m, sd = analyze.mean_sd([7.0] * 5)
check("mean_sd constant sd", sd, 0.0)

# welch on two identical samples must give exactly zero difference.
d, se, t, df = analyze.welch([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
check("welch identical -> diff 0", d, 0.0)
# ...and on a pure shift, the difference is the shift and the se is unchanged.
d, se2, t, df = analyze.welch([4.0, 5.0, 6.0], [1.0, 2.0, 3.0])
check("welch shift -> diff = shift", d, 3.0)
check("welch shift -> se unchanged", se2, math.sqrt(2 * (1.0 / 3.0)))

# perm_p: with complete separation the only splits at least as extreme are the
# observed one and its mirror, so p = 2/C(n,k).
p, ncomb = analyze.perm_p([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
check("perm_p combos C(6,3)", ncomb, 20)
check("perm_p complete separation = 2/20", p, 0.1)
# Identical samples: every split ties the observed difference of 0, so p = 1.
p, _ = analyze.perm_p([1.0, 2.0], [1.0, 2.0])
check("perm_p identical = 1.0", p, 1.0)
# perm_p floors at 2/C(n,k): a 2v2 comparison cannot go below 1/3.
p, ncomb = analyze.perm_p([100.0, 101.0], [1.0, 2.0])
check("perm_p 2v2 floor C(4,2)", ncomb, 6)
check("perm_p 2v2 floor = 2/6", p, 1.0 / 3.0)

# cells() collapses replicate (lr, seed) runs by mean, rather than keeping the
# last -- the bug its docstring records.
rows = [
    {'lr': 0.01, 'seed': 0, 'val': 1.0},
    {'lr': 0.01, 'seed': 0, 'val': 3.0},   # replicate of the same cell
    {'lr': 0.01, 'seed': 1, 'val': 5.0},
]
c = analyze.cells(rows)
check("cells collapses to 2 cells", len(c), 2)
check("cells averages replicates (not last)", c[(0.01, 0)], 2.0)

# by_seed() collapses on seed alone, so the two lrs above merge under seed 0.
vals = analyze.by_seed(rows)
check("by_seed -> one value per seed", len(vals), 2)

# ---------------------------------------------------------------------------
print("\n2. reproduce a number analyze.py prints today")
# study 'gain', muon vs gain:0, paired on (lr, seed). Documented in
# docs/findings-round-01.md and README.md as +0.00002, se 0.00092, t 0.02.
DOC_MEAN, DOC_SE, DOC_T, DOC_N = 0.00002, 0.00092, 0.02, 8


def paired(ledger_rows, arm, base, **filters):
    sel = [r for r in ledger_rows
           if all(r.get(k) == v for k, v in filters.items())
           and r['spec'] in (arm, base)]
    g = collections.defaultdict(list)
    for r in sel:
        g[(r['spec'], r['lr'], r['seed'])].append(r['val'])
    coll = {k: sum(v) / len(v) for k, v in g.items()}
    keys = sorted({(lr, sd) for (_s, lr, sd) in coll})
    d = [coll[(arm, lr, sd)] - coll[(base, lr, sd)] for lr, sd in keys
         if (arm, lr, sd) in coll and (base, lr, sd) in coll]
    mu, sd_ = analyze.mean_sd(d)
    se = sd_ / len(d) ** 0.5
    return mu, se, mu / se, len(d)


led = analyze.load()
mu, se, t, n = paired(led, 'muon', 'gain:0', round='01', study='gain')
check("gain study n pairs", n, DOC_N)
check("gain study mean d", round(mu, 5), DOC_MEAN, tol=1e-9)
check("gain study se", round(se, 5), DOC_SE, tol=1e-9)
check("gain study t", round(t, 2), DOC_T, tol=1e-9)

# ---------------------------------------------------------------------------
print("\n3. negative control: the study filter must change the answer")
# Round 01 ran `muon` in several studies, so its rows collide on (lr, seed)
# with rows from other studies. Dropping the filter must NOT reproduce the
# documented null -- if it does, the cohort split has stopped doing anything
# and every paired statistic in the repo is suspect.
mu_bad, se_bad, t_bad, n_bad = paired(led, 'muon', 'gain:0', round='01')
print(f"       unfiltered: mean {mu_bad:+.5f}  se {se_bad:.5f}  "
      f"t {t_bad:+.2f}  n {n_bad}")
print(f"       filtered:   mean {mu:+.5f}  se {se:.5f}  t {t:+.2f}  n {n}")
CHECKS += 1
if abs(t_bad) > 1.0 and abs(t) < 0.5:
    print("  [ok ] pooling across studies inflates t, as recorded in AGENTS.md")
else:
    print(f"  [FAIL] expected unfiltered |t| > 1 and filtered |t| < 0.5; "
          f"got {t_bad:+.2f} and {t:+.2f}")
    FAILS.append("study-filter negative control")

# The mechanism, stated so a future reader can confirm it cheaply: more than
# one study contributes `muon` rows at the same (lr, seed).
studies = collections.Counter(
    r.get('study') for r in led if r.get('round') == '01' and r['spec'] == 'muon')
print(f"       round-01 muon rows by study: {dict(studies)}")
CHECKS += 1
if len(studies) > 1:
    print("  [ok ] muon appears in more than one round-01 study")
else:
    print("  [FAIL] expected muon in >1 study; the control above proves nothing")
    FAILS.append("muon multi-study precondition")

# ---------------------------------------------------------------------------
print("\n4. across-arm throughput guard")
# 4a. closed forms for the two primitives it is built on.
check("rel_spread max/min - 1", analyze.rel_spread([8.0, 10.0]), 0.25)
check("rel_spread of a constant vector", analyze.rel_spread([5.0] * 4), 0.0)
check("rel_spread of one value is not a spread",
      analyze.rel_spread([5.0]), 0.0)
# Perfect disagreement in rank: rho = -1. Perfect agreement: +1.
check("spearman anti-aligned", analyze.spearman([1, 2, 3], [3, 2, 1]), -1.0)
check("spearman aligned", analyze.spearman([1, 2, 3], [10, 20, 30]), 1.0)
# The bs=48 accum ranks: throughput ascending vs best val, d^2 sum = 66 over
# n = 6, so rho = 1 - 6*66/(6*35) = -0.885714...
check("spearman on the accum bs=48 ranks",
      analyze.spearman([1, 2, 3, 4, 5, 6], [6, 5, 3, 4, 1, 2]),
      1 - 6 * 66 / (6 * 35.0))
check("spearman undefined below n=3",
      analyze.spearman([1.0, 2.0], [2.0, 1.0]) is None, True)


def synth(study, arms, lrs=(0.005, 0.01, 0.02), seeds=(0, 1), wall=120.0,
          cell_jitter=0.0, batch=48, budget=120.0):
    """Synthetic budgeted rows with throughput and best val chosen by hand.

    `arms` is {spec: (steps_per_second, best_val)}. Every cell of an arm gets
    the same throughput, so the cohort's across-arm spread is exactly the
    spread of the given rates; the second seed of each cell is scaled by
    (1 + cell_jitter), so the within-cell spread is exactly `cell_jitter` and
    the noise floor can be moved independently of the arm effect. val rises
    with lr so that the best val is the given one, at the lowest lr.

    steps are truncated to whole steps, as a real run's are, which is why the
    realised across-arm spread differs from the requested rates in the third
    decimal.
    """
    rows = []
    for spec, (tp, val) in arms.items():
        for j, lr in enumerate(lrs):
            for k, sd in enumerate(seeds):
                f = (1.0 + cell_jitter) if k % 2 else 1.0
                rows.append(dict(round='99', study=study, spec=spec, lr=lr,
                                 seed=sd, wall=wall, steps=int(tp * wall * f),
                                 val=val + 0.01 * j, batch=batch,
                                 budget=budget, eval='fixed20240115x120'))
    return rows


# 4b. a clean isocost study: the real accum bs=384 rates, which are NOT
# launch-bound and whose across-arm spread is inside the noise floor.
CLEAN = {'mom:0.8': (8.03, 1.0230), 'mom:0.9': (8.20, 1.0246),
         'mom:0.95': (8.35, 1.0251), 'nonesterov': (8.39, 1.0264),
         'mom:0.98': (8.40, 1.0503)}
clean = analyze.arm_throughput_check(
    'accum', synth('accum', CLEAN, cell_jitter=0.02), quiet=True)
print(f"       clean:        across {clean['across']:.1%}  "
      f"floor {clean['floor']:.1%}  ratio {clean['ratio']:.2f}x")
check("clean isocost study is not flagged", clean['flagged'], False)
check("clean across-arm spread = 8.40/8.03 - 1", clean['across'],
      8.40 / 8.03 - 1, tol=2e-3)

# 4c. the contaminated cohort: round 01 `accum` at bs=48, verbatim. Throughput
# rises 21% across the sweep, momentum does not change the FLOPs of a step,
# and the arm that got the most steps posted the best loss.
DIRTY = {'mom:0.6': (32.05, 1.0446), 'mom:0.7': (32.26, 1.0351),
         'mom:0.8': (32.62, 1.0264), 'mom:0.9': (33.20, 1.0268),
         'mom:0.95': (38.51, 1.0138), 'mom:0.98': (38.81, 1.0182)}
dirty = analyze.arm_throughput_check(
    'accum', synth('accum', DIRTY, cell_jitter=0.02), quiet=True)
print(f"       contaminated: across {dirty['across']:.1%}  "
      f"floor {dirty['floor']:.1%}  ratio {dirty['ratio']:.2f}x  "
      f"rho {dirty['rho']:+.3f}")
check("contaminated study is flagged", dirty['flagged'], True)
check("contaminated across-arm spread = 38.81/32.05 - 1", dirty['across'],
      38.81 / 32.05 - 1, tol=2e-3)
# The number that says the flag threatens the conclusion rather than being a
# curiosity: throughput and best val are nearly rank-identical.
check("throughput and val are nearly rank-identical", dirty['rho'],
      1 - 6 * 66 / (6 * 35.0), tol=1e-9)

# 4d. a study that varies step cost by design must NOT flag. Same rows, two
# names: `cheap` is declared cost-varying, `cheapish` is not. If the exemption
# stops working, the second half of this pair is unaffected and the first
# fails -- which is the only way to tell "we exempted it" from "the numbers
# happened not to trip it".
CHEAP = {'ns:8': (31.20, 1.1800), 'ns:5': (39.34, 1.1518),
         'ns:3': (47.91, 1.1455), 'ns:2': (53.68, 1.1724),
         'ns:1': (61.63, 1.1979), 'adamw': (86.17, 1.1186)}
cheap = analyze.arm_throughput_check(
    'cheap', synth('cheap', CHEAP, cell_jitter=0.02), quiet=True)
undeclared = analyze.arm_throughput_check(
    'cheapish', synth('cheapish', CHEAP, cell_jitter=0.02), quiet=True)
print(f"       cost-varying: across {cheap['across']:.1%}  "
      f"declared `cheap` -> flagged {cheap['flagged']}; "
      f"same rows as `cheapish` -> flagged {undeclared['flagged']}")
check("by-design cost variation is not flagged", cheap['flagged'], False)
check("...and the exemption is what suppresses it, not the numbers",
      undeclared['flagged'], True)
check("cost-varying spread is genuinely huge", cheap['across'] > 1.5, True)

# 4e. the noise floor is load-bearing in both directions. Identical arm rates;
# only the within-cell (seed-to-seed) spread differs. A cohort that is noisy on
# its own terms must not flag itself on that noise.
WOBBLE = {'a': (30.0, 1.10), 'b': (31.5, 1.09), 'c': (33.6, 1.08)}
tight = analyze.arm_throughput_check(
    'w', synth('w', WOBBLE, cell_jitter=0.01), quiet=True)
noisy = analyze.arm_throughput_check(
    'w', synth('w', WOBBLE, cell_jitter=0.14), quiet=True)
print(f"       same arms, tight cells: floor {tight['floor']:.1%} "
      f"ratio {tight['ratio']:.2f}x -> {tight['flagged']}; "
      f"noisy cells: floor {noisy['floor']:.1%} "
      f"ratio {noisy['ratio']:.2f}x -> {noisy['flagged']}")
check("12% across-arm over quiet cells flags", tight['flagged'], True)
check("...and the same 12% over 14% cells does not", noisy['flagged'], False)

# 4f. the margin is not load-bearing: every value in a wide band reproduces
# both verdicts, so the guard is not a tuned threshold.
band = [m for m in (1.2, 1.5, 2.0, 3.0)
        if analyze.arm_throughput_check(
            'accum', synth('accum', DIRTY, cell_jitter=0.02),
            margin=m, quiet=True)['flagged']
        and not analyze.arm_throughput_check(
            'accum', synth('accum', CLEAN, cell_jitter=0.02),
            margin=m, quiet=True)['flagged']]
print(f"       margins reproducing both verdicts: {band}")
check("verdicts survive every margin in 1.2-3.0", band == [1.2, 1.5, 2.0, 3.0],
      True)

# 4g. the acceptance test, on the real ledger rather than on synthetic rows:
# accum's launch-bound bs=48 cohort must flag and its bs=384 cohort must not.
# Asserted as verdicts, not as ratios, because the ledger is appended to.
real = {}
for r in led:
    if r.get('round') == '01' and r.get('budget') is not None:
        real.setdefault((r.get('study'), r.get('batch'),
                         r.get('eval', 'live-gen')), []).append(r)
for key, want in ((('accum', 48, 'fixed20240115x120'), True),
                  (('accum', 384, 'fixed20240115x120'), False),
                  (('cheap', 48, 'live-gen'), False),
                  (('compute', 48, 'live-gen'), False),
                  (('compute', 384, 'fixed20240115x120'), False)):
    got = analyze.arm_throughput_check(key[0], real[key], quiet=True)
    print(f"       real {str(key):<44} across {got['across']:>6.1%} "
          f"floor {got['floor']:>5.1%} ratio {got['ratio']:>5.2f}x"
          f"{'  [exempt]' if got['exempt'] else ''}")
    check(f"real ledger: {key[0]} bs={key[1]} ({key[2]}) flagged",
          got['flagged'], want)

# ---------------------------------------------------------------------------
print("\n5. the two throughput layers are complementary, and neither is enough")
# `docs/findings-round-02.md` closes with "a known hole needs a test, not a
# docstring" -- throughput_check() had named its own blind spot in prose and
# fell through it anyway. So both directions are pinned here: each layer is
# shown catching a case the other provably misses. throughput_check() prints
# and returns nothing, so it is exercised through its output, which also pins
# the format the writeups quote.


def captured(fn, *args, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args, **kw)
    return buf.getvalue()


def n_short(out):
    return len([l for l in out.splitlines() if '% short of' in l])


# 5a. A single starved cell inside one arm: the cell layer names it, the arm
# layer cannot see it because one run in six barely moves an arm mean. This is
# the real bs=384 cohort, and `mom:0.95 lr=0.02 seed=0` at 908 steps against
# its group's 1002 is the true positive cited in docs/findings-round-02.md.
# If an edit to either layer silences it, that is a regression, not a cleanup.
cell_out = captured(analyze.throughput_check,
                    real[('accum', 384, 'fixed20240115x120')])
arm_384 = analyze.arm_throughput_check(
    'accum', real[('accum', 384, 'fixed20240115x120')], quiet=True)
print(f"       real bs=384: cell layer flags {n_short(cell_out)} run(s); "
      f"arm layer ratio {arm_384['ratio']:.2f}x -> {arm_384['flagged']}")
check("cell layer still flags the known mom:0.95 lr=0.02 seed=0 / 908 cell",
      any('mom:0.95' in l and '908' in l for l in cell_out.splitlines()), True)
check("...and the arm layer alone would have missed it",
      arm_384['flagged'], False)

# 5b. The documented blind spot, made concrete. Every cell of every arm is
# internally uniform (seeds differ by 2%, well inside tol=0.06), so every run
# agrees with its own group median and the cell layer is silent -- while the
# arms differ by 21%. These are the round-01 accum bs=48 rates from section 4c.
blind = synth('accum', DIRTY, cell_jitter=0.02)
blind_out = captured(analyze.throughput_check, blind)
blind_arm = analyze.arm_throughput_check('accum', blind, quiet=True)
print(f"       uniform-within-arm load: cell layer flags "
      f"{n_short(blind_out)} run(s); arm layer ratio "
      f"{blind_arm['ratio']:.2f}x -> {blind_arm['flagged']}")
check("cell layer is silent when load is uniform within each cell",
      n_short(blind_out), 0)
check("...and the arm layer is what catches it", blind_arm['flagged'], True)

# 5c. The false positive the cell layer was designed to avoid must stay
# avoided: `cheap`'s arms differ 176% in cost, and comparing within (arm, lr)
# is what keeps all six ns:5 cells from being called contamination.
cheap_out = captured(analyze.throughput_check, synth('cheap', CHEAP))
check("cell layer does not flag a cost-varying study wholesale",
      n_short(cheap_out), 0)

# ---------------------------------------------------------------------------
print(f"\n{CHECKS - len(FAILS)}/{CHECKS} checks passed")
if FAILS:
    print("FAILED: " + ", ".join(FAILS))
    sys.exit(1)
print("analyze.py self-test OK")
