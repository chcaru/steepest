"""Paired, seed-matched comparison of two treatment arms.

Usage:
    python scripts/paired.py <specA> <lrA> <specB> <lrB> [--study S]
                             [--steps N] [--allow-cross-study]
                             [--exclude-seeds 2,7 --exclude-reason "why"]

Reports the paired difference B - A over the seeds the two arms have IN COMMON,
with a t statistic against the by-n critical value.

Why this exists rather than eyeballing two means:
  * Unequal seed sets make two means incomparable. Only common seeds are used.
  * `spec` and `lr` are the treatment axes and seed is the paired unit.
    Every other recorded configuration field is protected: it must be uniform
    within each arm and exactly equal across arms before repeats are averaged.
    Missing fields and explicit JSON nulls are different configurations.
  * Comparing arms measured in different studies is refused by default; pass
    --allow-cross-study to override only that guard. Recorded configuration
    mismatches have no override.
  * Same-recorded-key repeat spreads are derived from the selected-batch
    ledger and printed as descriptive context. They do not grade or veto the
    paired t-test and do not establish reproducibility.
  * `--exclude-seeds` exists because a cell can be genuinely spoiled -- a
    second GPU job contended for the device during one H43 run, which is
    recorded in docs/h43-contamination-note.md. Dropping seeds is also the
    easiest way in this program to manufacture a result, so it is deliberately
    awkward: it requires `--exclude-reason`, it prints a banner naming the
    dropped seeds and the reason, and the report says it is not the full
    comparison. Run it ALONGSIDE the unrestricted result, never instead of it.
"""
import sys
import os
import pathlib
import statistics

from cells import (
    MISSING,
    RECORDED_CONFIG_FIELDS,
    is_scalar_training_result_row,
    iter_scalar_training_result_rows,
    recorded_value,
)

# Overridable so the guards below can be exercised end to end against a
# synthetic ledger. A guard that has never been seen to FIRE is not a guard,
# and every check in this program that mattered was found by making it fail.
LEDGER = pathlib.Path(
    os.environ.get('STEEPEST_LEDGER',
                   pathlib.Path(__file__).resolve().parents[1]
                   / 'results' / 'ledger.jsonl'))

# Two-sided 0.05 critical values by n (paired, df = n-1). Small-n t values are
# NOT ~2; using 2.0 at n=3 overstates significance badly, which is the bug this
# program hit once already in its TCRIT handling.
# The table used to stop at n=10 and fall back to 1.96, which is the SAME class
# of bug one decade later: at n=11 the true value is 2.228, so 1.96 declares
# separation that is not there. Extended to n=30 and the fallback made
# conservative rather than anti-conservative.
TCRIT = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
         8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179,
         14: 2.160, 15: 2.145, 16: 2.131, 17: 2.120, 18: 2.110, 19: 2.101,
         20: 2.093, 21: 2.086, 22: 2.080, 23: 2.074, 24: 2.069, 25: 2.064,
         26: 2.060, 27: 2.056, 28: 2.052, 29: 2.048, 30: 2.045}
# For n > 30 the t value is within 0.05 of 1.96; use the n=30 value so the test
# can only ever be too strict, never too lax.
TCRIT_LARGE_N = 2.045

SELECTED_BATCH = 48

# Shared cells.py contract minus the treatment axes and paired unit.
PROTECTED_CONFIG_FIELDS = tuple(
    field for field in RECORDED_CONFIG_FIELDS
    if field not in ('spec', 'lr', 'seed'))

# F65's two rows used different `_snorm2` implementations. This is their
# exact complete recorded key plus study; a nearby future repeat must not be
# excluded merely because it shares the treatment, seed, steps and batch.
F65_CODE_CHANGE_KEY = (
    'eqm:m:inst:0:0.5:power:0:0:spec',
    0.003,
    0,
    'gpt-6L-384d-6h-text8-char-seq256-bs48',
    1200,
    48,
    'fixed20240115x120',
    0.003,
    MISSING,
    'rtx5090',
    'round21-ashape',
)


def read_rows():
    """Read validated scalar rows once so every consumer sees one snapshot."""
    return list(iter_scalar_training_result_rows(LEDGER))


def load(spec, lr, study=None, steps=1200, rows=None):
    """All full rows by seed for one arm, optionally pinned to one study.

    Returns `(rows, dropped)`. `dropped` maps a rejected **step budget**
    (a bare int) or a rejected **batch size** (the tuple `('batch', n)`) to
    how many otherwise-matching rows carried it.

    `steps` used to be hardcoded to 1200 here. That was safe while every study
    ran 1200 steps, and it silently made the instrument unable to measure any
    study that does not -- a step-budget check would have found zero rows and
    reported "no common seeds" forever. Worse, the naive fix (delete the
    filter) would pool a 1200-step row with a 4800-step row for the same
    (spec, lr, seed, study), because `harness_label()` encodes model shape and
    batch but NOT step budget.

    The filter therefore stays, and that makes a mixed-budget arm SUBSET
    rather than POOLED -- which is correct, but silent. An operator who ran an
    arm at two budgets would get the default one back with no indication that
    half the rows were discarded. `dropped` exists so the caller can say so
    out loud; the guard test asserts it does.

    **The `batch != 48` filter had exactly the same defect and was missed
    when the above was written** (recorded in F116). It is correct to drop
    those rows -- `bs384` is a different harness -- but it was silent, so any
    `bs384` comparison reported "no common seeds" instead of "I discarded
    your rows". It now records into `dropped` under a tuple key, which cannot
    collide with a step budget because those are bare ints.
    """
    if rows is None:
        rows = read_rows()
    else:
        # A caller-supplied snapshot is an ingestion boundary too. Classify
        # the whole snapshot before applying even the first arm filter, so an
        # unmatched malformed row cannot disappear behind `spec != want`.
        scalar_rows = []
        for index, row in enumerate(rows):
            if is_scalar_training_result_row(
                    row, where=f'rows[{index}]'):
                scalar_rows.append(row)
        rows = scalar_rows
    out = {}
    dropped = {}
    for r in rows:
        if r.get('spec') != spec or r.get('val') is None:
            continue
        if r.get('lr') != lr:
            continue
        batch = recorded_value(r, 'batch')
        if batch != SELECTED_BATCH:
            k = ('batch', batch)
            dropped[k] = dropped.get(k, 0) + 1
            continue
        if study is not None and recorded_value(r, 'study') != study:
            continue
        row_steps = recorded_value(r, 'steps')
        if row_steps != steps:
            k = row_steps
            dropped[k] = dropped.get(k, 0) + 1
            continue
        seed = recorded_value(r, 'seed')
        # Keep every replicate so same-seed repeats are visible, not silently
        # overwritten. Full rows are retained because compatibility must be
        # proved before any replicate values are averaged.
        out.setdefault(seed, []).append(r)
    return out, dropped


def arm_rows(arm):
    """Yield every selected row in an arm without collapsing repeats."""
    for repeats in arm.values():
        yield from repeats


def arm_field_values(arm, field):
    """Distinct presence-aware values of one recorded field."""
    values = []
    for row in arm_rows(arm):
        value = recorded_value(row, field)
        if value not in values:
            values.append(value)
    return values


def protected_config_mismatch(a, b):
    """First field that mixes within an arm or differs across arms."""
    for field in PROTECTED_CONFIG_FIELDS:
        values_a = arm_field_values(a, field)
        values_b = arm_field_values(b, field)
        if (len(values_a) != 1 or len(values_b) != 1
                or values_a != values_b):
            return field, values_a, values_b
    return None


def recorded_config_key(row):
    """Complete presence-aware key shared with cells.py, including seed."""
    return tuple(
        recorded_value(row, field)
        for field in RECORDED_CONFIG_FIELDS
    )


def _is_f65_code_change(rows):
    """Whether a tier-1 repeat cell is F65's frozen code-change pair."""
    row = rows[0]
    key = recorded_config_key(row) + (recorded_value(row, 'study'),)
    return key == F65_CODE_CHANGE_KEY


def _repeat_cells(rows, batch, within_study):
    """Repeated complete-key cells, optionally including study in the key."""
    cells = {}
    for row in rows:
        if recorded_value(row, 'batch') != batch:
            continue
        seed = recorded_value(row, 'seed')
        val = recorded_value(row, 'val')
        if seed is MISSING or seed is None:
            continue
        if val is MISSING or val is None:
            continue
        key = recorded_config_key(row)
        if within_study:
            key += (recorded_value(row, 'study'),)
        cells.setdefault(key, []).append(row)
    return {key: cell for key, cell in cells.items() if len(cell) > 1}


def _spread_stats(cells):
    """Pooled single-run and paired-difference SD over repeat cells."""
    residual_ss = 0.0
    df = 0
    for cell in cells.values():
        values = [float(row['val']) for row in cell]
        mean = statistics.fmean(values)
        residual_ss += sum((value - mean) ** 2 for value in values)
        df += len(values) - 1
    single = (residual_ss / df) ** 0.5 if df else None
    return {
        'cells': len(cells),
        'single': single,
        'paired': single * 2 ** 0.5 if single is not None else None,
    }


def derive_repeat_spreads(rows, batch=SELECTED_BATCH):
    """Tier-1 and tier-2 descriptive spreads for one selected batch."""
    tier1 = {
        key: cell
        for key, cell in _repeat_cells(
            rows, batch, within_study=True).items()
        if not _is_f65_code_change(cell)
    }
    tier2 = {
        key: cell
        for key, cell in _repeat_cells(
            rows, batch, within_study=False).items()
        if len({
            recorded_value(row, 'study')
            for row in cell
        }) > 1
    }
    return {
        'tier1': _spread_stats(tier1),
        'tier2': _spread_stats(tier2),
    }


def report_repeat_spreads(rows, batch, mean):
    """Print descriptive ledger context without grading the t-test."""
    spread = derive_repeat_spreads(rows, batch)
    tier1 = spread['tier1']
    tier2 = spread['tier2']

    print('\n--- Descriptive repeat-spread context '
          '(not a decision input) ---')
    print('  Complete presence-aware recorded key from scripts/cells.py;')
    print(f'  selected batch={batch}.')
    print('  TIER 1 same-recorded-key repeat spread within study')
    print('    (provenance-limited; named F65 code-change pair excluded):')
    if tier1['single'] is None:
        print('    unavailable: no qualifying repeat cells')
    else:
        print(f'    {tier1["cells"]} cells; single-run pooled sd '
              f'{tier1["single"]:.8f};')
        print(f'    paired-difference sd {tier1["paired"]:.8f}')
    print('  TIER 2 program-history spread across studies')
    print('    (not pure harness noise or pure temporal drift):')
    if tier2['single'] is None:
        print('    unavailable: no qualifying repeat cells')
    else:
        print(f'    {tier2["cells"]} cells; single-run pooled sd '
              f'{tier2["single"]:.16f};')
        print(f'    paired-difference sd {tier2["paired"]:.16f}')

    if tier1['paired']:
        print(f'  |mean| / tier 1 paired spread = '
              f'{abs(mean) / tier1["paired"]:.1f}x (descriptive only)')
    if tier2['paired']:
        print(f'  |mean| / tier 2 paired spread = '
              f'{abs(mean) / tier2["paired"]:.1f}x (descriptive only)')
    print('  The paired t-test above is primary. These magnitudes are')
    print('  context, not a veto or a claim of reproducibility.')


def main():
    argv = sys.argv[1:]
    # `--study X` must be consumed here, or its value falls through into the
    # positional list and the run is silently NOT pinned to a study. That is
    # the exact confound this script exists to prevent.
    study = None
    steps = 1200
    excl_raw = None
    excl_reason = None
    rest = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith('--study='):
            study = a.split('=', 1)[1]
        elif a == '--study':
            if i + 1 >= len(argv):
                print('--study requires a value')
                raise SystemExit(2)
            study = argv[i + 1]
            i += 1
        elif a.startswith('--steps='):
            steps = int(a.split('=', 1)[1])
        elif a == '--steps':
            if i + 1 >= len(argv):
                print('--steps requires a value')
                raise SystemExit(2)
            steps = int(argv[i + 1])
            i += 1
        elif a.startswith('--exclude-seeds='):
            excl_raw = a.split('=', 1)[1]
        elif a == '--exclude-seeds':
            if i + 1 >= len(argv):
                print('--exclude-seeds requires a comma-separated seed list')
                raise SystemExit(2)
            excl_raw = argv[i + 1]
            i += 1
        elif a.startswith('--exclude-reason='):
            excl_reason = a.split('=', 1)[1]
        elif a == '--exclude-reason':
            if i + 1 >= len(argv):
                print('--exclude-reason requires a value')
                raise SystemExit(2)
            excl_reason = argv[i + 1]
            i += 1
        else:
            rest.append(a)
        i += 1
    args = [a for a in rest if not a.startswith('--')]
    flags = [a for a in rest if a.startswith('--')]
    if len(args) < 4:
        print(__doc__)
        raise SystemExit(2)
    if len(args) > 4:
        print(f'Unexpected extra positional arguments: {args[4:]}')
        raise SystemExit(2)
    specA, lrA, specB, lrB = args[0], float(args[1]), args[2], float(args[3])
    if excl_raw is not None and not excl_reason:
        # Dropping seeds is the single easiest way to manufacture a result in
        # this program, so it is available but never anonymous. Requiring the
        # reason at the call site puts it in the shell history, the log and the
        # report together, where it can be argued with.
        print('*** --exclude-seeds requires --exclude-reason "<why>".\n'
              '*** Dropping seeds after seeing the data is how a null '
              'becomes a\n'
              '*** finding. The reason is recorded in the report so the '
              'choice\n'
              '*** is attributable. Pre-register it if you can.')
        raise SystemExit(2)
    excluded = set()
    if excl_raw:
        try:
            excluded = {int(x) for x in excl_raw.split(',') if x.strip() != ''}
        except ValueError:
            print(f'--exclude-seeds: not a seed list: {excl_raw!r}')
            raise SystemExit(2)

    unknown = [f for f in flags if f != '--allow-cross-study']
    if unknown:
        print(f'Unknown flag(s): {unknown}')
        raise SystemExit(2)
    allow_cross = '--allow-cross-study' in flags

    rows = read_rows()
    (A, drop_a) = load(specA, lrA, study, steps, rows)
    (B, drop_b) = load(specB, lrB, study, steps, rows)
    if drop_a or drop_b:
        print(f'*** NOTE: steps={steps}, batch={SELECTED_BATCH} selected. '
              f'Rows DISCARDED at other budgets/batches: A={drop_a or "{}"} '
              f'B={drop_b or "{}"}.')
        print('*** A key of the form (\'batch\', N) means rows at batch N '
              'were discarded;\n*** a bare integer key is a step budget.')
        print('*** The comparison below uses ONLY the selected budget. '
              'That is correct,\n*** but it is not what an operator who ran '
              'two budgets necessarily\n*** expects, so it is stated rather '
              'than left to be '
              'inferred from an unexpected n.')
    common = sorted(set(A) & set(B))
    if excluded:
        hit = sorted(excluded & set(common))
        missed = sorted(excluded - set(common))
        common = [s for s in common if s not in excluded]
        print('\n' + '*' * 70)
        print(f'*** SEED SUBSET IN USE -- excluded seed(s): {hit or "none"}')
        if missed:
            print(f'*** (requested but not present as common seeds: {missed})')
        print(f'*** reason: {excl_reason}')
        print('*** This is NOT the full paired comparison. Report it '
              'alongside the\n*** unrestricted result, never instead of it.')
        print('*' * 70)
        if not common:
            print('Every common seed was excluded; nothing left to compare.')
            raise SystemExit(1)
    if not common:
        print(f'No common seeds between {specA}@{lrA} and {specB}@{lrB}'
              + (f' within study={study}' if study else '')
              + f' at steps={steps}')
        raise SystemExit(1)

    mismatch = protected_config_mismatch(A, B)
    if mismatch is not None:
        field, values_a, values_b = mismatch
        print(f'\n*** PROTECTED CONFIG MISMATCH: {field}')
        print(f'*** A values: {values_a!r}')
        print(f'*** B values: {values_b!r}')
        print('*** The field must be uniform within each arm and exactly')
        print('*** equal across arms. MISSING (absent) differs from None')
        print('*** (JSON null).')
        print('*** Refusing. --allow-cross-study changes only the study')
        print('*** guard; it cannot override recorded-configuration')
        print('*** incompatibility.')
        raise SystemExit(1)

    studies_a = set(arm_field_values(A, 'study'))
    studies_b = set(arm_field_values(B, 'study'))
    # A clean comparison has exactly one identical study in both arms. The old
    # test was `not (studies_a & studies_b)`, which fired only for disjoint
    # sets. An arm pooling three studies therefore passed when one overlapped,
    # and its per-seed values were averaged across studies.
    cross = not (len(studies_a) == 1 and studies_a == studies_b)
    # Round-00 rows carry study=None, so sort on the string form.
    fmt = lambda ss: sorted(str(s) for s in ss)

    print(f'A = {specA} @ {lrA}   studies: {fmt(studies_a)}')
    print(f'B = {specB} @ {lrB}   studies: {fmt(studies_b)}')
    if cross:
        if len(studies_a) > 1 or len(studies_b) > 1:
            why = ('an ARM SPANS MULTIPLE STUDIES, so its per-seed value '
                   'is an average\n*** across studies')
        else:
            why = 'A and B share no study'
        msg = (f'*** CROSS-STUDY COMPARISON: {why}. The recorded key does '
               'not bind\n*** code SHA or the full software and machine '
               'environment, so this margin\n*** is confounded by '
               'unrecorded program history.')
        if not allow_cross:
            print('\n' + msg)
            print('*** Refusing. Re-measure one arm in the other\'s study, or '
                  'pass --allow-cross-study, or pin with --study=<name>.')
            raise SystemExit(1)
        print('\n' + msg + '\n*** Proceeding only because '
              '--allow-cross-study was passed.')

    print(f'\n{"seed":>5} {"A":>8} {"B":>8} {"B-A":>9}')
    diffs = []
    for s in common:
        # If a seed was run more than once, average the replicates and say so.
        va = statistics.fmean(float(row['val']) for row in A[s])
        vb = statistics.fmean(float(row['val']) for row in B[s])
        mark = ''
        if len(A[s]) > 1 or len(B[s]) > 1:
            mark = f'   (reps A={len(A[s])} B={len(B[s])}, averaged)'
        d = vb - va
        diffs.append(d)
        print(f'{s:>5} {va:>8.4f} {vb:>8.4f} {d:>+9.4f}{mark}')

    n = len(diffs)
    mean = statistics.fmean(diffs)
    print(f'\nn = {n} common seeds')
    print(f'mean(B-A) = {mean:+.4f}   (negative = B better)')
    if n < 2:
        print('n = 1: no dispersion, no test. This cannot carry a claim.')
        return
    sd = statistics.stdev(diffs)
    sem = sd / n ** 0.5
    # Zero paired variance does not supply an estimated standard error.
    # Treat the t statistic as undefined, not infinite: identical arms must
    # never become "separated" through division by zero.
    t = mean / sem if sem else float('nan')
    tc = TCRIT.get(n, TCRIT_LARGE_N)
    print(f'sd = {sd:.4f}   sem = {sem:.4f}   t = {t:+.2f}   '
          f't_crit(n={n}) = {tc}')
    sep = abs(t) > tc
    print(f'verdict: {"SEPARATED" if sep else "NOT separated"} at 0.05 '
          f'two-sided')
    if not sem:
        print('paired sd is exactly zero: t is undefined, not infinite.')

    report_repeat_spreads(rows, SELECTED_BATCH, mean)


if __name__ == '__main__':
    main()
