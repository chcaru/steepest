"""Machine-readable pre-registration records, plus a checker.

Standard library only. Reads prereg/*.json and results/*_grade.txt. Writes
nothing, ever.

WHY THIS FILE EXISTS
--------------------
Section 7 item 5 of docs/research-program.md, quoted here so a reader does not
have to look it up:

    "Two stages in a row shipped a defective prediction: H56's P5 asks a
    per-layer question the stage never measures with no threshold fixed in
    advance, and H57's P3 was ambiguous between a sign test and a threshold
    test. Both were caught only at grading time. Every future prediction must
    name its statistic, its threshold, and its seed set, and a script must
    confirm the stage actually measures that quantity before the GPU starts.
    This is the same discipline `side_pin.py` applied to wiring, applied to
    the predictions themselves."

`side_pin.py` catches a wiring defect (does the spec string reach the
optimizer with the side it names?) before the GPU runs. This file catches a
pre-registration defect (does the prediction fix a bar the grader can decide
against, on a statistic the stage actually produces?) before the GPU runs.

Both known defects are SILENT at the pre-registration stage -- H56 P5 read as
plausible prose that named an interesting quantity, and H57 P3 read as
plausible prose that carried both a directional clause and a threshold clause
without picking one. Neither would have failed a pyflakes pass, a smoke test,
or a wiring pin. They fail EXACTLY when the grader tries to write a verdict,
which is 13 hours too late. This file is the strictest fair bar that can be
raised BEFORE the GPU is spent.

DEFECT 1 -- H56 P5, unmeasurable quantity with no threshold
-----------------------------------------------------------
As sealed, P5 asks whether `RC - max(R, C)` exceeds "what either single side
gives up on its own layers". That is a PER-LAYER quantity, and the H56 stage
records ONE end-of-run val per (arm, seed) with no per-matrix decomposition
in the ledger. No numeric threshold was fixed in advance either. At grading
time h56_grade.py prints:

    "P5  NOT GRADED   RC - best single side = -0.00330
     As sealed, P5 asks whether this gap exceeds 'what either single side
     gives up on its own layers' -- a PER-LAYER quantity this stage never
     measures, with no threshold fixed in advance."

That verdict is honest, and it is what a caught defect looks like at the
wrong end of the process.

DEFECT 2 -- H57 P3, sign clause and threshold clause in one prediction
----------------------------------------------------------------------
As sealed, P3 reads: "monotone-or-flat -- rot:0.527 does not beat rot:0.43 by
more than the noise floor". Two tests: "monotone-or-flat" is a SIGN clause on
sign(val(rot:0.527) - val(rot:0.43)); "does not beat by more than the noise
floor" is a THRESHOLD clause with bar 0.0011. They can grade differently and
the wording did not pick one. At grading time h57_grade.py prints:

    "P3  INCONCLUSIVE  NOT DEFENSIBLE -- the CI straddles the bar
     ... point estimate -> REFUTED (0.00144 > 0.0011)
     but 0.0011 lies INSIDE that CI, so this data cannot tell CONFIRMED from
     REFUTED."

Grading it as a pure sign test would give REFUTED (rot:0.527 clearly beats
rot:0.43). Grading it as a pure threshold test gives INCONCLUSIVE. The two
verdicts disagree, and the pre-registration cannot pick one after the data.

RECORD FORMAT -- JSON files in prereg/, one per stage
-----------------------------------------------------
The alternative was a Python dict registry inside prereg.py. JSON in
prereg/hNN.json wins on three counts:

  1. A pre-registration for stage N is readable IN ISOLATION -- one file, no
     scrolling past other stages' records to see the one under review. This
     is what pre-registration wants of its own artifacts.
  2. The FILE ITSELF is discipline. `prereg/hNN.json` missing is proof there
     is no pre-registration for stage N; a checker cannot approve what does
     not exist. A dict registry can be silently under-populated.
  3. It matches the existing per-stage-file pattern: h56_grade.py,
     h57_grade.py, h56_grade_tests.py, h57_grade_tests.py -- one file per
     stage, committed with the stage.

The trust model is the same as h56_grade.py: the record is committed to git
BEFORE the GPU starts, and the seal is the commit. This file is not a
tamper-proof store; it is a machine-checkable one.

SCHEMA -- top-level fields
--------------------------
  stage         -- e.g. "H56"; used to locate the grader output and its
                   record
  study         -- e.g. "round33-h56"; identifies the ledger rows this stage
                   produces
  harness       -- e.g. "gpt-6L-384d-6h-text8-char-seq256-bs48"; F84 lives
                   here, and every prediction reads its rows through this
                   harness
  seed_set      -- the stage's seed roster; each prediction may name a
                   subset
  arms          -- {name: spec} the stage runs
  measurables   -- named quantities the stage/grader can compute from its
                   own outputs. A prediction whose `statistic` is not in
                   this list is DEFECTIVE, because the stage cannot decide
                   it. The list is authored by hand and reviewed at
                   pre-registration time
  predictions   -- ordered list; each is a record with the fields below

SCHEMA -- per-prediction fields
-------------------------------
  id            -- "P1", "P2", ... in the order the grader prints them
  text          -- one-line prose description; NOT parsed for meaning
  statistic     -- named quantity, must appear in stage.measurables
  measured_by   -- one line saying HOW the stage/grader produces the
                   statistic; not parsed
  seed_set      -- explicit seed roster for this prediction (subset of the
                   stage's, but repeated here so a defect never rests on
                   inheritance)
  threshold     -- ONE of:
                     - a numeric bar (int or float),
                     - "sign" for a pure directional test (no bar),
                     - "none" -- pre-registration failed to fix a bar or a
                       sign (DEFECTIVE),
                     - "ambiguous" -- pre-registration named BOTH a
                       numeric bar and a sign test in one prediction
                       (DEFECTIVE)
  direction     -- ONE of {"greater", "less", "two_sided", "equivalence"};
                   spells out sign so a sign test is unambiguous

DEFECT CODES
------------
Every code below fires as a HARD failure of `--check`. There is no soft
warning: at the pre-registration stage every defect is caught by a human
review, or it is not caught at all.

  MISSING_THRESHOLD           -- the `threshold` field is absent
  THRESHOLD_NONE              -- threshold is the string "none"
  THRESHOLD_AMBIGUOUS         -- threshold is the string "ambiguous"
                                 (declares both a sign and a bar)
  THRESHOLD_INVALID           -- threshold is a string other than "sign",
                                 "none", "ambiguous"
  STATISTIC_NOT_MEASURED      -- prediction.statistic is not in
                                 stage.measurables
  STATISTIC_MISSING           -- prediction has no `statistic` field
  SEEDS_MISSING               -- prediction.seed_set is absent or empty
  DIRECTION_MISSING           -- prediction has no `direction` field
  DIRECTION_INVALID           -- direction is not one of the four values

The two known failures reproduce:
  - H56 P5 fires THRESHOLD_NONE and STATISTIC_NOT_MEASURED.
  - H57 P3 fires THRESHOLD_AMBIGUOUS.

GRADER CROSS-CHECK
------------------
A grader that silently drops a prediction is F86's shape: a verdict block
that reads as complete but is not. The correspondence check confirms:

  - Every registered prediction id appears exactly once in the grader's
    `=== verdict ===` block.
  - Every id in the verdict block corresponds to a registered prediction.
  - No id appears more than once.

This is a STRUCTURAL check on ids, not on verdict strings. The verdict
"NOT GRADED" is a legal verdict at the correspondence level; it is the
`--check` pass that flags P5 as defective at the pre-registration level.

CLI
---
  python scripts/prereg.py --check                    -- check every record
  python scripts/prereg.py --check prereg/h56.json    -- check one
  python scripts/prereg.py --grader h56 results/h56_grade.txt
                                                      -- correspondence
  python scripts/prereg.py --grader-all               -- correspondence
                                                         for every stage
                                                         with both files
"""
import json
import os
import re
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREREG_DIR = os.path.join(ROOT, 'prereg')
RESULTS_DIR = os.path.join(ROOT, 'results')

# Legal string values of `threshold`. Anything else (except a number) is
# STRUCTURALLY malformed and grades THRESHOLD_INVALID. The two DEFECTIVE
# markers are explicit strings, not None, because absent-vs-defective must
# stay distinguishable at every layer: MISSING_THRESHOLD fires on absence,
# THRESHOLD_NONE fires on an explicit "no bar was fixed" seal.
LEGAL_THRESHOLD_STRINGS = {'sign', 'none', 'ambiguous'}

# Direction spells out sign so a sign test is UNAMBIGUOUS: "less" means the
# statistic is expected below the bar (or below zero for a sign test),
# "greater" above, "two_sided" either, "equivalence" |stat| < bound. The
# checker does not use `direction` to interpret the data; it exists so that
# a sign test has a sign, and so that the grader cross-check can be
# extended without re-authoring the records.
LEGAL_DIRECTIONS = {'greater', 'less', 'two_sided', 'equivalence'}


def load_record(path):
    """Load one pre-registration record. Raises ValueError on parse failure.

    JSON is used rather than a Python literal so a broken record fails to
    LOAD, at a specific line/column, rather than importing something with a
    silent `syntax` field that happens to lex.
    """
    with open(path, encoding='utf-8') as fh:
        try:
            return json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f'{path}: {exc}') from exc


def load_all_records(prereg_dir=PREREG_DIR):
    """{stage: (path, record)} for every prereg/*.json.

    Returns an EMPTY dict if the directory does not exist. That is not a
    silent pass: `--check` prints an explicit note and exits nonzero.
    """
    out = {}
    if not os.path.isdir(prereg_dir):
        return out
    for name in sorted(os.listdir(prereg_dir)):
        if not name.endswith('.json'):
            continue
        path = os.path.join(prereg_dir, name)
        rec = load_record(path)
        out[rec.get('stage', name[:-5])] = (path, rec)
    return out


def check_record(rec):
    """Return list of (pred_id, code, message) defects. Empty means clean.

    The check does not stop at the first defect: a prediction may have MORE
    than one, and reporting only the first would hide the rest until the
    first was repaired. H56 P5 has TWO independent defects (no threshold
    AND unmeasured statistic), and both are informative -- fixing one does
    not fix the other, and a report that shows only one would let the
    other survive.
    """
    defects = []
    measurables = set(rec.get('measurables', []))
    stage_seeds = rec.get('seed_set', [])
    preds = rec.get('predictions', [])
    if not preds:
        defects.append(('_', 'NO_PREDICTIONS',
                        'record has no predictions at all'))
        return defects
    seen_ids = set()
    for p in preds:
        pid = p.get('id', '?')
        if pid in seen_ids:
            defects.append((pid, 'DUPLICATE_ID',
                            f'prediction id {pid!r} appears more than once'))
        seen_ids.add(pid)

        # Threshold: the single most common defect and the one item 5 of
        # the queue names first. Missing, none, and ambiguous are three
        # different failures and are named separately so a repair knows
        # what to fix.
        if 'threshold' not in p:
            defects.append((pid, 'MISSING_THRESHOLD',
                            'prediction has no `threshold` field'))
        else:
            t = p['threshold']
            if isinstance(t, str):
                if t == 'none':
                    defects.append((pid, 'THRESHOLD_NONE',
                                    'threshold is "none" -- no bar or '
                                    'sign was fixed in advance'))
                elif t == 'ambiguous':
                    defects.append((pid, 'THRESHOLD_AMBIGUOUS',
                                    'threshold is "ambiguous" -- '
                                    'pre-registration declared BOTH a '
                                    'sign and a numeric bar'))
                elif t != 'sign':
                    defects.append((pid, 'THRESHOLD_INVALID',
                                    f'threshold string {t!r} is not one '
                                    f'of {sorted(LEGAL_THRESHOLD_STRINGS)} '
                                    f'or a number'))
            elif not isinstance(t, (int, float)) or isinstance(t, bool):
                defects.append((pid, 'THRESHOLD_INVALID',
                                f'threshold {t!r} is neither a number nor '
                                f'a legal string'))

        # Statistic: the point of `measurables` is that this list is
        # AUTHORED at pre-registration time, so a prediction whose
        # `statistic` is not on it names a quantity the stage cannot
        # produce. H56 P5 falls here.
        if 'statistic' not in p:
            defects.append((pid, 'STATISTIC_MISSING',
                            'prediction has no `statistic` field'))
        elif p['statistic'] not in measurables:
            defects.append((pid, 'STATISTIC_NOT_MEASURED',
                            f'statistic {p["statistic"]!r} is not in the '
                            f'stage\'s measurables list -- the stage does '
                            f'not produce this quantity'))

        # Seed set: seeds are authored PER PREDICTION and not inherited,
        # because F67 taught the program that comparing over different
        # seed sets is exactly the mistake nobody notices. A prediction
        # whose seeds are inherited by silence has no explicit seed set.
        seeds = p.get('seed_set')
        if not seeds:
            defects.append((pid, 'SEEDS_MISSING',
                            'prediction seed_set is missing or empty'))
        elif stage_seeds and not set(seeds).issubset(set(stage_seeds)):
            extra = sorted(set(seeds) - set(stage_seeds))
            defects.append((pid, 'SEEDS_OUT_OF_RANGE',
                            f'seeds {extra} not in stage seed_set'))

        # Direction: named explicitly rather than inferred, because a
        # sign test whose direction is a guess after the data is F116 in
        # miniature.
        if 'direction' not in p:
            defects.append((pid, 'DIRECTION_MISSING',
                            'prediction has no `direction` field'))
        elif p['direction'] not in LEGAL_DIRECTIONS:
            defects.append((pid, 'DIRECTION_INVALID',
                            f'direction {p["direction"]!r} not in '
                            f'{sorted(LEGAL_DIRECTIONS)}'))
    return defects


def format_defects(stage, defects):
    """Human-readable, one line per defect, `[stage] Pid CODE: message`.

    Kept out of check_record() so tests can consume the raw structure and
    the CLI can print it. Same information, one representation authored by
    the caller.
    """
    lines = []
    for pid, code, msg in defects:
        lines.append(f'  [{stage}] {pid} {code}: {msg}')
    return '\n'.join(lines)


# =============================================================================
# Grader cross-check
# =============================================================================

# Matches the verdict header the two shipped graders use. Deliberately loose
# on whitespace, deliberately tight on the literal "verdict" word: any
# grader that writes a different heading has diverged from the pattern and
# should either be aligned or explicitly opted out here.
VERDICT_HEADER_RE = re.compile(r'^\s*={2,}\s*verdict\s*={2,}\s*$', re.M)

# Matches one verdict line inside the block, e.g. "    P1  CONFIRMED" or
# "    P5  NOT GRADED (see above)". The id is the group; the verdict text
# is not, because the correspondence check is on IDs, not on strings.
#
# The shipped graders (h56_grade.py, h57_grade.py) use `Pnn` followed by
# TWO OR MORE spaces before the verdict word: "P1  CONFIRMED". Continuation
# prose in the same block reads "P3 is NOT DEFENSIBLE..." -- one space,
# lowercase second word. Requiring two-plus spaces AND an uppercase first
# character in the verdict rejects that prose without a keyword whitelist
# (which would rot the moment a new verdict word appeared).
VERDICT_LINE_RE = re.compile(r'^\s*(P\d+)\s{2,}([A-Z]\S*.*)$')


def parse_verdicts(text):
    """Return {pid: verdict_text} extracted from a grader output.

    Reads the block after `=== verdict ===`. Raises ValueError if that
    block does not exist -- a grader whose output has no verdict section
    is a grader that has not decided anything, which is exactly the state
    the correspondence check exists to catch.
    """
    m = VERDICT_HEADER_RE.search(text)
    if not m:
        raise ValueError('no `=== verdict ===` block found')
    tail = text[m.end():]
    out = {}
    dup = []
    for line in tail.splitlines():
        if not line.strip():
            # A blank line ends the verdict block. Trailing prose after
            # the block (like h56's "BOTH SIDES CARRY DISTINCT GAIN...")
            # is NOT parsed as a verdict, because it is not one.
            if out:
                break
            continue
        vm = VERDICT_LINE_RE.match(line)
        if not vm:
            if out:
                break
            continue
        pid = vm.group(1)
        if pid in out:
            dup.append(pid)
        else:
            out[pid] = vm.group(2).strip()
    if dup:
        raise ValueError(f'duplicate verdict ids in block: {sorted(dup)}')
    return out


def check_grader_output(rec, text):
    """1:1 correspondence between predictions and verdicts.

    Returns dict with keys `ok`, `missing_from_grader`, `extra_in_grader`
    and `verdicts`. Missing means a registered prediction has no verdict
    line (silent ungrade). Extra means the grader printed a verdict for an
    id the record does not carry (invented verdict). Either is a hard
    correspondence failure.
    """
    verdicts = parse_verdicts(text)
    pred_ids = [p.get('id') for p in rec.get('predictions', [])]
    missing = [i for i in pred_ids if i not in verdicts]
    extra = [i for i in sorted(verdicts) if i not in pred_ids]
    return {
        'ok': not missing and not extra,
        'missing_from_grader': missing,
        'extra_in_grader': extra,
        'verdicts': verdicts,
    }


# =============================================================================
# CLI
# =============================================================================


def _cli_check(paths):
    """--check [path ...]. Return process exit code.

    With no paths: check every record in prereg/. With one or more paths:
    check exactly those. A defect in any record makes the whole run fail
    with exit 1; a defect in one record does NOT stop the others from
    being checked -- an incomplete report is the shape defect this whole
    file exists to prevent.
    """
    if paths:
        records = {}
        for p in paths:
            rec = load_record(p)
            records[rec.get('stage', os.path.basename(p))] = (p, rec)
    else:
        records = load_all_records()
    if not records:
        print('prereg.py --check: no records to check (prereg/ empty or '
              'missing)')
        return 1
    any_defect = False
    for stage in sorted(records):
        path, rec = records[stage]
        defects = check_record(rec)
        if defects:
            any_defect = True
            print(f'[{stage}] DEFECTIVE ({len(defects)} defect'
                  f'{"" if len(defects) == 1 else "s"}) -- {path}')
            print(format_defects(stage, defects))
        else:
            npred = len(rec.get('predictions', []))
            print(f'[{stage}] clean ({npred} prediction'
                  f'{"" if npred == 1 else "s"}) -- {path}')
    return 1 if any_defect else 0


def _cli_grader(stage, grader_path):
    """--grader <stage> <path>. Return process exit code."""
    records = load_all_records()
    key = stage if stage in records else stage.upper()
    if key not in records:
        print(f'prereg.py --grader: no record for stage {stage!r}')
        return 1
    _, rec = records[key]
    with open(grader_path, encoding='utf-8') as fh:
        text = fh.read()
    result = check_grader_output(rec, text)
    print(f'[{key}] grader = {grader_path}')
    print(f'  verdicts found ({len(result["verdicts"])}): '
          f'{sorted(result["verdicts"])}')
    if result['missing_from_grader']:
        print(f'  MISSING from grader: {result["missing_from_grader"]}')
    if result['extra_in_grader']:
        print(f'  EXTRA in grader: {result["extra_in_grader"]}')
    print(f'  correspondence: {"OK" if result["ok"] else "FAIL"}')
    return 0 if result['ok'] else 1


def _cli_grader_all():
    """--grader-all. Cross-check every stage with both files present.

    A stage that has a prereg but no committed grader output is NOT
    flagged here -- it may still be running. A stage that has a grader
    output but no prereg IS flagged, because that is a graded stage with
    no pre-registration.
    """
    records = load_all_records()
    grader_files = {}
    if os.path.isdir(RESULTS_DIR):
        for name in sorted(os.listdir(RESULTS_DIR)):
            m = re.match(r'^h(\d+)_grade\.txt$', name)
            if m:
                grader_files[f'H{int(m.group(1))}'] = os.path.join(
                    RESULTS_DIR, name)
    stages = sorted(set(records) | set(grader_files))
    if not stages:
        print('prereg.py --grader-all: no stages found')
        return 1
    any_fail = False
    for stage in stages:
        if stage not in records:
            print(f'[{stage}] NO PREREG but grader output exists at '
                  f'{grader_files[stage]}')
            any_fail = True
            continue
        if stage not in grader_files:
            print(f'[{stage}] prereg present, no grader output yet '
                  f'(stage not run or output not committed)')
            continue
        rc = _cli_grader(stage, grader_files[stage])
        if rc:
            any_fail = True
    return 1 if any_fail else 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__.split('CLI\n---\n', 1)[-1])
        return 0
    if argv[0] == '--check':
        return _cli_check(argv[1:])
    if argv[0] == '--grader':
        if len(argv) != 3:
            print('usage: prereg.py --grader <stage> <path>')
            return 2
        return _cli_grader(argv[1], argv[2])
    if argv[0] == '--grader-all':
        return _cli_grader_all()
    print(f'prereg.py: unknown option {argv[0]!r}')
    return 2


if __name__ == '__main__':
    sys.exit(main())
