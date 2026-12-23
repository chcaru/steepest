"""Cells of the ledger: keyed selection, and seed-matched comparison.

Standard library only. Reads results/ledger.jsonl. Writes nothing, ever.

WHY THIS FILE EXISTS
--------------------
F115 closed with an obligation, quoted from docs/research-program.md:

    "The general fix would be a shared cell comparator that refuses unequal
    seed sets, and it is not written."

This is that comparator, together with the cell key that has to go with it.
Both defects guarded here are SILENT -- they return a plausible wrong number
instead of raising -- which is why each has already recurred after being
"fixed" once in the instrument where it was first noticed. F67 and F84 fixed
INSTRUMENTS. They did not fix the CLASS. A class is fixed by making the
wrong thing hard to write down.

DEFECT 1 -- THE INCOMPLETE CELL KEY (F84, F122)
------------------------------------------------
F84 showed why `harness` is identity, not metadata. It encodes the model and
data configuration -- `gpt-6L-384d-6h-...` against
`gpt-6L-256d-4h-...` -- while rows from different model widths can carry
IDENTICAL spec, lr, steps and batch. A selection that omits `harness` is
therefore silently WRONG rather than empty: it pools two models into one
mean. On the current ledger, `eqns:m:inst:0.75` at lr 0.012 / 1200 steps /
batch 48 is n=30 mean 1.130301 with the filter and n=50 mean 1.133014
without it, and nothing about the second number looks broken.

F122 closes the general class. The ledger records ten configuration fields:
spec, lr, seed, harness, steps, batch, eval, lr_a, budget and device. A Cell
spans seeds, so its key is study plus the other nine recorded fields. Every
one is required, and presence is part of identity: an absent legacy field is
MISSING, an explicit JSON null is None, and deliberate pooling is ANY.

This is also the provenance ceiling. The key can distinguish everything the
ledger actually records, and no more. Unknown or unrecorded code state,
library state, drivers, hardware details beyond `device`, and environment
remain outside the key; callers must not read equality here as evidence that
those unrecorded conditions were equal.

Occurrences: `replication_spread.py` (F84 itself, whose partial key inflated
the reported repeat spread about 4x and made `paired.py` reject in-study
effects), a hand-written verification shortcut while grading H57, and
`findings_selftest.py`'s own F73 guard.

DESIGN DECISION 1 -- THE KEY IS IMPOSSIBLE TO UNDER-SPECIFY, RATHER THAN
CHECKED AT RUNTIME.
`CellKey` is a namedtuple whose ten fields have NO defaults, so omitting any
recorded dimension is a TypeError raised by Python itself, at the call site,
before any data is touched. A runtime check was rejected because a check only
fires on a path that RUNS, and the third F84 occurrence lived in a
rarely-exercised guard inside `findings_selftest.py` -- exactly the kind of
branch a runtime check protects last. `select()` additionally refuses bare
tuples, because a partial tuple is precisely how this defect gets written.

Deliberate pooling remains possible and must be spelled `field=ANY` at the
call site, where a reviewer reads it in the diff and where `Cell.pooled` and
`Cell.describe()` then say so out loud. `ANY`, `MISSING` and `None` are three
distinct values. In particular, the 49 round-00 rows with no `study` field
belong to `study=MISSING`; only a row that contains `"study": null` belongs
to `study=None`.

DEFECT 2 -- UNPAIRED COMPARISON OF UNEQUAL SEED SETS (F67, two occurrences)
--------------------------------------------------------------------------
Comparing arm A's mean over seeds 0-9 against arm B's mean over seeds 0-4
charges the SEED COMPOSITION difference to the treatment. That difference is
measured in this program and it is large: +0.00086 in the primary metric,
against same-seed cross-study program-history spread of +0.00013 (t=0.31,
not detectable). The complete recorded key reaches a provenance ceiling, so
that number does not identify a temporal, harness, or other cause. Effects
under study here are 0.001-0.003, so seed composition alone can be most of a
threshold. In F115 it FLIPPED a verdict: -0.00099 unpaired (grades CONFIRMED)
against -0.00144 paired (grades REFUTED).

F115's root cause was THE LOADER, not the arithmetic. The grader's loader
filtered to a single `study`, so the other arm's banked rows were invisible
and pairing was impossible even in principle. `load()` here therefore takes
no `study` argument at all: it cannot narrow, so it cannot silently narrow.
Narrowing happens later, visibly, in a `CellKey`.

DESIGN DECISION 2 -- THE COMPARATOR RAISES BY DEFAULT; PAIRING ON AN
INTERSECTION IS OPT-IN; THE UNPAIRED NUMBER IS NOT REACHABLE ON ITS OWN.
`compare(a, b)` raises `UnequalSeedSets` when the two cells did not run the
same seeds. Passing `on_unequal=INTERSECT` pairs on the shared seeds and
reports what it dropped in `dropped_a` / `dropped_b`, which `describe()`
prints on its first line so a caller cannot quote a margin without the n it
was taken over. The unpaired mean-vs-mean value exists only as
`Comparison.unpaired_diff`, an attribute of a comparison that has ALREADY
paired -- there is no function in this module that returns it alone. That is
deliberate: the defective number is useful exactly once, printed next to the
correct one to show they differ, and useless every other time.

Comparisons are refused with no override when the rows actually selected are
not uniform within and equal across arms for harness, steps, batch, eval,
lr_a, budget and device. A different shape, training length, evaluation draw,
optimizer-side learning rate, compute budget or device is a different
experiment, not a rival arm. Presence participates in that check, so MISSING
does not equal None. The check reads rows, not keys, so ANY cannot smuggle
mixed configurations past it.

ARITHMETIC
----------
Critical values are indexed by DEGREES OF FREEDOM and are never 1.96. At the
n this program runs, 1.96 is badly anti-conservative: at 4 df the two-sided
95% value is 2.776, so quoting 1.96 shrinks a CI by 30% and manufactures
separations that are not there. Every division is guarded -- n=0, n=1 and a
paired sd of exactly 0.0 all return NaN rather than raising. That is not
hypothetical either: a ZeroDivisionError on a zero paired sd (reachable
whenever two arms differ by a constant on every seed) crashed a grader while
it was formatting PROSE, after it had already computed a correct verdict.
"""
import collections
import json
import math
import os
import statistics as st

NAN = float('nan')
LR_TOL = 1e-12

# The ledger's complete recorded configuration contract. A Cell spans seeds,
# so KEY_FIELDS is study plus this tuple with seed removed, in frozen order.
RECORDED_CONFIG_FIELDS = (
    'spec', 'lr', 'seed', 'harness', 'steps', 'batch', 'eval', 'lr_a',
    'budget', 'device')
KEY_FIELDS = (
    'study', 'spec', 'lr', 'steps', 'batch', 'harness', 'eval', 'lr_a',
    'budget', 'device')
_PROTECTED_CONFIG_FIELDS = tuple(
    field for field in RECORDED_CONFIG_FIELDS
    if field not in ('spec', 'lr', 'seed'))

# `on_unequal` modes for compare(). RAISE is the default on purpose.
RAISE = 'raise'
INTERSECT = 'intersect'


class _Any(object):
    """Sentinel meaning "this field is DELIBERATELY unconstrained".

    Not None or MISSING: None matches an explicit JSON null and MISSING
    matches an absent key. Neither is a wildcard.
    """

    __slots__ = ()

    def __repr__(self):
        return 'ANY'


ANY = _Any()


class _Missing(object):
    """Sentinel meaning "this JSON object has no such key"."""

    __slots__ = ()

    def __repr__(self):
        return 'MISSING'


MISSING = _Missing()


def recorded_value(row, field):
    """Return a recorded value without collapsing absence into JSON null."""
    return row[field] if field in row else MISSING


class LedgerError(Exception):
    """Anything wrong with the ledger file itself."""


class LedgerFormatError(LedgerError):
    """A line that is not a JSON object, other than a torn final line."""


SCALAR_TRAINING_REQUIRED_FIELDS = ('study', 'spec', 'lr', 'seed', 'val')
_SCALAR_TRAINING_CLAIM_FIELDS = ('spec', 'lr', 'seed', 'val')
_OPTIONAL_STRING_FIELDS = ('harness', 'eval', 'device')
_OPTIONAL_INT_FIELDS = ('steps', 'batch')
_OPTIONAL_NUMBER_FIELDS = ('lr_a', 'budget')


def _finite_number(value):
    """A finite JSON number, excluding bool and integers beyond float range."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def is_scalar_training_result_row(row, *, where='ledger row'):
    """Classify and validate one mixed-schema ledger object.

    Scalar training results are the ledger's untagged default record family.
    An explicitly schema-tagged object with none of the scalar-only claim
    fields (spec, lr, seed, val) belongs to another evidence/event family and
    returns False. Once an untagged object, or any object carrying one of those
    scalar-only fields, claims the scalar contract, every required scalar
    value is checked and corruption raises rather than becoming a skipped row.

    `study` remains presence-aware for the historical round-00 rows, whose
    absent study is the public MISSING identity documented by this module.
    Explicit null remains distinct too. No missing optional comparison field
    is materialized: absent, null, and concrete values pass through unchanged.
    """
    if not isinstance(row, dict):
        raise LedgerFormatError(
            f'{where}: scalar ledger classification needs a JSON object, '
            f'got {type(row).__name__}')

    if 'schema' in row:
        schema = row['schema']
        if not isinstance(schema, str) or not schema:
            raise LedgerFormatError(
                f'{where}: schema must be a non-empty string, got '
                f'{schema!r}')
        if not any(field in row for field in _SCALAR_TRAINING_CLAIM_FIELDS):
            return False

    def reject(detail):
        raise LedgerFormatError(
            f'{where}: malformed scalar training-result row: {detail}')

    # Study is a required identity dimension. Its one historical physical
    # absence is explicit legacy data, not a value to backfill or collapse to
    # null: all such rows identify themselves as round 00.
    study = recorded_value(row, 'study')
    if study is MISSING:
        if row.get('round') != '00':
            reject("missing required field 'study'")
    elif study is not None and not isinstance(study, str):
        reject(f'study must be a string or explicit null, got {study!r}')

    if 'spec' not in row or row['spec'] is None:
        reject("missing/null required field 'spec'")
    if not isinstance(row['spec'], str):
        reject(f'spec must be a string, got {row["spec"]!r}')

    if 'lr' not in row or row['lr'] is None:
        reject("missing/null required field 'lr'")
    if not _finite_number(row['lr']) or float(row['lr']) <= 0.0:
        reject(f'lr must be a positive finite non-bool number, '
               f'got {row["lr"]!r}')

    if 'seed' not in row or row['seed'] is None:
        reject("missing/null required field 'seed'")
    if type(row['seed']) is not int:
        reject(f'seed must be an exact non-bool integer, got '
               f'{row["seed"]!r}')

    if 'val' not in row or row['val'] is None:
        reject("missing/null required field 'val'")
    if not _finite_number(row['val']):
        reject(f'val must be a finite non-bool number, got {row["val"]!r}')

    for field in _OPTIONAL_STRING_FIELDS:
        value = recorded_value(row, field)
        if value is not MISSING and value is not None \
                and not isinstance(value, str):
            reject(f'{field} must be a string, missing, or explicit null, '
                   f'got {value!r}')
    for field in _OPTIONAL_INT_FIELDS:
        value = recorded_value(row, field)
        if value is not MISSING and value is not None \
                and type(value) is not int:
            reject(f'{field} must be an exact non-bool integer, missing, or '
                   f'explicit null, got {value!r}')
    for field in _OPTIONAL_NUMBER_FIELDS:
        value = recorded_value(row, field)
        if value is not MISSING and value is not None \
                and not _finite_number(value):
            reject(f'{field} must be a finite non-bool number, missing, or '
                   f'explicit null, got {value!r}')
    return True


class UnequalSeedSets(ValueError):
    """Two cells did not run the same seeds, and the caller did not say so.

    F67, F115. Raised by default rather than silently returning a
    mean-vs-mean number, because the mean-vs-mean number is wrong in a
    direction nobody can see.
    """


class IncomparableCells(ValueError):
    """Two cells differ or mix on protected recorded configuration."""


def default_ledger_path():
    """results/ledger.jsonl beside this repo, unless STEEPEST_LEDGER says.

    The environment override matches `scripts/paired.py`, and exists so the
    guards in this module can be exercised end to end against a synthetic
    ledger. A guard that has never been seen to FIRE is not a guard.
    """
    env = os.environ.get('STEEPEST_LEDGER')
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, 'results', 'ledger.jsonl')


class CellKey(collections.namedtuple('CellKey', KEY_FIELDS)):
    """Study plus recorded configuration minus seed. All ten are required.

    There is no default for any field, and none may be added. Omitting any
    dimension must be a TypeError from Python, not a judgement call made by
    this module later; see DESIGN DECISION 1. Use ANY only for deliberate
    pooling, MISSING only for absence, and None only for explicit JSON null.
    """

    __slots__ = ()

    @classmethod
    def from_row(cls, row):
        """The key a ledger row belongs to. Never partial."""
        return cls(*(recorded_value(row, field) for field in KEY_FIELDS))

    @property
    def pooled_fields(self):
        """Fields the caller explicitly widened with ANY."""
        return tuple(f for f in KEY_FIELDS
                     if getattr(self, f) is ANY)

    def matches(self, row):
        """Does `row` belong to this cell?"""
        return all(
            _field_eq(field, getattr(self, field),
                      recorded_value(row, field))
            for field in KEY_FIELDS)

    def label(self):
        return ' '.join(
            f'{field}={getattr(self, field)!r}' for field in KEY_FIELDS)


def _eq(want, got):
    return True if want is ANY else want == got


def _eq_lr(want, got):
    """lr equality with a tolerance: it is a float read back from JSON."""
    if want is ANY:
        return True
    if want is MISSING or got is MISSING:
        return want is got
    if want is None or got is None:
        return want is got
    try:
        return abs(float(want) - float(got)) <= LR_TOL
    except (TypeError, ValueError):
        return False


def _field_eq(field, want, got):
    if field in ('lr', 'lr_a'):
        return _eq_lr(want, got)
    return _eq(want, got)


def _is_special(value):
    return value is ANY or value is MISSING or value is None


def _validate_key(key):
    """Refuse keys that are under-specified or transposed.

    A bare tuple is refused outright: a partial tuple is exactly how F84 and
    F122 get written, and it would otherwise match this signature happily.
    """
    if not isinstance(key, CellKey):
        raise TypeError(
            'select() needs a CellKey, not a '
            f'{type(key).__name__}. Build it with all ten fields '
            f'{KEY_FIELDS} so recorded configuration cannot be dropped '
            '(F84/F122); pass field=ANY to pool on purpose.')
    for field in ('study', 'spec', 'harness', 'eval', 'device'):
        v = getattr(key, field)
        if not isinstance(v, str) and not _is_special(v):
            raise TypeError(
                f'CellKey.{field} must be a string, MISSING, None or ANY, '
                f'got {v!r}. MISSING means absent; None means JSON null; '
                'ANY deliberately pools.')
    for field in ('steps', 'batch'):
        v = getattr(key, field)
        if ((not isinstance(v, int) or isinstance(v, bool))
                and not _is_special(v)):
            raise TypeError(
                f'CellKey.{field} must be an int, MISSING, None or ANY, '
                f'got {v!r}.')
    for field in ('lr', 'lr_a', 'budget'):
        v = getattr(key, field)
        if ((not isinstance(v, (int, float)) or isinstance(v, bool))
                and not _is_special(v)):
            raise TypeError(
                f'CellKey.{field} must be a number, MISSING, None or ANY, '
                f'got {v!r}.')


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

class Ledger(object):
    """One snapshot of the ledger. Rows are NOT filtered in any way."""

    def __init__(self, path, rows, row_line_numbers, n_lines,
                 torn_final_line, n_bytes):
        self.path = path
        self.rows = rows
        self.row_line_numbers = tuple(row_line_numbers)
        self.n_lines = n_lines
        self.torn_final_line = torn_final_line
        self.n_bytes = n_bytes

    def __repr__(self):
        torn = ' torn_final_line' if self.torn_final_line else ''
        return (f'<Ledger {self.path} rows={len(self.rows)}'
                f' bytes={self.n_bytes}{torn}>')

    def select(self, key):
        return select(self.rows, key)

    def cell_keys(self):
        """Every distinct CellKey present, for discovery and auditing."""
        return sorted({
            CellKey.from_row(row)
            for row in self.scalar_rows()
        }, key=repr)

    def scalar_rows(self, *, numbered=False):
        """Yield validated scalar rows, optionally with physical line numbers."""
        for line_no, row in zip(self.row_line_numbers, self.rows):
            if not is_scalar_training_result_row(
                    row, where=f'{self.path}:{line_no}'):
                continue
            yield (line_no, row) if numbered else row


def load(path=None, tolerate_torn_final_line=True):
    """Every row of the ledger, in ONE read, with NO filtering.

    THERE IS DELIBERATELY NO `study` ARGUMENT. F115's flipped verdict was
    caused by a loader scoped to one study: the arm it needed to pair
    against was banked in an earlier study, so pairing was impossible before
    any arithmetic happened. A loader that cannot narrow cannot silently
    narrow. Narrowing is done afterwards by a CellKey, in the open.

    The file is read as a single `read()` because an experiment may be
    appending while this runs; two passes could see two different files.

    A TRUNCATED FINAL LINE IS TOLERATED. A MALFORMED LINE ANYWHERE ELSE IS
    NOT. The ledger is append-only, so a half-written last line is a live
    writer caught mid-flush and costs nothing; a broken line in the middle
    means the file was damaged, and skipping it silently would drop banked
    rows out of a mean without changing anything a reader can see.
    """
    path = path or default_ledger_path()
    with open(path, 'rb') as fh:
        data = fh.read()
    return parse(data, path=path,
                 tolerate_torn_final_line=tolerate_torn_final_line)


def iter_scalar_training_result_rows(
        path=None, *, numbered=False, tolerate_torn_final_line=True):
    """Yield scalar results from one shared-loader snapshot.

    Parsing and validation happen before the first row is yielded, so a
    malformed scalar claim cannot disappear behind a caller's study/spec
    filter. Explicitly schema-tagged non-scalar evidence remains in
    ``Ledger.rows`` but is omitted here. ``numbered=True`` returns physical
    file line numbers, including any blank or non-scalar lines before a row.
    """
    ledger = load(
        path, tolerate_torn_final_line=tolerate_torn_final_line)
    yield from ledger.scalar_rows(numbered=numbered)


def parse(data, path='<bytes>', tolerate_torn_final_line=True):
    """Parse raw ledger bytes into a Ledger. See load() for the rules."""
    cut = data.rfind(b'\n') + 1
    body, tail = data[:cut], data[cut:]
    rows = []
    row_line_numbers = []
    n_lines = 0
    try:
        text = body.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise LedgerFormatError(f'{path}: not valid utf-8: {exc}')
    for i, line in enumerate(text.split('\n')[:-1], start=1):
        n_lines += 1
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise LedgerFormatError(
                f'{path}:{i}: malformed line in the MIDDLE of an '
                f'append-only ledger ({exc}). Refusing to skip it: a '
                'skipped row is a row missing from a mean, and nothing '
                'downstream would show it. Repair the file.')
        if not isinstance(row, dict):
            raise LedgerFormatError(
                f'{path}:{i}: line is a {type(row).__name__}, not a JSON '
                'object')
        is_scalar_training_result_row(row, where=f'{path}:{i}')
        rows.append(row)
        row_line_numbers.append(i)
    torn = None
    if tail:
        n_lines += 1
        try:
            row = json.loads(tail.decode('utf-8'))
            if not isinstance(row, dict):
                raise ValueError('final line is not a JSON object')
            is_scalar_training_result_row(row, where=f'{path}:{n_lines}')
            rows.append(row)
            row_line_numbers.append(n_lines)
        except (ValueError, UnicodeDecodeError) as exc:
            if not tolerate_torn_final_line:
                raise LedgerFormatError(
                    f'{path}:{n_lines}: final line does not parse ({exc}) '
                    'and tolerate_torn_final_line=False')
            torn = tail
    return Ledger(
        path, rows, row_line_numbers, n_lines, torn, len(data))


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

class Cell(object):
    """The rows of one cell, indexed by seed.

    `values` maps seed -> the mean of that seed's rows. Repeated rows for one
    seed are AVERAGED, never overwritten, and `replicates` keeps them so a
    caller can say how many there were. Last-write-wins is not a neutral
    choice here: the ledger really does carry repeated (key, seed) rows -- 12
    of them today, one seed with five -- and silently keeping the last is how
    F35's spread stayed hidden.

    `mean()` weights each SEED equally; `row_mean()` weights each ROW
    equally. They differ whenever seeds have unequal replicate counts, or
    when a pooled selection collides two studies' seed numbering. Both are
    defensible and they are named so the choice is visible: the banked
    constant 1.130301 is a row_mean() over 30 rows at 20 distinct seeds.
    """

    def __init__(self, key, rows):
        self.key = key
        self.rows = list(rows)
        self.replicates = collections.OrderedDict()
        for r in self.rows:
            self.replicates.setdefault(int(r['seed']), []).append(
                float(r['val']))
        self.values = collections.OrderedDict(
            (s, st.fmean(v)) for s, v in sorted(self.replicates.items()))

    @classmethod
    def from_values(cls, key, values):
        """A synthetic cell from {seed: val}. For tests and constructions."""
        _validate_key(key)
        rows = []
        for s, v in sorted(values.items()):
            row = {}
            for field in KEY_FIELDS:
                value = getattr(key, field)
                if value is ANY:
                    raise ValueError(
                        'Cell.from_values cannot materialize an ANY field; '
                        'select concrete rows with an ANY key to pool them')
                if value is not MISSING:
                    row[field] = value
            row['seed'] = int(s)
            row['val'] = float(v)
            rows.append(row)
        return cls(key, rows)

    def __repr__(self):
        return (f'<Cell n_seeds={self.n_seeds} n_rows={self.n_rows} '
                f'{self.key.label()}>')

    def __bool__(self):
        return bool(self.values)

    @property
    def seeds(self):
        return sorted(self.values)

    @property
    def n_seeds(self):
        return len(self.values)

    @property
    def n_rows(self):
        return len(self.rows)

    @property
    def pooled(self):
        """True if the caller widened any key field with ANY."""
        return bool(self.key.pooled_fields)

    def field_values(self, field):
        """The distinct values of `field` among the rows actually selected.

        Checked against the ROWS, not the key, so a pooled cell cannot hide
        two model shapes behind a single `harness=ANY`.
        """
        seen = []
        for r in self.rows:
            v = recorded_value(r, field)
            if v not in seen:
                seen.append(v)
        return seen

    @property
    def repeated_seeds(self):
        return sorted(s for s, v in self.replicates.items() if len(v) > 1)

    def mean(self):
        """Mean over SEEDS (replicates averaged first). NaN when empty."""
        return st.fmean(self.values.values()) if self.values else NAN

    def row_mean(self):
        """Mean over ROWS. NaN when empty."""
        if not self.rows:
            return NAN
        return st.fmean(float(r['val']) for r in self.rows)

    def describe(self):
        harn = self.field_values('harness')
        studies = self.field_values('study')
        out = [f'{self.key.label()}',
               f'  n_seeds={self.n_seeds} n_rows={self.n_rows} '
               f'seeds={self.seeds}',
               f'  mean(seed-weighted)={self.mean():.6f} '
               f'row_mean={self.row_mean():.6f}']
        if self.repeated_seeds:
            out.append(f'  repeated seeds AVERAGED, not overwritten: '
                       f'{self.repeated_seeds}')
        if self.pooled:
            out.append(f'  POOLED over {list(self.key.pooled_fields)} -- '
                       f'harness(es) present: {harn}; study(s): {studies}')
        return '\n'.join(out)


def select(rows, key):
    """The Cell for `key`. `key` must be a CellKey; see _validate_key.

    Every one of the ten key fields is applied. There is no code path through
    this function that ignores recorded configuration, and cells_tests.py
    mutates every field independently. It also pins the original F84 answer
    against the real ledger width sweep.
    """
    _validate_key(key)
    hit = []
    for i, r in enumerate(rows, 1):
        if not is_scalar_training_result_row(
                r, where=f'select input row {i}'):
            continue
        if not key.matches(r):
            continue
        seed = recorded_value(r, 'seed')
        val = recorded_value(r, 'val')
        if seed is MISSING or seed is None or val is MISSING or val is None:
            raise LedgerFormatError(
                f'row matching {key.label()} has missing/null seed or val: '
                f'{r!r}. '
                'Refusing to skip it silently -- a dropped row is a smaller '
                'n that nothing downstream would report.')
        hit.append(r)
    return Cell(key, hit)


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------

# Two-sided 95% t critical values indexed by DEGREES OF FREEDOM (df = n-1).
#
# READ THE INDEX. `scripts/paired.py`, `k_prediction.py` and others key their
# table by **n**, so their TCRIT[5] is 2.776 and means df=4. This table is
# keyed by **df**: df 4 -> 2.776, df 5 -> 2.571. The name says which, because
# this program has already shipped one degrees-of-freedom indexing bug (F16)
# and the two conventions differ by exactly one row.
#
# The fallback past df 30 is the largest tabulated value rather than 1.96:
# past df 30 the true value is within 0.01 of 1.96 anyway, and erring toward
# a WIDER interval can only make a claim harder to confirm, never easier.
T95_BY_DF = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
             7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
             13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
             18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
             23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
             28: 2.048, 29: 2.045, 30: 2.042}
T95_LARGE_DF = 2.042


def t_crit_95(df):
    """Two-sided 95% t critical value for `df` DEGREES OF FREEDOM.

    Not 1.96, ever. At df 4 the true value is 2.776; a grader in this
    program used 1.96 there and reported a separation that a correct
    interval does not support. df < 1 has no interval at all, and returns
    NaN rather than a number that would be used.
    """
    if not isinstance(df, int) or isinstance(df, bool):
        raise TypeError(f't_crit_95 takes DEGREES OF FREEDOM (int), got '
                        f'{df!r}. If you have n, pass n - 1.')
    if df < 1:
        return NAN
    return T95_BY_DF.get(df, T95_LARGE_DF)


def safe_ratio(num, den):
    """num/den, or NaN when the denominator is zero.

    Exists because the crash this module is partly written against was not
    in the statistics: a grader computed a correct verdict and then died
    with ZeroDivisionError while formatting prose about it, dividing by a
    paired se of exactly 0.0. Zero se is reachable whenever two arms differ
    by a constant on every seed.
    """
    try:
        if den == 0 or den != den:
            return NAN
        return num / den
    except (TypeError, ZeroDivisionError):
        return NAN


PairedStats = collections.namedtuple(
    'PairedStats', 'n df mean sd se t crit lo hi zero_variance')


def paired_stats(diffs):
    """Mean, sd, se, t and a df-indexed 95% CI for paired differences.

    EVERY division is guarded. n=0, n=1 and sd exactly 0.0 are all normal
    outcomes here, not errors, and each returns NaN where a number would be
    a lie:

      n=0  nothing to average          -> everything NaN
      n=1  no dispersion at all        -> mean only, sd/se/t/CI NaN
      sd=0 two arms differ by a const  -> se 0.0, t NaN, CI [mean, mean]
    """
    d = [float(x) for x in diffs]
    n = len(d)
    df = n - 1
    if n == 0:
        return PairedStats(0, -1, NAN, NAN, NAN, NAN, NAN, NAN, NAN, False)
    mean = st.fmean(d)
    if n == 1:
        return PairedStats(1, 0, mean, NAN, NAN, NAN, NAN, NAN, NAN, False)
    sd = st.stdev(d)
    se = sd / n ** 0.5
    crit = t_crit_95(df)
    zero = (sd == 0.0)
    t = safe_ratio(mean, se)
    return PairedStats(n, df, mean, sd, se, t, crit,
                       mean - crit * se, mean + crit * se, zero)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

class Comparison(object):
    """The seed-matched difference a - b, and what it had to drop.

    `diff` (== `mean`) is ALWAYS the paired number. The mean-vs-mean value
    lives on `unpaired_diff` and is never returned on its own by anything in
    this module: it is obtainable only from a comparison that has already
    paired, so it can be printed as a foil beside the correct number and not
    in place of it.
    """

    def __init__(self, a, b, seeds, dropped_a, dropped_b, equal_seed_sets):
        self.cell_a = a
        self.cell_b = b
        self.seeds = seeds
        self.dropped_a = dropped_a
        self.dropped_b = dropped_b
        self.equal_seed_sets = equal_seed_sets
        self.paired = True
        self.diffs = [a.values[s] - b.values[s] for s in seeds]
        self.stats = paired_stats(self.diffs)
        self.unpaired_diff = (a.mean() - b.mean()
                              if a.values and b.values else NAN)
        studies_a = a.field_values('study')
        studies_b = b.field_values('study')
        self.cross_study = (
            a.key.study != b.key.study
            or len(studies_a) > 1
            or len(studies_b) > 1
            or (bool(studies_a) and bool(studies_b)
                and studies_a != studies_b))
        self.pooled = a.pooled or b.pooled

    # Flat access to the statistics, so a caller never has to remember
    # whether the guarded value lives on the comparison or on the stats.
    @property
    def n(self):
        return self.stats.n

    @property
    def df(self):
        return self.stats.df

    @property
    def mean(self):
        return self.stats.mean

    @property
    def diff(self):
        return self.stats.mean

    @property
    def sd(self):
        return self.stats.sd

    @property
    def se(self):
        return self.stats.se

    @property
    def t(self):
        return self.stats.t

    @property
    def crit(self):
        return self.stats.crit

    @property
    def lo(self):
        return self.stats.lo

    @property
    def hi(self):
        return self.stats.hi

    @property
    def zero_variance(self):
        return self.stats.zero_variance

    @property
    def separated(self):
        """|t| > t_crit(df), and False whenever that is undefined."""
        t, crit = self.stats.t, self.stats.crit
        if t != t or crit != crit:
            return False
        return abs(t) > crit

    def flipped(self):
        """True when the paired and unpaired numbers disagree in SIGN.

        This is F115's shape: -0.00099 unpaired against -0.00144 paired did
        not flip in sign but flipped the VERDICT, so sign disagreement is a
        sufficient alarm and never a necessary one. Read `unpaired_diff`
        beside `diff` whenever the seed sets were unequal.
        """
        u, m = self.unpaired_diff, self.stats.mean
        if u != u or m != m:
            return False
        return (u > 0) != (m > 0)

    def headline(self):
        """One line that CANNOT be quoted without its n and its drops."""
        s = self.stats
        drops = ''
        if self.dropped_a or self.dropped_b:
            drops = (f'  DROPPED a:{self.dropped_a} b:{self.dropped_b}'
                     f'  (unpaired form would read '
                     f'{self.unpaired_diff:+.5f} -- NOT A VERDICT, F67)')
        return (f'paired diff {s.mean:+.5f} on n={s.n} shared seeds '
                f'{self.seeds}  sd {s.sd:.5f}  se {s.se:.5f}  '
                f't {s.t:+.2f} on {s.df} df (t_crit {s.crit}){drops}')

    def describe(self):
        s = self.stats
        out = [self.headline(),
               f'  A: {self.cell_a.key.label()}',
               f'  B: {self.cell_b.key.label()}',
               f'  95% CI [{s.lo:+.5f}, {s.hi:+.5f}]  '
               f'{"SEPARATED" if self.separated else "not separated"} '
               f'at 0.05 two-sided']
        if not self.equal_seed_sets:
            out.append(
                '  SEED SETS WERE UNEQUAL (F67/F115). The margin above is '
                'the seed-matched one; the mean-vs-mean form '
                f'{self.unpaired_diff:+.5f} charges the seed COMPOSITION '
                'difference to the treatment and is not a verdict.')
        if self.flipped():
            out.append('  *** PAIRED AND UNPAIRED DISAGREE IN SIGN ***')
        if s.n == 0:
            out.append('  n=0: the two cells share NO seeds. There is no '
                       'comparison here, and no number was invented.')
        elif s.n == 1:
            out.append('  n=1: no dispersion, so no test. This cannot carry '
                       'a claim.')
        elif s.zero_variance:
            out.append('  paired sd is EXACTLY zero: the two arms differ by '
                       'a constant on every seed. t is undefined, not '
                       'infinite, and is reported as NaN.')
        if self.cross_study:
            out.append(
                '  CROSS-STUDY: program-history spread and the F122 '
                'provenance ceiling apply on top of seed matching.')
        if self.pooled:
            out.append(f'  POOLED cell(s): A over '
                       f'{list(self.cell_a.key.pooled_fields)}, B over '
                       f'{list(self.cell_b.key.pooled_fields)}')
        return '\n'.join(out)


def _check_comparable(a, b):
    """Refuse comparisons no argument can make meaningful.

    Protected configuration is checked against the rows actually selected,
    rather than the keys. Each field must be uniform within each nonempty arm
    and equal across arms. Presence is identity, so MISSING and None differ.
    """
    for field in _PROTECTED_CONFIG_FIELDS:
        va, vb = a.field_values(field), b.field_values(field)
        if not va or not vb:
            continue
        if len(va) > 1 or len(vb) > 1 or va != vb:
            raise IncomparableCells(
                f'cells differ or mix in {field}: A={va!r} B={vb!r}. '
                'Protected recorded configuration must be uniform within '
                'each arm and equal across arms; there is no override. '
                'MISSING (absent) is not None (JSON null), and ANY may '
                'select rows but cannot make incompatible rows comparable.')


def compare(a, b, on_unequal=RAISE):
    """Difference a - b, paired seed by seed. THE DEFAULT REFUSES.

    F67, twice, and F115. When the two cells ran different seed sets this
    raises `UnequalSeedSets` naming the seeds that do not match. Pass
    `on_unequal=INTERSECT` to pair on the shared seeds; the result then
    carries `dropped_a` / `dropped_b`, and `headline()` prints them, so the
    discarded data is impossible to quote away.

    There is no mode that returns the unpaired mean-vs-mean number. It is
    available as `Comparison.unpaired_diff` on a result that has already
    paired, which is the only context in which it is honest.
    """
    if on_unequal not in (RAISE, INTERSECT):
        raise ValueError(
            f'on_unequal must be {RAISE!r} or {INTERSECT!r}, got '
            f'{on_unequal!r}. There is deliberately no unpaired mode: an '
            'unpaired margin between unequal seed sets is F67, and it '
            'flipped a verdict in F115. Use INTERSECT and read '
            'Comparison.unpaired_diff if you need the defective number as '
            'a foil.')
    _check_comparable(a, b)
    sa, sb = set(a.values), set(b.values)
    only_a, only_b = sorted(sa - sb), sorted(sb - sa)
    equal = not only_a and not only_b
    if not equal and on_unequal == RAISE:
        raise UnequalSeedSets(
            f'unequal seed sets: A ran {sorted(sa)}, B ran {sorted(sb)}; '
            f'only A: {only_a}; only B: {only_b}. Comparing their means '
            'would charge the seed COMPOSITION difference to the treatment '
            '(measured at +0.00086 here, against +0.00013 of same-seed '
            'cross-study program-history spread; F122\'s provenance ceiling '
            'applies), and it flipped F115\'s verdict. Pass '
            'on_unequal=INTERSECT to pair on the shared seeds and report '
            'the drops.')
    return Comparison(a, b, sorted(sa & sb), only_a, only_b, equal)
