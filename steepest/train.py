"""Optimizer bake-off driver on text8 char-level LM.

The shared training loop the round-00 experiments duplicated -- not a framework.
The text8 loading lives in steepest.data; the CLI entry point lives in
experiments/train.py.
"""
import json
import math
import pathlib
import time

import torch

from steepest.data import (Data, corpus_tag, download_text8, load_corpus,
                           load_text8, resolve_corpus_path)
from steepest.model import GPT
from steepest.optim import Muon
from steepest.polar import PE_MIN_STEPS
from steepest.whiten import WhitenState
from steepest.actstat import ActStats

# H137: the window of the activation / output-gradient EMAs. FIXED, not swept,
# and deliberately not a spec field -- `stu<theta>` is meant to be a
# one-dimensional lever on the studentisation exponent, and a second free knob
# beside it would make any result unattributable.
#
# 0.95 is chosen from two measurements rather than from taste.
# scripts/act_wiring.py puts this estimator at 15.4x lower variance than the
# collapsed one (closed form sqrt(BT/din) = 13.1), so at beta = 0.95 its
# contribution to the metric's rms log-jitter is ~sqrt(0.05/1.95)/15.4 = 0.010
# of a unit-sd observation -- an order below the 0.00443 the champion already
# carries, i.e. second order in the coordinate H91 showed the metric pays in.
# And H127 established that activation statistics drift on the timescale of the
# RUN rather than the step, so a ~20-step window tracks them with room to
# spare. The point is that this factor is nearly free in jitter; spending
# effort tuning it would be optimising a second-order term.
F2X2_ACT_BETA = 0.95

DEV = 'cuda'

# Every run is scored on the *same* held-out batches. Previously the val draw
# came from the live training generator, so each arm was measured on different
# data and the step count changed which data -- measured at sd 0.008-0.017,
# comparable to the effects under study. A fixed eval set removes that noise
# from between-arm comparisons entirely, which is worth far more than extra
# seeds. `EVAL_SEED` must never change, or old ledger rows stop comparing.
EVAL_SEED = 20240115
EVAL_ITERS = 120

# Whether enable_determinism() has been called, recorded into every result row
# so a ledger entry can never be compared across regimes by accident.
DETERMINISTIC = False


def enable_determinism(warn_only=True):
    """Make a run bit-reproducible at fixed seed. Call BEFORE the first run.

    The harness was assumed reproducible and is not. Three identical runs --
    same spec, same lr, same seed, same process -- returned 0.9469600106279,
    0.9474470252792 and 0.9471397623420: a spread of 4.87e-4 with nothing
    varying but the arithmetic. That is the same order as most of the effects
    this program screens for, so single-run A/B at the 5e-4 level was measuring
    the GPU rather than the optimizer.

    The cause is attention's backward pass. The memory-efficient and flash SDPA
    kernels accumulate gradients with atomics, so the summation ORDER varies
    run to run; in float32 that is not associative. Forcing the math backend
    removes it, and the repeats then agree to the last bit.

    Cost is about +16% wall clock (79.2s vs 68.0s over 1200 steps). That buys
    far more than it costs: resolving a 5e-4 effect against a 2.4e-4 run sd
    needed n≈3-5 replicates, and at fixed seed it now needs one.

    CUBLAS_WORKSPACE_CONFIG is deliberately NOT required -- determinism was
    verified bit-exact without it, so scripts do not need special launching.

    NOTE: this CHANGES the numerics (math SDPA is a different kernel), so rows
    produced with it are not comparable to pre-existing ledger rows. Compare
    within a regime, never across one.
    """
    global DETERMINISTIC
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    DETERMINISTIC = True


def eval_gen():
    return torch.Generator(device=DEV).manual_seed(EVAL_SEED)


def _equil_k(spec, head, fields, fmt):
    """H29's optional `[:<K>[:<beta>]]` tail, shared by eqns:/eqa:/eqm:.

    `fields` is whatever positional fields follow that route's own arguments;
    an EMPTY list must return the pre-H29 defaults, because every equil-family
    row already in results/ledger.jsonl was written without these fields and
    has to keep parsing to exactly the kwargs it parsed to before. `fmt` is the
    route's expected format string, so each branch still names its OWN syntax
    in the error rather than a generic one.

    Factored, unlike the three routes' src/mem/side validation, for one reason:
    the numeric rules are identical on all three (K a positive integer, beta a
    damping factor in [0, 1]) and three hand-copied versions is three chances
    for eqa: to accept a K that eqns: rejects. That is the class of drift that
    makes a spec string mean something different depending on which route ran
    it. The `_equil` code path is deliberately NOT shared this way -- there a
    shared helper would make the wiring control vacuous by construction -- but
    a parser has no such property to protect, and scripts/kaxis_wiring.py
    exercises every route's strings through build_opt directly.
    """
    if len(fields) > 2:
        raise ValueError(
            f"spec {spec!r}: too many fields for {head}. Expected {fmt}.")
    k_s = fields[0] if fields else '1'
    b_s = fields[1] if len(fields) > 1 else '0.5'
    try:
        # int(k_s) rather than int(float(k_s)): '2.5' polar steps is not a
        # thing, and silently flooring it would run K=2 under a string that
        # says otherwise. That class of bug cost this program F8.
        kk = int(k_s)
    except ValueError:
        raise ValueError(
            f"spec {spec!r}: {head} K must be an INTEGER number of "
            f"equilibration passes, not {k_s!r}. Expected {fmt}.") from None
    if kk < 1:
        raise ValueError(
            f"spec {spec!r}: {head} K must be >= 1, not {kk}. K = 1 is the "
            f"single-shot arm every row in the ledger ran; K = 2 is Aurora's "
            f"default (2606.27715). Expected {fmt}.")
    try:
        beta = float(b_s)
    except ValueError:
        raise ValueError(
            f"spec {spec!r}: {head} beta must be a number, not {b_s!r}. "
            f"Expected {fmt}.") from None
    if not 0.0 <= beta <= 1.0:
        raise ValueError(
            f"spec {spec!r}: {head} beta is the DAMPING on Aurora's "
            f"multiplicative diagonal update and must be in [0, 1], not "
            f"{beta}. 0 freezes the diagonal (making K inert), 1 is the "
            f"undamped update, 0.5 is Aurora's default. Expected {fmt}.")
    return kk, beta


def _equil_ns(spec, head, fields, fmt):
    """H37's optional `ns<k>` token: the quintic's step count on the eqns: route.

    Returns `(fields_without_the_token, ns_steps)`, and `ns_steps` is **None**
    when the token is absent -- not 5. The caller must then leave `ns_steps` out
    of the optimizer kwargs ENTIRELY, so every eqns: row already in
    results/ledger.jsonl still reaches `Muon.__init__`'s own `ns_steps=5` down
    exactly the code path it always did. Passing an explicit 5 would be the same
    number by inspection and is still the wrong move, for the same reason
    `_equil` skips the K block at K == 1 and takes `.sqrt()` at alpha == 0.5:
    bit-exactness of the arms already measured should hold BY CONSTRUCTION, not
    because two paths happen to agree in the last ulp.

    WHY A KEYWORD TOKEN RATHER THAN A 4TH POSITIONAL FIELD, and why it cannot
    collide with anything already written down. The fields after the head on
    this route are `src` in {g, m}, `mem` in {ema, inst}, `alpha` a decimal
    literal, `side` in {rc, r, c}, `K` an integer and `beta` a decimal literal.
    `ns` followed by digits is in NONE of those alphabets -- no number begins
    with a letter, and no side spelling begins with 'n' -- so no spec string
    that parsed before this existed can contain the token, and stripping it
    before the positional parse therefore cannot re-index the fields of any
    such string. (scripts/nssteps_wiring.py checks the ledger for that rather
    than trusting the argument.)

    A 4th positional field would parse just as unambiguously, and was rejected
    on a different ground: H37's control arm would then read
    `eqns:m:inst:0.5:rc:1:0.5:8`, where the step count sits one slot away from
    `beta` and a transposition is silent, legal and a different operator. The
    token names its own axis, composes with `side`/`K` in any order, and lets
    the K = 1 control be spelled `eqns:m:inst:0.5:ns8` -- visibly the ledger's
    arm plus more Newton-Schulz steps, with nothing else moved. `reten:`'s
    `fast`/`snorm`/`edge` tokens already make that trade in this file.

    Malformed is an ERROR, never a fallback. Any field beginning with 'ns' that
    is not exactly `ns<positive integer>` raises here rather than falling
    through to the positional parser, where it would be reported as a bad
    `side` -- and an arm that runs 5 steps under a string that says 8 is F8
    exactly.
    """
    hits = [f for f in fields if f.startswith('ns')]
    if not hits:
        return fields, None
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE ns<k> token, got "
            f"{hits}. Expected {fmt}.")
    tok = hits[0]
    digits, steps = tok[2:], None
    # int(digits) rather than int(float(digits)): '2.5' Newton-Schulz steps is
    # not a thing, and flooring it would run a different iteration count than
    # the string names. Same rule `_equil_k` applies to K, deliberately.
    if digits.isdigit():
        try:
            steps = int(digits)
        except ValueError:                  # e.g. '\u00b2', which isdigit() accepts
            steps = None
    if steps is None:
        raise ValueError(
            f"spec {spec!r}: {head} Newton-Schulz step count is spelled "
            f"`ns<k>` with k a positive INTEGER, not {tok!r}. Expected {fmt}.")
    if steps < 1:
        raise ValueError(
            f"spec {spec!r}: {head} ns<k> must be >= 1, not {steps}. Omit the "
            f"token entirely for the default of 5, which is what every eqns: "
            f"row in the ledger ran. Expected {fmt}.")
    return [f for f in fields if not f.startswith('ns')], steps


# R38F's coefficient search is frozen as data, not copied into the parser.
# Loading it only when a q<idx> token is actually present keeps every existing
# spec independent of the file -- token-less arms do not even open it -- while
# still making the exact triples that passed the CPU stability screen auditable.
# The path is relative to this module, so a standalone checkout never reaches
# into its parent workspace.
_QUINTIC_CANDIDATES_FILE = (pathlib.Path(__file__).resolve().parents[1]
                            / 'results' / 'r38f_quintic_candidates.json')
_QUINTIC_CANDIDATES = None


def _quintic_candidates():
    """The frozen R38F coefficient triples, cached after their first read.

    Only the `candidates` array is selectable. `jordan`, `steps`, `grid` and
    `jordan_shape` are provenance for the search that produced it; treating
    any of them as another arm would make the valid q<idx> range depend on
    incidental metadata rather than on the file's explicit candidate list.
    """
    global _QUINTIC_CANDIDATES
    if _QUINTIC_CANDIDATES is None:
        with open(_QUINTIC_CANDIDATES_FILE, encoding='ascii') as fh:
            raw = json.load(fh)
        _QUINTIC_CANDIDATES = raw['candidates']
    return _QUINTIC_CANDIDATES


def _equil_q(spec, head, fields, fmt):
    """R38F's optional `q<idx>` token: coefficients for the eqns: quintic.

    Returns `(fields_without_the_token, ns_coeffs)`, and `ns_coeffs` is
    **None** when the token is absent. The caller must then leave `ns_coeffs`
    out of the optimizer kwargs ENTIRELY, so every eqns: row already in
    results/ledger.jsonl reaches `Muon.__init__`'s own
    `ns_coeffs=NS_QUINTIC`. That default is the actual tuple which is also
    `ns_quintic`'s default, not a reconstructed copy or a None sentinel:
    existing arms therefore pass the identical object down the identical
    iteration path. Bit-exactness by construction, not by a new branch
    happening to choose the same three numbers.

    WHY A KEYWORD TOKEN, and why stripping it cannot collide with any spec
    already written to the ledger. The positional fields are `src` in {g, m},
    `mem` in {ema, inst}, `alpha` and `beta` decimal literals, `side` in
    {rc, r, c}, and `K` an integer. `q` followed by digits is in NONE of those
    alphabets: no numeric literal begins with a letter, and none of the finite
    string fields begins with `q`. That matters because removing q<idx> before
    the positional parse cannot re-index a field in any old string -- no old
    field can be mistaken for the new token. It also lets q<idx> compose with
    `side`, `K`, `beta` and `ns<k>` in either order, rather than assigning the
    coefficient index a fragile positional slot beside two other integers.

    Malformed is an ERROR, never a fallback. Every field beginning with `q`
    is claimed here; if it is not exactly q<non-negative integer>, or names an
    index outside the frozen file, the error quotes both the original spec and
    the valid range. Letting it fall through as a bad `side` would hide which
    experimental axis was misspelled, while silently retaining Jordan's
    coefficients would run a different operator than the spec claims -- F8.
    """
    hits = [f for f in fields if f.startswith('q')]
    if not hits:
        return fields, None
    candidates = _quintic_candidates()
    valid = f"0..{len(candidates) - 1}"
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE q<idx> token in the "
            f"valid range {valid}, got {hits}. Expected {fmt}.")
    tok = hits[0]
    digits, idx = tok[1:], None
    # int(digits), not int(float(digits)): an index such as q2.5 cannot name a
    # candidate, and flooring it would run a different triple than the string
    # says. The try also rejects Unicode digits which isdigit() accepts but
    # Python's integer parser does not.
    if digits.isdigit():
        try:
            idx = int(digits)
        except ValueError:
            idx = None
    if idx is None:
        raise ValueError(
            f"spec {spec!r}: {head} quintic candidate is spelled `q<idx>` "
            f"with idx a non-negative INTEGER in the valid range {valid}, "
            f"not {tok!r}. Expected {fmt}.")
    if not 0 <= idx < len(candidates):
        raise ValueError(
            f"spec {spec!r}: {head} quintic candidate index {idx} is out of "
            f"range; the valid range is {valid} for "
            f"results/r38f_quintic_candidates.json. Expected {fmt}.")
    return [f for f in fields if not f.startswith('q')], candidates[idx]


def _equil_w(spec, head, fields, fmt):
    """H39b's optional `w<beta>` token: fold in a WEIGHT-derived diagonal.

    Returns `(fields_without_the_token, wbeta)` with `wbeta` **0.0** when the
    token is absent, which is the value `_equil`'s branch tests to skip the
    block entirely -- so every eqns: row already in results/ledger.jsonl runs
    the identical sequence of tensor ops it always did. Bit-exactness by
    CONSTRUCTION, the contract `_equil_ns` and `_equil_pe` already follow.

    WHY A TOKEN AND NOT A VALUE OF `src`. `src` chooses which single statistic
    builds the diagonal; `eqns:w:inst:<alpha>` already spells "use the weights
    INSTEAD". This token is the other question -- use the weights AS WELL --
    and it needs its own exponent, because there is no reason the derivative
    and the parameterisation want the same strength. R38-M measured the pure
    weight frame recovering a large share of RC's gain while carrying no
    derivative information at all, which is only possible if the two sources
    overlap PARTIALLY; a single shared exponent could not express that.

    SIGN IS MEANINGFUL IN BOTH DIRECTIONS and the token deliberately accepts
    negatives. beta > 0 damps large-norm rows, matching `alpha`'s convention.
    beta < 0 amplifies them, and `eqns:m:inst:<a>:w<-b>` is then the per-neuron
    analogue of the LARS/LAMB trust ratio ||w||/||g|| (1708.03888, 1904.00962),
    which those papers apply as one scalar PER LAYER. Refusing negatives would
    silently remove that arm from the family.

    NO COLLISION WITH ANY STRING ALREADY WRITTEN DOWN. On this route the
    positional fields reaching `fields` are `side` in {rc, r, c}, `K` an
    integer literal and `beta` a decimal literal. None of those alphabets
    contains a field beginning with 'w'. scripts/wframe_wiring.py rechecks that
    against the ledger rather than trusting this paragraph.
    """
    hits = [f for f in fields if f.startswith('w')]
    if not hits:
        return fields, 0.0
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE w<beta> token, got "
            f"{hits}. Expected {fmt}.")
    tok = hits[0]
    try:
        wbeta = float(tok[1:])
    except ValueError:
        raise ValueError(
            f"spec {spec!r}: {head} weight-frame exponent is spelled "
            f"`w<beta>` with beta a decimal literal (it may be negative), "
            f"not {tok!r}. Expected {fmt}.") from None
    if wbeta == 0.0:
        # `w0` names "fold in a weight diagonal, with no strength", which runs
        # the arm WITHOUT the block -- a spec string whose token changed
        # nothing. That is the F8 failure mode this route already refuses `p`
        # and double-tokens for. The arm meant is the one with no token.
        raise ValueError(
            f"spec {spec!r}: {head} w0 is not a distinct arm -- beta = 0 is "
            f"exactly the no-token operator, so the token would be a silent "
            f"no-op. Drop it, or write a non-zero beta.")
    return [f for f in fields if not f.startswith('w')], wbeta


def _equil_ms(spec, head, fields, fmt):
    """H135's optional `ms<beta3>` token: a SEPARATE first moment for the metric.

    Returns `(fields_without_the_token, beta3)` with beta3 **0.0** when absent,
    which is the value `_equil` tests to skip the block and to skip ALLOCATING
    the buffer -- so every eqns: row already in results/ledger.jsonl runs the
    identical sequence of tensor ops on identical state. Same contract as
    `_equil_ns`, `_equil_pe`, `_equil_w` and `_equil_snr`.

    WHY A SEPARATE BETA AT ALL. The optimizer has exactly one first moment and
    it serves two jobs with opposite requirements. As the SIGNAL it wants to be
    fresh: H80 (beta up), H81 (Nesterov off) and H130 (the axis re-run under
    determinism) all say 0.95. As the input to the METRIC it wants to be clean
    and still: H74/H75 put the metric's window at ~0.5% of the budget. One beta
    cannot express both, and until this token there was no way to ask.

    WHY IT IS NOT ANOTHER BETA2. beta2 averages m*m; this averages g. Those are
    not two settings of one knob -- EMA_b2[u^2] converges to s^2 + k sigma^2 for
    EVERY b2, so post-square averaging cannot move the noise floor, while
    (EMA_b3 g)^2 converges to s^2 + ((1-b3)/(1+b3)) sigma^2 and can drive it to
    zero. The two knobs act on opposite sides of the square and only one of them
    is capable of changing what the metric MEASURES.

    NO COLLISION WITH ANY STRING ALREADY WRITTEN DOWN. On this route the
    positional fields are `side` in {rc, r, c}, `K` an integer literal and
    `beta` a decimal literal; the sibling tokens are q<idx>, ns<k>, pe<k>,
    w<beta> and snr<gamma>. 'ms' is not a prefix of, nor prefixed by, any of
    those -- in particular it cannot be claimed by `_equil_ns`, which tests
    startswith('ns'). Rechecked against the ledger in scripts/ms_wiring.py
    rather than trusted to this paragraph.
    """
    hits = [f for f in fields if f.startswith('ms')]
    if not hits:
        return fields, 0.0
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE ms<beta3> token, got "
            f"{hits}. Expected {fmt}.")
    tok = hits[0]
    try:
        b3 = float(tok[2:])
    except ValueError:
        raise ValueError(
            f"spec {spec!r}: {head} metric first-moment decay is spelled "
            f"`ms<beta3>` with beta3 a decimal literal in (0, 1), not "
            f"{tok!r}. Expected {fmt}.") from None
    if not 0.0 < b3 < 1.0:
        # b3 = 0 would name "a first moment that forgets instantly", i.e. the
        # raw gradient -- which is `src='g'`, an arm that already exists and is
        # spelled differently. b3 >= 1 never forgets and the bias correction
        # 1 - b3**t divides by zero at b3 = 1. Both are refused rather than
        # clamped, because a clamped spec string denotes an operator other than
        # the one it names.
        raise ValueError(
            f"spec {spec!r}: {head} ms<beta3> requires 0 < beta3 < 1, not "
            f"{b3:g}. beta3 = 0 is the raw gradient, which is already spelled "
            f"`eqns:g:ema:<alpha>`; beta3 = 1 never forgets and its bias "
            f"correction is 1 - 1**t = 0.")
    return [f for f in fields if not f.startswith('ms')], b3


def _equil_snr(spec, head, fields, fmt):
    """H134's optional `snr<gamma>` token: gate the metric by RELIABILITY.

    Returns `(fields_without_the_token, gamma)` with gamma **0.0** when the
    token is absent, which is the value `_equil` tests to skip the block --
    and, critically, to skip ALLOCATING the second buffer. Every eqns: row
    already in results/ledger.jsonl therefore runs the identical sequence of
    tensor ops on identical state. Bit-exactness by construction, the contract
    `_equil_ns`, `_equil_pe` and `_equil_w` already follow.

    WHY A TOKEN AND NOT A VALUE OF `src`. `src` picks ONE statistic to build
    the diagonal from, and `eqns:g:ema:<alpha>` already spells "use the raw
    gradient's second moment instead". This token is the RATIO of the two --
    EMA[m^2] / EMA[g^2] at a matched window -- which is a bounded, dimensionless
    reliability score rather than a third choice of magnitude. It needs its own
    exponent because there is no reason reliability and magnitude want the same
    strength; `alpha` at 0.75 was tuned with gamma pinned at 0.

    SIGN IS MEANINGFUL IN BOTH DIRECTIONS and the token accepts negatives.
    gamma > 0 promotes rows whose gradient is mostly signal. gamma < 0 promotes
    rows whose gradient is mostly noise, which sounds absurd but is exactly the
    exploration-flavoured arm -- and refusing it would remove the control that
    tells a real gradient in gamma from a coincidence at one sign.

    NO COLLISION WITH ANY STRING ALREADY WRITTEN DOWN. On this route the
    positional fields reaching `fields` are `side` in {rc, r, c}, `K` an
    integer literal and `beta` a decimal literal, and the sibling tokens are
    q<idx>, ns<k>, pe<k> and w<beta>. No ledger field begins with 's', and 'snr'
    is not a prefix of -- nor prefixed by -- any of those four alphabets, so
    this claims nothing they would have claimed.
    """
    hits = [f for f in fields if f.startswith('snr')]
    if not hits:
        return fields, 0.0
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE snr<gamma> token, got "
            f"{hits}. Expected {fmt}.")
    tok = hits[0]
    try:
        gamma = float(tok[3:])
    except ValueError:
        raise ValueError(
            f"spec {spec!r}: {head} reliability exponent is spelled "
            f"`snr<gamma>` with gamma a decimal literal (it may be negative), "
            f"not {tok!r}. Expected {fmt}.") from None
    if gamma == 0.0:
        # `snr0` names "gate by reliability, with no strength", which runs the
        # arm WITHOUT the block -- a spec string whose token changed nothing.
        # That is the F8 failure mode this route already refuses `p` and
        # double-tokens for. The arm meant is the one with no token.
        raise ValueError(
            f"spec {spec!r}: {head} snr0 is not a distinct arm -- gamma = 0 is "
            f"exactly the no-token operator, so the token would be a silent "
            f"no-op. Drop it, or write a non-zero gamma.")
    return [f for f in fields if not f.startswith('snr')], gamma


def _equil_sub(spec, head, fields, fmt):
    """H136's optional `sub<lam>` token: CANCEL the metric's noise floor.

    Returns `(fields_without_the_token, lam)` with lam **0.0** when the token
    is absent, which is the value `_equil` tests to skip the block and to skip
    allocating the `vg` buffer. Every eqns: row already in
    results/ledger.jsonl therefore runs the identical sequence of tensor ops on
    identical state -- the same bit-exactness contract `_equil_ns`,
    `_equil_pe`, `_equil_w`, `_equil_ms` and `_equil_snr` follow.

    WHY THIS IS NOT A SETTING OF `snr<gamma>`. Every metric this family can
    currently express is a PRODUCT OF POWERS of the two buffers: `src` picks
    vm or vg, `snr<gamma>` gives vm^(alpha-gamma) vg^gamma, `sm_p` moves the
    moment order. A product of powers is monotone in each buffer, so it can
    interpolate between the two noise floors but can never CANCEL one. The
    cancellation is a difference -- vm - k vg = (1-k) s^2 -- and no spec in
    the family could write a difference down.

    LAM IS A FRACTION OF THE KNOWN BIAS, NOT AN ABSOLUTE. `_equil` multiplies
    it by k = the first moment's variance gain on noise, computed from
    `momentum` and `nesterov` rather than hardcoded. So lam = 0 is the
    champion, lam = 1 is the exactly unbiased estimator at whatever momentum
    the run uses, and the interior is a bias/variance dial that transfers
    across configurations instead of having to be re-tuned.

    RANGE. Capped at 1.0: past the unbiased point the estimate is negative for
    essentially every row, so every row hits the floor, the metric goes
    constant and the operator silently degenerates to plain studentisation --
    a spec that names a subtraction and delivers something else, which is the
    F8 failure mode. Negatives ARE accepted, down to -2: lam < 0 ADDS noise
    floor, which is the direction of src='g' and is expected to LOSE, and that
    losing arm is the control that distinguishes a real gradient in lam from a
    coincidence at one sign. Refusing it would remove the only cheap check on
    the sign of the whole effect.
    """
    hits = [f for f in fields if f.startswith('sub')]
    if not hits:
        return fields, 0.0
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE sub<lam> token, got "
            f"{hits}. Expected {fmt}.")
    tok = hits[0]
    try:
        lam = float(tok[3:])
    except ValueError:
        raise ValueError(
            f"spec {spec!r}: {head} noise-floor subtraction is spelled "
            f"`sub<lam>` with lam a decimal literal in [-2, 1] (it may be "
            f"negative), not {tok!r}. Expected {fmt}.") from None
    if lam == 0.0:
        raise ValueError(
            f"spec {spec!r}: {head} sub0 is not a distinct arm -- lam = 0 "
            f"subtracts nothing and is exactly the no-token operator, so the "
            f"token would be a silent no-op. Drop it, or write a non-zero lam.")
    if not (-2.0 <= lam <= 1.0):
        raise ValueError(
            f"spec {spec!r}: {head} sub<lam> needs -2 <= lam <= 1, not "
            f"{lam!r}. lam is a FRACTION of the known noise floor k, so lam=1 "
            f"already cancels it exactly; beyond that every row underflows to "
            f"the clamp and the metric goes constant, which would name a "
            f"subtraction and deliver plain studentisation.")
    return [f for f in fields if not f.startswith('sub')], lam


def _equil_act(spec, head, fields, fmt):
    """H137's optional `stu<theta>` token: move STUDENTISATION alone.

    Returns `(fields_without_the_token, theta)` with theta **None** when the
    token is absent, which is what `_equil` tests to skip the block entirely,
    so every existing eqns: row still runs the identical sequence of tensor ops
    -- the same bit-exactness contract the other optional tokens keep.

    WHAT IT UNLOCKS. Substituting g = s + n into the row statistic gives

        d_i ~ sigma_i^(2 alpha) (rho_i + k)^(alpha - gamma) (rho_i + 1)^gamma

    and H134's algebra established that **the sigma exponent is 2*alpha for
    every gamma**. So `snr<gamma>` moves only SNR steepness; `alpha`, `src`,
    `sm_p` and `ms` move both exponents together or neither. Nothing in this
    family can move studentisation ALONE, because every buffer it can reach
    carries both factors.

    The activation/output-grad statistic is the first estimator here that
    carries only one. Multiplying the profile by `(a_act/mean)^theta` gives
    `d ~ sigma^(2 alpha (1+theta)) (rho + k)^alpha`: theta moves the sigma
    exponent and holds SNR steepness at alpha. theta = 0 is the champion
    bit-exactly, and **theta = -1/3 puts the sigma exponent on 1.0, which is
    ADAM's studentisation, at the champion's own SNR steepness** -- a point
    this family has never been able to express.

    RANGE. [-1, 1]. At theta = -1 the sigma exponent is 0, i.e. studentisation
    is removed entirely and the metric is pure SNR weighting; that is a
    meaningful endpoint and the far end of the axis. Beyond it the exponent
    changes SIGN -- the metric would AMPLIFY high-variance rows instead of
    damping them, which is not a further step along the axis but a different
    and almost certainly divergent operator.

    THETA IS A MULTIPLIER, NOT A REPLACEMENT, and that distinction is the
    result of a failed arm rather than a preference. The first version replaced
    r and c with the sufficient statistic outright and lost by +0.62.
    experiments/h137_diag.py found why: the statistic tracks the RAW
    gradient's profile well (row 0.798, col 0.899) but vm's profile is nearly
    orthogonal to the raw gradient's (row 0.455, col 0.285), because the
    momentum's cross-row cancellation varies with rho and inflates vm's dynamic
    range ~100x. It is an excellent estimator of sigma^2 and a poor one of what
    the champion consumes, so it enters as the factor it measures well.
    """
    hits = [f for f in fields if f.startswith('stu')]
    if not hits:
        return fields, None
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE stu<theta> token, got "
            f"{hits}. Expected {fmt}.")
    tok = hits[0]
    try:
        theta = float(tok[3:])
    except ValueError:
        raise ValueError(
            f"spec {spec!r}: {head} the studentisation exponent is spelled "
            f"`stu<theta>` with theta a decimal literal in [-1, 1], not "
            f"{tok!r}. Expected {fmt}.") from None
    if theta == 0.0:
        raise ValueError(
            f"spec {spec!r}: {head} stu0 is not a distinct arm -- theta = 0 "
            f"multiplies the profile by 1 and is exactly the no-token "
            f"operator, so the token would be a silent no-op. Drop it, or "
            f"write a non-zero theta.")
    if not (-1.0 <= theta <= 1.0):
        raise ValueError(
            f"spec {spec!r}: {head} stu<theta> needs -1 <= theta <= 1, not "
            f"{theta!r}. The metric's sigma exponent is 2*alpha*(1+theta), so "
            f"theta = -1 already removes studentisation entirely; past it the "
            f"exponent changes SIGN and the metric would amplify high-variance "
            f"rows instead of damping them.")
    return [f for f in fields if not f.startswith('stu')], theta


def _equil_pe(spec, head, fields, fmt):
    """H38's optional `pe<k>` token: run POLAR EXPRESS instead of the quintic.

    Returns `(fields_without_the_token, pe_steps)`, and `pe_steps` is **None**
    when the token is absent -- the exact contract `_equil_ns` follows, and for
    the same reason: with it absent `build_opt` must not write the key at all,
    so every eqns: row already in results/ledger.jsonl reaches
    `Muon.__init__`'s own `equil_pe_steps=None` and the `polar_express` branch
    in `_equil` is never even entered. Bit-exactness of measured arms by
    CONSTRUCTION, not by two code paths agreeing in the last ulp.

    WHY A SECOND TOKEN RATHER THAN A VALUE OF `ns<k>`. `ns<k>` and `pe<k>` name
    different axes that happen to share a unit. `ns8` is "Jordan's fixed
    coefficients, 8 times"; `pe8` is "Polar Express's per-step minimax schedule,
    8 steps" (arXiv:2505.16932). F74 is what makes the distinction load-bearing:
    more Jordan steps do NOT converge -- the iteration has no fixed point at 1
    and lands on a period-4 orbit at 0.2136 relF -- while PE converges,
    MEASURED on this repo's own momenta at 0.0965 (k=5) and 0.0230 (k=8)
    against Jordan's 0.1899 and 0.2135. Spelling the polynomial into the step
    count would make `eqns:m:inst:0.5:ns8` and `eqns:m:inst:0.5:pe8` look like
    two points on one axis when they are two different operators.

    THE TWO TOKENS ARE MUTUALLY EXCLUSIVE, enforced in `build_opt` rather than
    resolved by precedence. On the PE route `ns_steps` is not read at all, so a
    spec carrying both would name a step count that does nothing -- the F8
    failure mode with the sign flipped, and exactly why `ns<k>` is refused on
    the exact-SVD routes.

    NO COLLISION WITH ANY STRING ALREADY WRITTEN DOWN, by the same argument
    `_equil_ns` makes and checked the same way (scripts/pe_wiring.py reads the
    ledger rather than trusting this paragraph): the positional fields on this
    route are `src` in {g, m}, `mem` in {ema, inst}, `alpha` a decimal literal,
    `side` in {rc, r, c}, `K` an integer and `beta` a decimal literal. None of
    those alphabets contains a field beginning with 'pe'.

    `k < 5` IS AN ERROR, not a warning, and this is the one validation rule
    here that comes from a measurement rather than from syntax. PE's schedule
    is generated for a wide interval (l = 1e-3) and front-loads an aggressive
    first step (+8.24, -23.16, +16.68) that only pays off once its later steps
    run: at k=3 and k=4 it is MEASURED **worse** than Jordan on this repo's
    steady-state momenta, losing 24/24 cells
    (scripts/polar_express_premise.py). Accepting `pe4` would hand H38 an arm
    that is worse than the baseline while its name promises better.
    `steepest.polar.polar_express` refuses it too; this catches it at parse
    time, before a GPU is spent.
    """
    hits = [f for f in fields if f.startswith('pe')]
    if not hits:
        return fields, None
    if len(hits) > 1:
        raise ValueError(
            f"spec {spec!r}: {head} takes at most ONE pe<k> token, got "
            f"{hits}. Expected {fmt}.")
    tok = hits[0]
    digits, steps = tok[2:], None
    # int(digits), not int(float(digits)): '2.5' Polar Express steps is not a
    # thing, and flooring it would run a different iteration count -- and, at
    # k < 5, a WORSE operator -- than the string names. Same rule `_equil_ns`
    # and `_equil_k` apply.
    if digits.isdigit():
        try:
            steps = int(digits)
        except ValueError:              # e.g. '\u00b2', which isdigit() accepts
            steps = None
    if steps is None:
        raise ValueError(
            f"spec {spec!r}: {head} Polar Express step count is spelled "
            f"`pe<k>` with k a positive INTEGER, not {tok!r}. Expected {fmt}.")
    if steps < PE_MIN_STEPS:
        raise ValueError(
            f"spec {spec!r}: {head} pe<k> must be >= {PE_MIN_STEPS}, not "
            f"{steps}. Polar Express front-loads an aggressive first step and "
            f"needs its full schedule: MEASURED on this repo's momenta in "
            f"bf16, steady state, it LOSES to Jordan's quintic at k=3 (0.5902 "
            f"vs 0.3646 relF) and k=4 (0.3836 vs 0.1842), 0/24 cells won at "
            f"both, and only wins from k=5 (0.0965 vs 0.1899). Omit the token "
            f"entirely for Jordan's quintic, or use ns<k> to vary its step "
            f"count. Expected {fmt}.")
    return [f for f in fields if not f.startswith('pe')], steps


# F119: per-MATRIX equilibration. `eqns:` runs ONE alpha for every matrix;
# a PROFILE assigns a different alpha to each matrix ROLE. The tables live in
# profiles/alpha_profiles.json -- committed as data so the constants are
# auditable, not buried in code -- and are read once per process, never in a
# training step. The file is this repo's own data and is addressed relative to
# this module, so the isolation rule (no reach outside the tree) is preserved.
_ALPHA_PROFILES_FILE = (pathlib.Path(__file__).resolve().parents[1]
                        / 'profiles' / 'alpha_profiles.json')
_ALPHA_PROFILES = None


def _alpha_profiles():
    """The role->alpha tables keyed by profile name, cached after first read.

    Keys beginning with '_' are metadata (the human-readable `_comment`) and
    are dropped, so what is returned is exactly the set of SELECTABLE profiles
    -- which is also what the error messages enumerate. The mean-0.75 invariant
    is deliberately NOT enforced here: it is a property of the SHIPPED profiles
    that scripts/alpha_profile_tests.py pins, and baking it into the loader
    would forbid a future profile that intends a different mean.
    """
    global _ALPHA_PROFILES
    if _ALPHA_PROFILES is None:
        with open(_ALPHA_PROFILES_FILE, encoding='ascii') as fh:
            raw = json.load(fh)
        _ALPHA_PROFILES = {k: v for k, v in raw.items()
                           if not k.startswith('_')}
    return _ALPHA_PROFILES


class _SplitMap(dict):
    """H129's anti-silent-null. Records which parameters actually reached a
    split-aware polar site.

    `sp:` over `muon` was a MEASURED silent null before the plain route was
    wired: bit-identical to muon, which would have run a healthy control
    against itself and reported it as an arm. Only two sites in `optim.py`
    consult this map, and many operator variants reach neither, so membership
    in the map is not evidence that the split happened. `assert_split_fired`
    turns that into a loud failure.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.hits = set()

    def get(self, key, default=None):
        if key in self:
            self.hits.add(key)
        return super().get(key, default)


def assert_split_fired(main):
    """Raise unless every parameter `sp:` flagged actually reached a split."""
    smap = getattr(main, '_split_k', None)
    if smap is None:
        return
    missed = set(smap) - getattr(smap, 'hits', set())
    if missed:
        raise RuntimeError(
            f"sp: flagged {len(smap)} parameter(s) but {len(missed)} never "
            f"reached a split-aware polar site -- this arm is a silent null "
            f"and its number would be the control's.")


def _alpha_profile_groups(spec, model, mats, profile):
    """Split the matrix params into one param group PER ROLE, each carrying
    that role's equilibration exponent from `profile`.

    Only `equil_alpha` is set on the returned groups. Every other
    hyperparameter is left for `Muon.__init__` to fill from the single `**kw`
    passed alongside, so PyTorch gives every group an IDENTICAL lr, base_lr,
    weight_decay, momentum, side, polar route and so on -- the group split
    changes nothing but the exponent. That is what keeps an alpha-profile arm a
    controlled comparison against the scalar arm rather than a comparison
    confounded with some other hyperparameter, and it is why the `flat` profile
    reproduces the scalar `eqns:` arm bit-for-bit (checked on real tensors in
    scripts/alpha_profile_tests.py).

    ROLE is the second-to-last dotted component of the parameter name, e.g.
    blocks.3.qkv.weight -> qkv. `model.param_groups()` hands back tensors with
    no names, so the names are recovered here by identity from
    named_parameters(). An unknown profile, or a matrix whose role the profile
    does not define, is an ERROR that names what was expected -- never a silent
    fallback to some default alpha, which would be the F8 failure mode (an arm
    running a different operator than its spec string claims).
    """
    table = _alpha_profiles()
    if profile not in table:
        raise ValueError(
            f"spec {spec!r}: unknown alpha profile {profile!r}. Available "
            f"profiles are {sorted(table)}, defined in "
            f"profiles/alpha_profiles.json.")
    roles = table[profile]
    name_by_id = {id(p): n for n, p in model.named_parameters()}
    groups, order = {}, []
    for p in mats:
        name = name_by_id.get(id(p), '')
        parts = name.split('.')
        role = parts[-2] if len(parts) >= 2 else name
        if role not in roles:
            raise ValueError(
                f"spec {spec!r}: matrix parameter {name!r} has role "
                f"{role!r}, which profile {profile!r} does not define. "
                f"profiles/alpha_profiles.json must give an alpha for every "
                f"role routed to the equilibration path; it has "
                f"{sorted(roles)}.")
        if role not in groups:
            groups[role] = []
            order.append(role)
        groups[role].append(p)
    return [{'params': groups[r], 'equil_alpha': float(roles[r])}
            for r in order]


def build_opt(spec, model, lr_m, lr_a):
    if spec.startswith('wd:'):
        # H126: decoupled weight decay on the 2D matrices. Never exercised in
        # this program -- `weight_decay` existed in the optimizer but had no
        # spec prefix, so every result to date was run at exactly 0.
        #
        # It is not a generic regulariser here, it is an OPERATOR-SPECIFIC knob.
        # A Muon-family update has fixed spectral norm, so the size of the step
        # RELATIVE to the weights is lr/||W||: weight decay sets the equilibrium
        # ||W|| and therefore the effective learning rate that the matrices
        # actually experience. That is why it can matter at every horizon and
        # not only in the overfitting regime.
        #
        #   wd:<lambda>:<inner>
        #
        # wd:0 is the wiring control and reproduces the inner operator exactly
        # (optim.py guards the decay behind `if grp['weight_decay']`).
        parts = spec.split(':', 2)
        if len(parts) != 3:
            raise ValueError(f"spec {spec!r}: expected wd:<lambda>:<inner>")
        wd, inner = float(parts[1]), parts[2]
        if inner.startswith('wd:'):
            raise ValueError(f"spec {spec!r}: wd: cannot be nested.")
        if not (0.0 <= wd < 1.0):
            raise ValueError(
                f"spec {spec!r}: weight decay {wd:g} must be in [0, 1). It is "
                f"applied as p *= (1 - lr*wd) with the SCHEDULED lr, so it "
                f"decays with the cosine like AdamW's.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['weight_decay'] = wd
        return main, aux
    if spec.startswith(('wh:', 'whr:')):
        # H125: activation whitening as a COMPOSABLE prefix.
        #
        #   wh:<p>[:<lam>]:<inner>     real covariance basis
        #   whr:<p>[:<lam>]:<inner>    H127 control: same spectrum, RANDOM basis
        #
        # `white:p` / `wtr:q` (round 03) are terminal variants -- they cannot be
        # combined with the champion, so the two strongest preconditioners in
        # the program had no way to be measured together. This prefix applies
        # `M <- M @ Sd^-p` to the momentum before the inner operator sees it.
        #
        # It is the one preconditioner family that survives F56. That theorem
        # kills any full-Gram preconditioner built from M (the polar annihilates
        # it exactly); `Sd` is the layer's INPUT covariance, estimated from
        # activations, so it is not a function of M and is not annihilated. It
        # is also unreachable by the champion's row/column metric, which is
        # diagonal by construction -- experiments/whiten_headroom.py measures
        # Sigma at 0.95 off-diagonal mass on a real trajectory.
        #
        # `lam` defaults to 0.3 rather than round 03's 0.01: the screen showed
        # the useful exponent rises sharply with damping (best p was 0.2 at
        # lam=0.01 but still descending at p=1.0 for lam=0.3), because damping
        # truncates the near-null activation directions that Sd^-p would
        # otherwise amplify into the update.
        parts = spec.split(':', 3)
        rand = parts[0] == 'whr'
        if len(parts) == 4:
            p_w, lam, inner = float(parts[1]), float(parts[2]), parts[3]
        elif len(parts) == 3:
            p_w, lam, inner = float(parts[1]), 0.3, parts[2]
        else:
            raise ValueError(f"spec {spec!r}: expected wh:<p>[:<lam>]:<inner>")
        if inner.startswith(('wh:', 'whr:', 'white:', 'wtr:')):
            raise ValueError(
                f"spec {spec!r}: wh: cannot be nested or wrap a whitening "
                f"variant -- Sd^-p would be applied twice.")
        if not (0.0 <= p_w <= 3.0):
            raise ValueError(
                f"spec {spec!r}: whitening exponent p={p_w:g} must be in "
                f"[0, 3]. p=0 is the wiring control (inner operator exactly).")
        if not (0.0 < lam < 1.0):
            raise ValueError(
                f"spec {spec!r}: damping lam={lam:g} must be in (0, 1). "
                f"lam=0 removes the floor and Sd^-p can explode on a "
                f"near-singular covariance; lam=1 makes Sd = I, so the arm is "
                f"the inner operator while still calling itself wh:.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        main.whiten = WhitenState(
            model, main.param_groups[0]['params'], lam=lam, rand_basis=rand)
        for grp in main.param_groups:
            grp['wp'] = p_w
        return main, aux
    if spec.startswith('b2r:'):
        # H89: a per-ROLE EMA timescale, chosen to equalise metric jitter.
        #
        #   b2r:<qkv>:<proj>:<up>:<down>:eqns:m:ema:<alpha>
        #
        # metric_stillness.py measured a 2.4x spread in the applied metric's
        # log-jitter across roles at a single beta2 (qkv 0.00674, proj 0.00542,
        # up 0.00311, down 0.00281 at beta2=0.98), and located an interior
        # optimum in jitter near 0.0045. A global beta2 therefore puts most
        # roles off their own optimum by construction.
        #
        # Four equal values reproduce the global arm exactly, which is the
        # wiring control.
        parts = spec.split(':', 5)
        if len(parts) != 6:
            raise ValueError(
                f"spec {spec!r}: expected "
                f"b2r:<qkv>:<proj>:<up>:<down>:eqns:m:ema:<alpha>")
        bs = [float(x) for x in parts[1:5]]
        if not all(0.5 <= b < 1.0 for b in bs):
            raise ValueError(f"b2r values must be in [0.5, 1): {spec!r}")
        inner = parts[5]
        if inner.startswith(('b2r:', 'b2:', 'b2s:', 'dema:', 'gema:')):
            raise ValueError(f"b2r cannot be nested: {spec!r}")
        if not inner.startswith('eqns:m:ema:'):
            raise ValueError(
                f"spec {spec!r}: b2r: wraps eqns:m:ema:<alpha> only.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['b2r'] = bs
        return main, aux
    if spec.startswith('sp:') and len(spec.split(':', 2)) == 3:
        # H129: the fused parameter is the wrong unit to orthogonalize.
        #
        #   sp:<mode>:<inner>      mode in {r, h, g, rg, hg}
        #
        #     r   qkv -> 3 blocks     (Q | K | V)
        #     h   qkv -> 3*nh blocks  (per role AND per head)
        #     g   up  -> 2 blocks     (gated MLP: gate | value)
        #
        # F56 (a Gram built from M is annihilated by the polar), H125 (full
        # activation whitening adds nothing on top of the champion) and H127
        # (the gain is curvature content, not stillness) all say the same
        # thing: preconditioning capacity is saturated INSIDE the block. Every
        # operator this program has built is `M -> f(M)` re-weighting the
        # directions M already has. This axis instead changes which blocks
        # exist, by declining to impose one shared singular scale across maps
        # that are functionally distinct.
        #
        # Gated by experiments/split_headroom.py before any GPU was spent: the
        # role split moves the update 0.756 in normalised polar distance and
        # the head split 0.993, against ~0.1-0.2 for the champion's entire
        # intervention.
        parts = spec.split(':', 2)
        mode, inner = parts[1], parts[2]
        if mode not in ('r', 'h', 'g', 'rg', 'hg'):
            raise ValueError(f"sp mode must be one of r/h/g/rg/hg: {spec!r}")
        if inner.startswith('sp:'):
            raise ValueError(f"sp cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        nh = model.blocks[0].nh
        k_qkv = 3 * nh if 'h' in mode else (3 if 'r' in mode else 1)
        k_up = 2 if 'g' in mode else 1
        managed = {id(p) for grp in main.param_groups for p in grp['params']}
        smap = {}
        for n_, p_ in model.named_parameters():
            role = n_.split('.')[-2] if '.' in n_ else n_
            k = k_qkv if role == 'qkv' else (k_up if role == 'up' else 1)
            if k > 1:
                if id(p_) not in managed:
                    raise ValueError(
                        f"sp: {n_} is not managed by the matrix optimizer, so "
                        f"splitting it would be a silent no-op: {spec!r}")
                if p_.shape[0] % k:
                    raise ValueError(
                        f"sp: {n_} has {p_.shape[0]} rows, not divisible by "
                        f"{k}: {spec!r}")
                smap[id(p_)] = k
        if not smap:
            raise ValueError(
                f"sp:{mode} matched no parameter -- silent no-op: {spec!r}")
        main._split_k = _SplitMap(smap)
        return main, aux
    if spec.startswith('gema:') and len(spec.split(':', 2)) == 3:
        # H82: average the metric geometrically.
        #
        #   gema:<beta2>:eqns:m:ema:<alpha>
        #
        # `m . m` is positive and heavy-tailed, so an arithmetic EMA of it is
        # jumpy: one large observation moves it much further than one small
        # observation moves it back. Since H71-H81 established that what the
        # metric wants is to be STILL, the natural average of a scale -- the
        # geometric mean, i.e. the arithmetic mean of the log -- should be
        # strictly better at the same window. It is also the only average that
        # is equivariant under rescaling the statistic, which matters because
        # the units drift by orders of magnitude across a run.
        parts = spec.split(':', 2)
        b2 = float(parts[1])
        if not 0.5 <= b2 < 1.0:
            raise ValueError(f"gema beta2 must be in [0.5, 1): {spec!r}")
        inner = parts[2]
        if inner.startswith(('gema:', 'b2:', 'b2s:', 'dema:')):
            raise ValueError(f"gema cannot be nested: {spec!r}")
        if not inner.startswith('eqns:m:ema:'):
            raise ValueError(
                f"spec {spec!r}: gema: wraps eqns:m:ema:<alpha> only.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['b2'] = b2
            grp['gema'] = True
        return main, aux
    if spec.startswith('nest:') and len(spec.split(':', 2)) == 3:
        # H81: Nesterov is a lag-reducer, and this program has just measured
        # that lag-reducing hurts.
        #
        #   nest:<0|1>:<inner>      1 is Muon's default and is bit-identical
        #
        # Muon's blend is u = (1-beta^2) g + beta^2 buf, so it carries the
        # NEWEST gradient at weight 1-beta^2 = 0.0975 at beta = 0.95, while the
        # plain buffer carries it at 1-beta = 0.05. Nesterov is therefore
        # exactly a device that trades smoothness for timeliness -- twice the
        # weight on the freshest, noisiest term.
        #
        # H78 built the same trade deliberately (a double EMA cancels lag at
        # the cost of variance) and it LOST at every setting, improving
        # monotonically as it degenerated back into a plain EMA. If that result
        # is about the trade rather than about the particular filter, then
        # turning Nesterov OFF should help at a long horizon -- and it should
        # do nothing or hurt at a short one, where H64's 1,200-step sweep found
        # `nonesterov` unremarkable.
        #
        # The leaf spec `nonesterov` already exists but is a Muon-only arm; it
        # cannot be composed with the eqns family, which is why the champion
        # has never been tested without it.
        parts = spec.split(':', 2)
        if parts[1] not in ('0', '1'):
            raise ValueError(f"nest must be 0 or 1: {spec!r}")
        on = parts[1] == '1'
        inner = parts[2]
        if inner.startswith('nest:'):
            raise ValueError(f"nest cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        if not hasattr(main, 'param_groups') or 'momentum' not in main.param_groups[0]:
            raise ValueError(
                f"nest: cannot wrap {inner!r}, which is not a Muon-family arm")
        for grp in main.param_groups:
            grp['nesterov'] = on
        return main, aux
    if spec.startswith('dema:') and len(spec.split(':', 2)) == 3:
        # H78: a longer averaging window without its lag.
        #
        #   dema:<beta2>:eqns:m:ema:<alpha>
        #
        # The beta2 profile measured at 9,600 steps has an interior optimum
        # (0.95 -> 0.9617, 0.98 -> 0.9595, 0.99 -> 0.9607), so what stops the
        # window growing further is STALENESS rather than a lack of smoothing:
        # an EMA of window w lags by about w/2, and past 0.98 that lag costs
        # more than the extra averaging buys.
        #
        # A double EMA cancels the first-order lag. With `a` the EMA of the
        # signal and `b` the EMA of `a` at the same rate, both lag by ~w/2 and
        # `2a - b` lags by ~0 while keeping most of the smoothing. One extra
        # buffer, no extra matmul, and it attacks precisely the term the sweep
        # identified as binding.
        parts = spec.split(':', 2)
        b2 = float(parts[1])
        if not 0.5 <= b2 < 1.0:
            raise ValueError(f"dema beta2 must be in [0.5, 1): {spec!r}")
        inner = parts[2]
        if inner.startswith(('dema:', 'b2:', 'b2s:')):
            raise ValueError(f"dema cannot be nested: {spec!r}")
        if not inner.startswith('eqns:m:ema:'):
            raise ValueError(
                f"spec {spec!r}: dema: wraps eqns:m:ema:<alpha> only.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['b2'] = b2
            grp['dema'] = True
        return main, aux
    if spec.startswith('b2s:') and len(spec.split(':', 2)) == 3:
        # H77: hold the averaging window at constant PARAMETER MOTION rather
        # than at a constant number of steps.
        #
        #   b2s:<beta2_base>:eqns:m:ema:<alpha>
        #
        # H74/H75 measured beta2* rising with the horizon (0 at 1,200 steps,
        # 0.95 at 4,800, 0.98 at 9,600, 0.98-0.99 at 19,200 -- about 0.5% of
        # the budget above a threshold). The mechanism says the window tracks
        # how far the geometry has MOVED, and motion per step is proportional
        # to the step size, so under a decaying schedule one fixed beta2 is
        # necessarily a compromise: too long early and too short late.
        #
        # 1 - beta2(t) = (1 - beta2_base) * clamp(lr(t)/base_lr, 0.1, 1)
        #
        # `lr/base_lr` is the schedule multiplier the optimizer already
        # applies, so this needs no new state and no knowledge of the
        # schedule's shape. It is a genuinely different object from a tuned
        # constant: the constant cannot vary within a run at all.
        parts = spec.split(':', 2)
        b2 = float(parts[1])
        if not 0.5 <= b2 < 1.0:
            raise ValueError(f"b2s base must be in [0.5, 1): {spec!r}")
        inner = parts[2]
        if inner.startswith(('b2s:', 'b2:')):
            raise ValueError(f"b2s cannot be nested: {spec!r}")
        if not inner.startswith('eqns:m:ema:'):
            raise ValueError(
                f"spec {spec!r}: b2s: wraps eqns:m:ema:<alpha> only, for the "
                f"same reason b2: does -- src='g' reads a buffer advanced at "
                f"the module constant.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['b2'] = b2
            grp['b2_sched'] = True
        return main, aux
    if spec.startswith('agc:') and len(spec.split(':', 2)) == 3:
        # H119: agreement-gated step control. agc:0 is the untouched operator.
        #
        #   agc:<gamma>:<inner>
        #
        # Targets the biggest measured inefficiency in the program: retention
        # falls to 0.35-0.38 over 280-step windows against a random-walk floor
        # of 0.333, so almost all directed motion cancels. Retention varies only
        # 1.23x across the spectrum, so the cancellation is near-isotropic and
        # per-direction reweighting cannot reach it -- the lever is WHEN to
        # step, not which directions to favour.
        #
        # The gate is CENTRED on a running mean of cos(o_t, o_{t-1}), so it is
        # mean-neutral and cannot act as a disguised learning rate. That matters
        # because five static rescalings have washed out with horizon (H64, H66,
        # H69, H89, H92c); a closed-loop controller responds to the trajectory,
        # so the cosine schedule has nothing to absorb.
        parts = spec.split(':', 2)
        gam = float(parts[1])
        if not -2.0 <= gam <= 2.0:
            raise ValueError(f"agc gamma must be in [-2, 2]: {spec!r}")
        inner = parts[2]
        if inner.startswith('agc:'):
            raise ValueError(f"agc cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['agc'] = gam
        return main, aux

    if spec.startswith('ws:') and len(spec.split(':', 2)) == 3:
        # H116: warm-start the Newton-Schulz iterate with the PREVIOUS polar.
        #
        #   ws:<lam>:<inner>        lam = 0 is the untouched operator
        #
        # The iteration needs k steps because M/||M||_F has singular values
        # spread over orders of magnitude. A previous polar factor has all of
        # them exactly 1, and M moves slowly, so its singular vectors are nearly
        # aligned with the current ones. Blending it into the iterate pulls the
        # spectrum toward 1 along the directions that matter, for one add.
        #
        # Same move that produced every win here -- exploit what changes slowly
        # -- applied to the one part of the step that has never been treated
        # that way. The polar is ~45% of the step, so a step saved is worth more
        # than anything left on the metric.
        parts = spec.split(':', 2)
        lam = float(parts[1])
        if not 0.0 <= lam <= 2.0:
            raise ValueError(
                f"ws lam must be in [0, 2]: {spec!r}. Above 2 the blend is "
                f"dominated by the stale factor and the iterate stops tracking "
                f"the current momentum at all.")
        inner = parts[2]
        if inner.startswith('ws:'):
            raise ValueError(f"ws cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            if lam and grp.get('equil_polar') != 'ns':
                raise ValueError(
                    f"spec {spec!r}: ws: warm-starts the NS iterate and this "
                    f"arm does not run it.")
            grp['wlam'] = lam
        return main, aux

    if spec.startswith('shr:') and len(spec.split(':', 2)) == 3:
        # H115: rescale the polar's normaliser by a CONSTANT. shr:1 is identity.
        #
        #   shr:<s>:<inner>     divide by s*||M||_F instead of ||M||_F
        #
        # The NS iteration is a spectral cutoff at 1/A, A = a1^k, which is why
        # each step toward the true polar factor trains worse (F79) -- it lowers
        # the cutoff and amplifies more of the spectrum's noise floor. ||M||_F
        # bounds sigma_max very loosely, so the iteration starts well inside its
        # basin and that slack is a free parameter: dividing by s*||M||_F moves
        # the cutoff to s/A, CONTINUOUSLY, where k offered only 41/141/485.
        #
        # s < 1 is the valuable direction -- cutoffs between ns4 and ns5 while
        # still paying only ns4's four steps.
        parts = spec.split(':', 2)
        s_ = float(parts[1])
        if not 0.2 <= s_ <= 5.0:
            raise ValueError(
                f"shr must be in [0.2, 5]: {spec!r}. Below 0.2 the spectral-norm "
                f"floor binds on every matrix and the knob stops doing anything; "
                f"above 5 the cutoff is past ns1 and no direction is lifted.")
        inner = parts[2]
        if inner.startswith('shr:'):
            raise ValueError(f"shr cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            if s_ != 1.0 and grp.get('equil_polar') != 'ns':
                raise ValueError(
                    f"spec {spec!r}: shr: rescales the NS-quintic's normaliser "
                    f"and this arm does not use it.")
            grp['shr'] = s_
        return main, aux

    if spec.startswith('sec:') and len(spec.split(':', 2)) == 3:
        # H112: build the metric from a long-baseline SECANT rather than from
        # the gradient's second moment. `sec:0:` is the untouched operator.
        #
        #   sec:<0|1>:<inner>       requires mp:<k> with k >= 2
        #
        # E[m^2] is a gradient SCALE. The secant y = grad(w1) - grad(w0) ~ H s
        # measures actual curvature, and ||y_i||/||s_i|| is Barzilai-Borwein's
        # quantity resolved per row. It is normally useless under stochastic
        # gradients because one-step y is dominated by minibatch noise -- which
        # is exactly what mp:<k> fixes, by giving the estimate a 32-step
        # baseline over a momentum that is already smoothed.
        parts = spec.split(':', 2)
        if parts[1] not in ('0', '1'):
            raise ValueError(f"sec must be 0 or 1: {spec!r}")
        on = parts[1] == '1'
        inner = parts[2]
        if inner.startswith('sec:'):
            raise ValueError(f"sec cannot be nested: {spec!r}")
        if on and not inner.startswith('mp:'):
            raise ValueError(
                f"spec {spec!r}: sec: needs mp:<k> to supply its baseline. A "
                f"one-step secant is noise, not curvature.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['sec'] = on
        return main, aux

    if spec.startswith('qc:') and len(spec.split(':', 4)) == 5:
        # H109: set the quintic's three coefficients directly.
        #
        #   qc:<a>:<b>:<c>:<inner>
        #
        # H107 identified the polar's currency as total amplification of the
        # bottom of the spectrum, A = a1^k, with an interior optimum near 140:
        # Jordan k=5 (A=485) worse, k=4 (A=141) best, k=3 (A=41) worse, cubic
        # k=6 (A=11) far worse. The obvious way to exploit that is to reach
        # A ~ 140 in FEWER matmuls with a steeper polynomial.
        #
        # experiments/amplification.py searched the admissible set -- positive
        # on (0,1], orbit bounded by Jordan's own ceiling -- and found the
        # limit is about a1 = 4.25, not the 5.2 that would buy A = 140 in nine
        # matmuls. It also showed WHY Jordan sits at 3.4445: imposing a fixed
        # point at 1 caps the slope at 2.75, so the quintic buys its
        # amplification by giving the fixed point up, which is precisely F74's
        # period-4 orbit seen from the design side.
        #
        # So the deployable question is narrower than "beat Jordan": at nine
        # matmuls, does a1 = 4.25 (A = 77) beat Jordan's k=3 (A = 41), and how
        # close does it come to Jordan's k=4 (A = 141) at 12?
        parts = spec.split(':', 4)
        coeffs = tuple(float(x) for x in parts[1:4])
        inner = parts[4]
        if inner.startswith('qc:'):
            raise ValueError(f"qc cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            if grp.get('equil_polar') != 'ns':
                raise ValueError(
                    f"spec {spec!r}: qc: sets the NS-quintic's coefficients "
                    f"and this arm does not use it.")
            grp['ns_coeffs'] = coeffs
        return main, aux

    if spec.startswith('cub:') and len(spec.split(':', 2)) == 3:
        # H107: run the polar with the DEGREE-3 iteration instead of the
        # quintic. `cub:0:` is the untouched operator.
        #
        #   cub:<0|1>:<inner>
        #
        # The quintic costs three matmuls per step (X@X^T, A@A, B@X); the cubic
        # costs two. At equal step count that is 2/3 of the polar, and the
        # polar is ~45% of this model's step -- the largest cost lever left.
        #
        # Loss-side justification is F79: four independent routes to a MORE
        # accurate polar factor all train WORSE, and H95 found the
        # compute-matched optimum stops the iteration at 3-4 steps rather than
        # 5. The operator is already being deliberately halted short of
        # convergence, so paying a higher polynomial degree for faster
        # convergence is buying the one thing measured not to help.
        parts = spec.split(':', 2)
        if parts[1] not in ('0', '1'):
            raise ValueError(f"cub must be 0 or 1: {spec!r}")
        on = parts[1] == '1'
        inner = parts[2]
        if inner.startswith('cub:'):
            raise ValueError(f"cub cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            if on and grp.get('equil_polar') != 'ns':
                raise ValueError(
                    f"spec {spec!r}: cub: replaces the NS-quintic route only.")
            grp['polar_deg'] = 3 if on else 5
        return main, aux

    if spec.startswith('sm:') and len(spec.split(':', 2)) == 3:
        # H106: the ORDER of the moment the metric is built from.
        #
        #   sm:<p>:<inner>            p = 2 is the untouched operator
        #
        # Every arm in this program reads the row/column profile off E[m^2].
        # The choice has never been varied. What the metric needs is a summary
        # of "how large is this row", and the moment order decides which
        # entries set that summary: high p follows the row's largest entries,
        # low p weights them evenly.
        #
        # The prediction is directional and comes from H82, which replaced the
        # arithmetic mean by a geometric one -- much LESS tail-sensitive -- and
        # lost. If tail sensitivity is load-bearing, pushing the same lever the
        # other way (p > 2) should help.
        #
        # The exponent is rescaled to 2*alpha/p so d keeps its units and this
        # axis is not confounded with alpha, which H30 and H105 both pin at
        # 0.75. And mp:<k> is what makes it affordable at all -- the statistic
        # is read every k steps, so its cost is amortised away.
        parts = spec.split(':', 2)
        p_ = float(parts[1])
        if not 0.5 <= p_ <= 8.0:
            raise ValueError(
                f"sm p must be in [0.5, 8]: {spec!r}. Below 0.5 the statistic "
                f"stops resembling a scale; above 8 it is the row maximum in "
                f"all but name and underflows in float32.")
        inner = parts[2]
        if inner.startswith('sm:'):
            raise ValueError(f"sm cannot be nested: {spec!r}")
        if p_ != 2.0 and 'eqns:' not in inner and 'equil' not in inner:
            raise ValueError(
                f"spec {spec!r}: sm: sets the moment of an equilibration "
                f"statistic and {inner!r} builds none.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['sm_p'] = p_
        return main, aux

    if spec.startswith('mp:') and len(spec.split(':', 2)) == 3:
        # H101: refresh the equilibration metric every <k> steps, not every one.
        #
        #   mp:<k>:<inner>             k = 1 is the untouched operator
        #
        # H100 established that the whole family is 1.20x muon's per-step cost
        # for a 1.12x step ratio, so RC is underwater and essentially all the
        # remaining headroom is in the PRICE. experiments/equil_cost.py prices
        # the metric block at ~2.0 ms of a ~25.6 ms step: two reductions, an
        # m x n materialisation of r*c/vbar, and an m x n transcendental.
        #
        # It is being recomputed every step for a statistic the champion
        # deliberately smooths to a ~50-step timescale. `vm` still advances
        # every step, so this samples the same trajectory on a coarser grid
        # rather than following a different one.
        #
        # The trade is quantified in advance, which is the point. H91 measured
        # the cost of concentrating the metric's motion into rarer, larger
        # jumps at +0.0002..+0.0004. Muon's measured curve gives 0.0638 of loss
        # per e-fold of compute, so a 5% saving is worth ~0.0031 -- roughly ten
        # times what the staircase should cost. If it comes out otherwise, the
        # deadband analogy is wrong and that is worth knowing too.
        parts = spec.split(':', 2)
        tok = parts[1]
        # `mp:32s:` staggers the refresh phase across matrices, `mp:32:` does
        # not. A suffix rather than a second prefix, so the two cannot be
        # composed into a spec that means nothing.
        stagger = tok.endswith('s')
        k = int(tok[:-1] if stagger else tok)
        if k < 1:
            raise ValueError(f"mp period must be >= 1: {spec!r}")
        inner = parts[2]
        if inner.startswith('mp:'):
            raise ValueError(f"mp cannot be nested: {spec!r}")
        if k > 1 and 'eqns:' not in inner and 'equil' not in inner:
            raise ValueError(
                f"spec {spec!r}: mp: refreshes an equilibration metric and "
                f"{inner!r} builds none.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['mp_period'] = k
            grp['mp_stagger'] = stagger
        return main, aux

    if spec.startswith('mcm:') and len(spec.split(':', 2)) == 3:
        # H93: metric-consistent momentum. `mcm:0:` is the untouched operator.
        #
        #   mcm:<0|1>:<inner>
        #
        # See Muon._equil for the derivation. In one line: the standard form
        # divides the accumulated momentum by TODAY's diagonal, so it rescales
        # the entire gradient history by the metric's step-to-step ratio every
        # step; accumulating g/d as it arrives does not. The difference IS the
        # metric's drift, which makes this the same fact as the champion seen
        # from the other side -- and gives it a falsifiable prediction that a
        # mere win would not: beta2* must weaken.
        parts = spec.split(':', 2)
        if parts[1] not in ('0', '1'):
            raise ValueError(f"mcm must be 0 or 1: {spec!r}")
        on = parts[1] == '1'
        inner = parts[2]
        if inner.startswith('mcm:'):
            raise ValueError(f"mcm cannot be nested: {spec!r}")
        if on and 'eqns:' not in inner and 'equil' not in inner:
            raise ValueError(
                f"spec {spec!r}: mcm: needs an equilibration metric to be "
                f"consistent WITH, and {inner!r} builds none.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['mcm'] = on
        return main, aux

    if spec.startswith('db:') and len(spec.split(':', 2)) == 3:
        # H91: a deadband on the metric -- hold it fixed until the candidate
        # has moved more than <tau> in log units, then take the move in full.
        #
        #   db:<tau>:<inner>           tau = 0 is the untouched operator
        #
        # This is the experiment that separates the program's two readings of
        # the calibration curve. Both explain its interior optimum:
        #
        #   (a) jitter is simply the thing, and the metric wants ~0.0045 of it
        #   (b) the rising LEFT arm is the cost of LAG -- an EMA can only buy
        #       stillness by tracking worse, so the curve is a tradeoff, not a
        #       preference for a particular amount of rattle
        #
        # Every metric tested so far confounds them, because an EMA damps drift
        # and rattle by the same factor. A deadband does not: inside the band
        # jitter is exactly zero, outside it tracking is undiminished. So it
        # can reach the far left of the curve WITHOUT the lag, and the two
        # readings predict opposite outcomes there -- (a) says it loses like W
        # did, (b) says it wins.
        #
        # The motivation is theoretical, not just diagnostic. Read as
        # time-varying mirror descent, the regret penalty is the metric's TOTAL
        # VARIATION, which telescopes under monotone drift and accumulates only
        # under oscillation. That already explains the horizon law -- total
        # variation is jitter x steps, so the tolerable jitter falls as
        # 1/horizon, and beta2*'s window is indeed a fixed fraction of the
        # budget. A deadband attacks the oscillation term directly.
        parts = spec.split(':', 2)
        tau = float(parts[1])
        if tau < 0:
            raise ValueError(
                f"db tau must be >= 0: {spec!r}. The band is |log(d/d_held)| "
                f"< tau and a negative width has no meaning.")
        if tau > 1.0:
            raise ValueError(
                f"db tau must be <= 1: {spec!r}. tau = 1 is a factor-of-e "
                f"band; above that the metric is effectively frozen at its "
                f"first value, which H86 already measured as a loss.")
        inner = parts[2]
        if inner.startswith('db:'):
            raise ValueError(f"db cannot be nested: {spec!r}")
        if 'eqns:' not in inner and 'equil' not in inner:
            raise ValueError(
                f"spec {spec!r}: db: acts on the equilibration metric, and "
                f"{inner!r} does not build one.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['db_tau'] = tau
        return main, aux

    if spec.startswith('pn:') and len(spec.split(':', 2)) == 3:
        # H90: smooth the divisor NS5 uses to enter its basin.
        #
        #   pn:<beta>:<inner>          beta = 0 is the untouched operator
        #
        # Every result in this program's metric line came from holding the
        # PRECONDITIONER still while leaving the signal fresh. This is the one
        # channel that argument has never reached, and it is not a rescale:
        # F74 measured the composed 5-step quintic's gain curve to be
        # LOG-PERIODIC in sigma/||M||_F -- a comb of period 2.15 decades
        # swinging 0.68..1.13 -- so the divisor sets which branch of that comb
        # every singular direction lands on.
        #
        # ||M||_F is not still. Measured per-step log-jitter, blocks.3, steps
        # 600-1200 of the champion (experiments/polar_norm_jitter.py):
        #
        #     up 0.0046   down 0.0059   proj 0.0085   qkv 0.0164
        #
        # which the comb converts into a 0.0008..0.0030 jitter in each
        # direction's gain, purely from the divisor moving. For scale, the
        # METRIC's jitter at the champion's beta2 is 0.0045, and taking it
        # there from 0.0099 was worth 1.05x.
        #
        # NS5 is exactly scale-invariant in its input, so this CANNOT be
        # emulated by pre-scaling -- the normaliser has to be passed in, which
        # is why ns_quintic grew an `nrm` argument that defaults to None and
        # evaluates the original expression when it is.
        parts = spec.split(':', 2)
        b = float(parts[1])
        if not 0.0 <= b < 1.0:
            raise ValueError(
                f"pn beta must be in [0, 1): {spec!r}. beta = 1 never updates, "
                f"so the divisor would freeze at its first value and the "
                f"iterate would leave the quintic's basin as ||M|| drifts.")
        inner = parts[2]
        if inner.startswith('pn:'):
            raise ValueError(f"pn cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            if b and grp.get('equil_polar') != 'ns':
                raise ValueError(
                    f"spec {spec!r}: pn: only reaches the NS-quintic route. "
                    f"The exact-SVD polar has no normalisation to smooth.")
            grp['pn_beta'] = b
        return main, aux

    if spec.startswith('b2:') and len(spec.split(':', 2)) == 3:
        # H72: the EMA timescale of the equilibration statistic.
        #
        #   b2:<beta2>:eqns:m:ema:<alpha>
        #
        # F2X2_BETA2 = 0.95 is inherited from Adam's beta2, has been a module
        # constant in optim.py since round 21, and no spec could reach it -- so
        # it has never been swept. That is the same situation H66 found for the
        # per-layer exponent, and it matters now for a specific reason: `ema`
        # stopped being a losing arm. At 4,800 steps eqns:m:ema:0.75 beats
        # eqns:m:inst:0.75 by -0.00267 at t = -16.42, reversing R38-L's
        # 1,200-step verdict that "the statistic wants to be current".
        #
        # A statistic that wins BY averaging has a timescale, and 0.95 is a
        # 20-step window borrowed from a different algorithm. At 4,800 steps
        # there is no reason the right window is 20.
        #
        # Restricted to src='m', mem='ema'. src='g' reads the `v` buffer that
        # _advance_v advances at F2X2_BETA2, so changing beta2 there would
        # desynchronise the bias correction from the accumulator. Refusing is
        # better than silently correcting with the wrong constant.
        parts = spec.split(':', 2)
        b2 = float(parts[1])
        if not 0.5 <= b2 < 1.0:
            raise ValueError(
                f"b2 must be in [0.5, 1): {spec!r}. beta2 = 1 never forgets and "
                f"the bias correction 1 - beta2**t is identically zero.")
        inner = parts[2]
        if inner.startswith('b2:'):
            raise ValueError(f"b2 cannot be nested: {spec!r}")
        if not inner.startswith('eqns:m:ema:'):
            raise ValueError(
                f"spec {spec!r}: b2: wraps eqns:m:ema:<alpha> only. src='g' "
                f"reads a buffer advanced at the module constant, so a "
                f"different beta2 there would desynchronise the bias "
                f"correction. Write b2:<beta2>:eqns:m:ema:<alpha>.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['b2'] = b2
        return main, aux
    if spec.startswith('rs:'):
        # H69: a free step multiplier per ROLE, as a composable prefix.
        #
        #   rs:<qkv>:<proj>:<up>:<down>:<inner>
        #
        # rs:1:1:1:1:<inner> is bit-identical to <inner>.
        #
        # Why four numbers instead of another one-parameter family: three
        # stages converged on the same direction and none could express it.
        # H66 found Muon's exponent wants to be flatter (p=0 beats p=0.5 by
        # -0.00136 at t=-2.90, replicated on fresh seeds); H67 found boosting
        # proj and down helps; both amount to shrinking `up` relative to
        # `proj`/`down`. An exponent ties all four roles to one number and
        # cannot say that. This can.
        #
        # The obvious risk is four free parameters and a small effect, i.e.
        # exactly the selection inflation that H66's own p=-0.5 arm fell to.
        # It is handled by protocol, not by hope: every factor is screened one
        # at a time on a common lr, and any combination that survives is
        # re-measured on seeds it did not select.
        parts = spec.split(':', 5)
        if len(parts) != 6:
            raise ValueError(
                f"spec {spec!r}: expected rs:<qkv>:<proj>:<up>:<down>:<inner>")
        fs = [float(x) for x in parts[1:5]]
        if not all(0.05 <= f <= 20.0 for f in fs):
            raise ValueError(f"rs factors must be in [0.05, 20]: {spec!r}")
        inner = parts[5]
        if inner.startswith('rs:'):
            raise ValueError(f"rs cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        if not hasattr(main, 'param_groups') or 'momentum' not in main.param_groups[0]:
            raise ValueError(
                f"rs: cannot wrap {inner!r}, which is not a Muon-family arm")
        for grp in main.param_groups:
            grp['rs'] = fs
        return main, aux
    if spec.startswith('wr:') and len(spec.split(':', 2)) == 3:
        # H67: multiply the step of the residual-WRITING matrices, as a
        # composable prefix.
        #
        #   wr:<f>:<inner>     scale *= f  for every matrix with dout <= din
        #
        # On this architecture that predicate selects exactly proj (384x384)
        # and down (384x1024) -- the two roles that write into the residual
        # stream, and the two Muon's clamp pins to 1.0, giving them the
        # SMALLEST scale of any role.
        #
        # It exists because H66 needs a control. H66 found lower exponents
        # better, and decomposing its best arm shows why: going p=0.5 -> -0.5
        # leaves qkv and up almost unchanged (0.0208/0.0277 -> 0.0277/0.0208)
        # and multiplies proj and down by 4. But every low-p arm also ran at a
        # ~4x larger learning rate, which raises the matrix step relative to the
        # FIXED aux AdamW as well. Those two explanations are confounded in
        # H66 and this separates them: wr: moves proj and down alone, at Muon's
        # own lr, with the aux optimiser untouched.
        #
        # f = 1.0 skips the multiply outright, so it is bit-identical.
        parts = spec.split(':', 2)
        f = float(parts[1])
        if not 0.1 <= f <= 10.0:
            raise ValueError(f"wr f must be in [0.1, 10]: {spec!r}")
        inner = parts[2]
        if inner.startswith('wr:'):
            raise ValueError(f"wr cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        if not hasattr(main, 'param_groups') or 'momentum' not in main.param_groups[0]:
            raise ValueError(
                f"wr: cannot wrap {inner!r}, which is not a Muon-family arm")
        for grp in main.param_groups:
            grp['wr_f'] = f
        return main, aux
    if spec.startswith(('sc:', 'scu:')) and len(spec.split(':', 2)) == 3:
        # H66: the exponent of Muon's static per-layer scale, as a composable
        # prefix.
        #
        #   sc:<p>:<inner>    scale = max(1, dout/din) ** p    (Muon's clamp)
        #   scu:<p>:<inner>   scale = (dout/din) ** p          (no clamp)
        #
        # sc:0.5 is Muon exactly. This quantity has been hardcoded at both
        # application sites since round 00, so no spec could reach it and it has
        # never been swept -- while H5 put Muon's whole advantage over Adam in
        # the effective per-layer step size, 1/sqrt(fan_in). The founding result
        # points at the one number that was never a variable.
        #
        # p only matters through the SPREAD across roles, since a common factor
        # is absorbed by the learning rate the sweep tunes per arm. The spread
        # at each p, for this model's four roles:
        #
        #   p     qkv(3.0)  proj(1.0)  up(5.33)  down(0.375)
        #   0.0     1.00      1.00       1.00      1.00        no per-layer scale
        #   0.5     1.73      1.00       2.31      1.00        Muon
        #   1.0     3.00      1.00       5.33      1.00
        #
        # and unclamped at p=0.5 `down` becomes 0.61 instead of 1.00, which is
        # the only thing the clamp does on this architecture: it pins `down`
        # to `proj` rather than letting it take a smaller step.
        parts = spec.split(':', 2)
        p = float(parts[1])
        if not -1.0 <= p <= 2.0:
            raise ValueError(f"sc p must be in [-1, 2]: {spec!r}")
        inner = parts[2]
        if inner.startswith(('sc:', 'scu:')):
            raise ValueError(f"sc cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        if not hasattr(main, 'param_groups') or 'momentum' not in main.param_groups[0]:
            raise ValueError(
                f"sc: cannot wrap {inner!r}, which is not a Muon-family arm")
        for grp in main.param_groups:
            grp['sc_p'] = p
            grp['sc_clamp'] = spec.startswith('sc:')
        return main, aux
    if spec.startswith('xl:') and len(spec.split(':', 2)) == 3:
        # H65: pool the residual-axis equilibration scale ACROSS DEPTH, as a
        # composable prefix.
        #
        #   xl:<lam>:<inner>      lam = 0 is the inner arm, exactly
        #
        # The 6 matrices of a role are the same map at different depths and
        # their SHORT axis is the shared residual stream, so RC currently makes
        # up to 12 independent noisy estimates of one object.
        # experiments/residual_shared.py measured how much they agree BEFORE
        # this was written: Spearman +0.35 (read) and +0.25 to +0.33 (write)
        # across depth, rising over training, with read-vs-write at +0.02.
        #
        # Restricted to `eqns:m:inst:<alpha>` on purpose. The pool recomputes
        # the Nesterov blend non-destructively and squares it, which reproduces
        # `base` only for src='m', mem='inst'. Rather than silently pool the
        # wrong statistic for src='g'/'w' or mem='ema', it refuses -- an arm
        # whose name promises a change it did not make is worse than no arm.
        parts = spec.split(':', 2)
        lam = float(parts[1])
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"xl lam must be in [0, 1]: {spec!r}")
        inner = parts[2]
        if inner.startswith('xl:'):
            raise ValueError(f"xl cannot be nested: {spec!r}")
        if not inner.startswith('eqns:m:inst:'):
            raise ValueError(
                f"spec {spec!r}: xl: wraps eqns:m:inst:<alpha> only. The depth "
                f"pool recomputes the Nesterov blend and squares it, which is "
                f"`base` for src='m', mem='inst' and nothing else. Write "
                f"xl:<lam>:eqns:m:inst:<alpha>.")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['xl_lam'] = lam
        return main, aux
    if spec.startswith('mom:') and len(spec.split(':', 2)) == 3:
        # H64: the momentum coefficient, as a COMPOSABLE PREFIX.
        #
        #   mom:<beta>:<inner spec>
        #
        # The two-part form `mom:<beta>` is the pre-existing leaf spec and is
        # left untouched below; this branch fires only when an inner spec is
        # supplied, so every spec string that parsed before still parses to the
        # identical optimizer.
        #
        # Why it has to compose. beta = 0.95 is inherited from Muon and has
        # never been measured on anything else: the ledger holds 146 `mom` rows
        # and ZERO of them carry an equilibration arm. Muon and RC may not want
        # the same amount of averaging, and which way that goes is mechanism.
        # If RC works by suppressing noisy rows it is a denoiser, momentum is
        # also a denoiser, the two are substitutes, and RC should want LESS
        # averaging. If RC is a geometry correction the two are orthogonal and
        # the optimum should not move. That makes this an independent second
        # reading of the same question H62 asks with batch size.
        #
        # Recursion rather than another parser branch, exactly as `plt:` does,
        # so it composes with every arm this file can build without duplicating
        # their parsing.
        parts = spec.split(':', 2)
        beta = float(parts[1])
        if not 0.0 <= beta < 1.0:
            raise ValueError(
                f"mom beta must be in [0, 1): {spec!r}. beta = 1 never forgets "
                f"and the Nesterov blend degenerates.")
        inner = parts[2]
        if inner.startswith('mom:'):
            raise ValueError(f"mom cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        if not hasattr(main, 'param_groups') or 'momentum' not in main.param_groups[0]:
            # AdamW has no `momentum` group key; silently writing one would
            # produce an arm whose name promises a change it never made.
            raise ValueError(
                f"mom: cannot wrap {inner!r}, which is not a Muon-family arm")
        for grp in main.param_groups:
            grp['momentum'] = beta
        return main, aux
    if spec.startswith('plt:'):
        # H43: adaptive per-layer step size, as a COMPOSABLE PREFIX.
        #
        #   plt:<gamma>[:<inner spec>]     inner defaults to plain muon
        #
        # Handled by recursion rather than by another parser branch, so it
        # composes with every arm this file can already build -- muon, RC,
        # eqblk, anything -- without duplicating a line of their parsing, and
        # so gamma = 0 reproduces the inner arm EXACTLY rather than
        # approximately.
        #
        # It is worth testing because it is the one channel every oracle bound
        # here is blind to. Those oracles fit preconditioners applied inside
        # the polar, and the polar normalises scalars away, so a per-layer
        # multiplier on the finished update cannot be bounded by them. H5
        # located Muon's advantage over Adam in exactly this quantity.
        parts = spec.split(':', 2)
        gamma = float(parts[1])
        if not 0.0 <= gamma <= 2.0:
            raise ValueError(f"plt gamma must be in [0, 2]: {spec!r}")
        inner = parts[2] if len(parts) == 3 else 'muon'
        if inner.startswith('plt:'):
            raise ValueError(f"plt cannot be nested: {spec!r}")
        main, aux = build_opt(inner, model, lr_m, lr_a)
        for grp in main.param_groups:
            grp['trust_gamma'] = gamma
        return main, aux

    mats, others = model.param_groups()
    aux = torch.optim.AdamW(others, lr=lr_a, betas=(0.9, 0.95), weight_decay=0.0)
    if spec == 'adamw':
        main = torch.optim.AdamW(mats, lr=lr_m, betas=(0.9, 0.95), weight_decay=0.0)
    else:
        kw = dict(lr=lr_m, momentum=0.95, nesterov=True)
        if spec in ('muon', 'preorth', 'polaronly', 'nsf32', 'shuffle'):
            kw['variant'] = spec if spec != 'muon' else 'muon'
        elif spec.split(':')[0] in ('reten', 'retlag', 'lagctl', 'eqreten'):
            # H35: allocate the step by MEASURED RETENTION rather than by
            # singular value. F59 found rho -- the fraction of a direction's
            # spent budget that survives as net displacement -- is nearly flat
            # (1.23x) where sigma spans 11.76x, and the H35 derivation makes
            # the optimal gain proportional to rho.
            #
            #   reten:<gamma>[:<beta>]           gain rho^gamma on muon
            #   eqreten:<alpha>:<gamma>[:<beta>] the same, on the eqns winner
            #   retlag:[<beta>]                  use A = EMA(polar) directly
            #   lagctl:[<beta>]                  matched control, polar LAST
            #
            # gamma = 0 is the WIRING CONTROL and must reproduce muon exactly;
            # gamma = -1 is the FALSIFIER, whose predicted sign is negative.
            # An arm family with no arm predicted to lose is not a test, and
            # this program has been burned by shipping exactly that.
            head, *rest = spec.split(':')
            # `fast` is a keyword token, not positional, so it composes with
            # the optional beta in either order: reten:1:fast and
            # reten:1:0.9:fast both parse. It means "build (A^T A)^{gamma/2}
            # the cheap way": the exact matmul identity at gamma = 2, and the
            # same eigh in float32 rather than float64 everywhere else. So
            # every gamma is legal on this route and no gamma silently falls
            # back to something slower than advertised -- the float32 eigh IS
            # the advertised route for gamma != 2.
            route = 'eigh'
            if 'fast' in rest:
                route = 'fast'
                rest = [t for t in rest if t != 'fast']
            # `snorm` swaps WHICH norm the arm holds fixed. The default holds
            # the Frobenius norm, so the arm redistributes a fixed budget --
            # but concentrating a fixed budget onto fewer directions raises
            # the SPECTRAL norm, measured at 1.24-1.51x for gamma = +1 and up
            # to 10.74x for gamma = -1, and the spectral norm is the one Muon
            # exists to control. `snorm` instead scales the eigenvalue profile
            # so its largest entry is 1, which holds the maximum step in any
            # direction and lets the total budget fall. Both are confounded,
            # in opposite directions, and that is the point of running both.
            norm = 'fro'
            if 'snorm' in rest:
                norm = 'snorm'
                rest = [t for t in rest if t != 'snorm']
            # `edge` changes what the operator does where retention is
            # UNDEFINED rather than merely small. A^T A on a (384, 1024)
            # matrix is 1024x1024 with rank at most 384, so 640 of its
            # eigenvalues are structurally zero, while the smallest REAL
            # rho measured is 0.3987 -- so the 1e-2 clamp never binds on a
            # real direction and binds on every structural null. It is an
            # undeclared hyperparameter, not a numerical guard, and it
            # decides the arm: at gamma = -1 it hands 640 empty directions
            # a gain of 100 and 99.97% of the update energy lands there,
            # while at gamma = +1 it discards 40% of muon's update (muon
            # itself puts 39.89% of its energy in that subspace). `edge`
            # clamps instead at the smallest rho the spectrum ITSELF
            # contains, extending the profile by continuity rather than by
            # a constant. Neither `fro` nor `snorm` repairs this: they
            # rescale the profile but preserve its ordering.
            null = 'clamp'
            if 'edge' in rest:
                null = 'edge'
                rest = [t for t in rest if t != 'edge']
            if head == 'eqreten':
                if len(rest) not in (2, 3):
                    raise ValueError(
                        f"spec {spec!r}: expected eqreten:<alpha>:<gamma>"
                        f"[:<beta>], e.g. eqreten:0.75:1.")
                kw.update(variant='equil', equil_src='m', equil_mem='inst',
                          equil_polar='ns', equil_alpha=float(rest[0]),
                          mode='power', p=0.0, lam_scale=0.0)
                gamma, beta_rest = float(rest[1]), rest[2:]
                mode = 'shape'
            elif head == 'reten':
                if len(rest) not in (1, 2):
                    raise ValueError(
                        f"spec {spec!r}: expected reten:<gamma>[:<beta>], "
                        f"e.g. reten:1 or reten:-1:0.9.")
                gamma, beta_rest = float(rest[0]), rest[1:]
                mode = 'shape'
            else:
                if len(rest) > 1:
                    raise ValueError(
                        f"spec {spec!r}: expected {head}:[<beta>], e.g. "
                        f"{head} or {head}:0.9.")
                gamma, beta_rest = 0.0, rest
                mode = 'lag' if head == 'retlag' else 'lagctl'
            # 0.958 is 1 - 1/24, the window F59 actually measured retention
            # over. It is a MEASURED prior rather than a tuned default: over
            # 280 steps retention collapses to 0.356-0.384 against a floor of
            # 0.333, so at long horizons there is no structure left to weight
            # by. Recorded here because a hyperparameter with a measurement
            # behind it should say so.
            beta = float(beta_rest[0]) if beta_rest else 0.958
            if not 0.0 <= beta < 1.0:
                raise ValueError(
                    f"spec {spec!r}: reten beta must be in [0, 1), not {beta}.")
            kw.update(reten_gamma=gamma, reten_beta=beta, reten_mode=mode,
                      reten_route=route, reten_norm=norm, reten_null=null)
            if route == 'fast' and mode != 'shape':
                raise ValueError(
                    f"spec {spec!r}: the fast route is a way of building "
                    f"(A^T A)^(gamma/2), and {mode!r} never builds it. "
                    f"Silently accepting the token would report a cost "
                    f"saving on a path that has no eigh to save.")
            for tok, val in (('snorm', norm == 'snorm'),
                             ('edge', null == 'edge')):
                if val and mode != 'shape':
                    raise ValueError(
                        f"spec {spec!r}: {tok} acts on the eigenvalue "
                        f"profile of (A^T A)^(gamma/2), and {mode!r} never "
                        f"builds one.")
                if val and route == 'fast' and gamma == 2.0:
                    # The fast route's whole saving at gamma = 2 is that
                    # (A^T A)^1 needs no decomposition -- but then there is
                    # no eigenvalue profile in hand, so snorm has nothing to
                    # divide by its maximum and keep has no way to tell a
                    # structural null direction from a real one. Recovering
                    # either costs exactly the decomposition the route exists
                    # to avoid. Refuse rather than quietly run the eigh under
                    # a name that promises it was skipped.
                    raise ValueError(
                        f"spec {spec!r}: {tok} needs the eigenvalue profile "
                        f"and the fast route at gamma = 2 never computes "
                        f"one. Use reten:2:{tok} (eigh), or drop {tok}.")
        elif spec.startswith('mom:'):
            # Muon's momentum coefficient, swept. 0.95 is inherited, not
            # measured. If orthogonalisation amplifies the noise-dominated
            # tail of the spectrum, Muon should want *more* averaging than a
            # method that leaves the tail small.
            kw['momentum'] = float(spec.split(':')[1])
        elif spec.startswith('nonest'):
            kw['nesterov'] = False
        elif spec.startswith('ns:'):
            # Muon with a non-default Newton-Schulz step count. Only useful
            # under a compute budget: fewer steps is a cheaper, worse
            # orthogonalisation, and the question is where that trade turns.
            kw.update(variant='muon', ns_steps=int(spec.split(':')[1]))
        elif spec.startswith('nsf32:'):
            kw.update(variant='nsf32', ns_steps=int(spec.split(':')[1]))
        elif spec.startswith('shape:'):
            _, mode, p, lam = spec.split(':')
            kw.update(variant='shape', mode=mode, p=float(p), lam_scale=float(lam))
        elif spec.startswith('ashape:'):
            # H24: shape ADAM'S RMS-normalised update a = m_hat/(sqrt(v_hat)+eps)
            # by the spectral exponent, instead of shaping the momentum. src='a'
            # is the hypothesis; src='m' shapes the Nesterov blend itself and is
            # the WIRING CONTROL -- it must reproduce shape:<mode>:<p>:<lam> bit
            # for bit. `src` is validated because a spec string that silently
            # parses into the wrong operator has burned this program twice
            # before (AGENTS.md): a bad src must raise, not run a plausible-
            # looking arm. mode/p/lam mean exactly what they mean for 'shape'.
            _, src, mode, p, lam = spec.split(':')
            if src not in ('a', 'm'):
                raise ValueError(
                    f"spec {spec!r}: ashape source must be 'a' (Adam's update "
                    f"m_hat/(sqrt(v_hat)+eps)) or 'm' (the Nesterov blend, the "
                    f"wiring control), not {src!r}. Expected "
                    f"ashape:<a|m>:<mode>:<p>:<lam>, e.g. ashape:a:power:-0.1:0.")
            kw.update(variant='ashape', ashape_src=src, mode=mode,
                      p=float(p), lam_scale=float(lam))
        elif spec.startswith('frame:'):
            # H26: sweep the WHITENING STRENGTH beta of the FRAME-FORMING INPUT,
            #   Psi_beta = polar( m_hat / (v_hat^(beta/2) + eps) ),
            # so beta=0 is Muon's frame and beta=1 is AdamZ's. The gain curve is
            # still `shape`'s (mode/p/lam), which puts Muon at frame:0:power:0:0
            # and AdamZ at frame:1:power:0:0 -- the two published endpoints --
            # and makes the whole (beta, p) grid a single operator.
            #
            # NAMED 'frame', NOT 'white': `white:`/`wtr:` are ALREADY the
            # covariance-whitening families A/B of round 03 (below), and they
            # whiten by the gradient second-moment Sd^-p in FEATURE space, not
            # by the elementwise v_hat. Reusing the prefix would have shadowed
            # them in this if/elif chain -- caught only because the collision
            # was checked before running. That is the F8/F21 failure mode.
            #
            # beta is validated to [0, 2]: the interesting range is [0, 1], and
            # over-whitening is a legitimate probe, but a NEGATIVE beta would
            # amplify high-variance coordinates before orthogonalising, which is
            # a different hypothesis and must be asked for deliberately rather
            # than arrived at by a typo.
            _, beta, mode, p, lam = spec.split(':')
            beta = float(beta)
            if not 0.0 <= beta <= 2.0:
                raise ValueError(
                    f"spec {spec!r}: whitening strength beta must lie in [0, 2] "
                    f"(0 = Muon's frame, 1 = AdamZ's full whitening), got "
                    f"{beta}. Expected frame:<beta>:<mode>:<p>:<lam>, e.g. "
                    f"frame:0.5:power:0:0.")
            kw.update(variant='frame', frame_beta=beta, mode=mode,
                      p=float(p), lam_scale=float(lam))
        elif spec.startswith('vsplit:'):
            # H27: split the second moment into its RANK-1 part and the
            # elementwise residual, and orthogonalise each separately.
            #
            # If v factors as v_ij ~ r_i c_j then m/sqrt(v) is exactly the
            # two-sided diagonal scaling diag(r)^-1/2 m diag(c)^-1/2, i.e.
            # row/column equilibration before orthogonalisation -- a far more
            # interpretable object than "elementwise whitening", and one that
            # needs only n+m state instead of n*m. scripts/rank1_vhat.py
            # measured that fit on REAL gradients at pooled R^2 = 0.91
            # (log-optimal) / 0.89 (deployable Adafactor form), so the split
            # is a real decomposition here, not a formality.
            #
            #   r1   -> x = m_hat / (sqrt(r1(v_hat)) + eps)      rank-1 alone
            #   res  -> x = m_hat / (sqrt(v_hat/r1(v_hat)) + eps)  residual alone
            #   full -> x = m_hat / (sqrt(v_hat) + eps)          BOTH; this is
            #           the WIRING CONTROL and must reproduce ashape:a exactly.
            #
            # Because sqrt(v) = sqrt(r1) * sqrt(v/r1), the r1 and res
            # denominators multiply back to full's, so the three arms are a
            # genuine factorisation rather than three unrelated operators.
            _, part, mode, p, lam = spec.split(':')
            if part not in ('r1', 'res', 'full'):
                raise ValueError(
                    f"spec {spec!r}: vsplit part must be 'r1' (rank-1 "
                    f"row/column part), 'res' (elementwise residual) or "
                    f"'full' (both, the wiring control), not {part!r}. "
                    f"Expected vsplit:<r1|res|full>:<mode>:<p>:<lam>, e.g. "
                    f"vsplit:r1:power:0:0.")
            kw.update(variant='vsplit', vsplit_part=part, mode=mode,
                      p=float(p), lam_scale=float(lam))
        elif spec.startswith('equil:'):
            # H28: H27 says the frame gain is carried by v's rank-1 part, i.e.
            # the operator is row/column equilibration before the polar step.
            # This asks where the equilibrating scales have to COME FROM.
            #
            #   src 'g' -> row/col means of the gradient's second moment
            #   src 'm' -> row/col means of the momentum matrix itself
            #   mem 'ema'  -> beta2 EMA, bias-corrected (n+m persistent state)
            #   mem 'inst' -> this step only (NO persistent state at all)
            #
            # equil:g:ema is the WIRING CONTROL: bit-exact against vsplit:r1.
            # equil:m:inst is MuonEq (2603.28254) mode RC up to a positive
            # scalar, so it prices published prior art on this harness -- and
            # since shaped() takes an EXACT SVD, a win there cannot be
            # explained by their finite-step Newton-Schulz mechanism.
            _, src, mem, mode, p, lam = spec.split(':')
            if src not in ('g', 'm'):
                raise ValueError(
                    f"spec {spec!r}: equil src must be 'g' (gradient second "
                    f"moment, Adam's statistic) or 'm' (the momentum matrix "
                    f"itself, MuonEq's statistic), not {src!r}. Expected "
                    f"equil:<g|m>:<ema|inst>:<mode>:<p>:<lam>, e.g. "
                    f"equil:g:ema:power:0:0.")
            if mem not in ('ema', 'inst'):
                raise ValueError(
                    f"spec {spec!r}: equil mem must be 'ema' (beta2 running "
                    f"average) or 'inst' (this step only, stateless), not "
                    f"{mem!r}. Expected equil:<g|m>:<ema|inst>:<mode>:<p>:"
                    f"<lam>, e.g. equil:g:ema:power:0:0.")
            kw.update(variant='equil', equil_src=src, equil_mem=mem,
                      mode=mode, p=float(p), lam_scale=float(lam))
        elif spec.startswith('eqa:'):
            # H30: sweep the EXPONENT on the row/column scales.
            #
            #   eqa:<src>:<mem>:<alpha>:<mode>:<p>:<lam>
            #
            # The operator is polar( m / (r_i c_j / mean)^alpha ), so alpha is
            # the strength of the equilibration:
            #   alpha = 0    -> Muon exactly (no rescale at all)
            #   alpha = 1/8  -> MALT's exponent (2608.05088)
            #   alpha = 1/2  -> Adam-before-polar / MuonEq / Muon2-F: the value
            #                   every published method uses, because it falls
            #                   out of `1/sqrt(v)` rather than being chosen.
            #
            # F40 established the rank-1 row/column factor carries ~all of the
            # frame gain, so alpha is the one scalar knob on the whole effect.
            # No one has swept it: MALT fixes 1/8 from a curvature argument,
            # everyone else inherits 1/2 from Adam's square root. alpha > 1/2
            # ("over-equilibration") has no published occupant at all.
            #
            # eqa:<src>:<mem>:0.5 is the WIRING CONTROL: it must be bit-exact
            # against equil:<src>:<mem>, which is why _equil takes alpha as a
            # parameter rather than this being a separate code path.
            #
            # H32 appends an OPTIONAL 8th field, `side`, defaulting to 'rc'.
            # F57 proves the row and column scales are structurally different
            # operations -- the column scale is a right-preconditioner and
            # leaves the update's column space exactly invariant, the row
            # scale is a left-preconditioner and moves it. 'r' and 'c' run
            # them separately. The default keeps every eqa: row already in the
            # ledger byte-identical; scripts/side_wiring.py checks that.
            #
            # H29 appends TWO more, `K` and `beta`, defaulting to 1 and 0.5 --
            # Aurora's iteration (2606.27715) on the EXACT-SVD route. K1
            # predicts this route is where the axis is NULL, because Aurora's
            # stated mechanism is polar approximation error and an exact SVD
            # has none, so the eqa:/eqm: K arms are the control against which
            # the eqns: K arms are read. That control only exists if K is
            # reachable from both routes, which is why it is wired here too.
            # Nine fields were a ValueError before this, so no existing string
            # changes meaning; scripts/kaxis_wiring.py checks that.
            _, src, mem, alpha, mode, p, lam, *rest = spec.split(':')
            side = rest[0] if rest else 'rc'
            if len(rest) > 3 or side not in ('rc', 'r', 'c'):
                raise ValueError(
                    f"spec {spec!r}: eqa side must be 'rc', 'r' or 'c', not "
                    f"{side!r}. Expected eqa:<g|m>:<ema|inst>:<alpha>:<mode>:"
                    f"<p>:<lam>[:<side>[:<K>[:<beta>]]], e.g. "
                    f"eqa:m:inst:0.5:power:0:0:r.")
            kk, beta_k = _equil_k(
                spec, 'eqa', rest[1:],
                'eqa:<g|m>:<ema|inst>:<alpha>:<mode>:<p>:<lam>'
                '[:<side>[:<K>[:<beta>]]], e.g. '
                'eqa:m:inst:0.5:power:0:0:rc:2:0.5')
            if src not in ('g', 'm'):
                raise ValueError(
                    f"spec {spec!r}: eqa src must be 'g' or 'm', not {src!r}. "
                    f"Expected eqa:<g|m>:<ema|inst>:<alpha>:<mode>:<p>:<lam>, "
                    f"e.g. eqa:m:inst:0.5:power:0:0.")
            if mem not in ('ema', 'inst'):
                raise ValueError(
                    f"spec {spec!r}: eqa mem must be 'ema' or 'inst', not "
                    f"{mem!r}. Expected eqa:<g|m>:<ema|inst>:<alpha>:<mode>:"
                    f"<p>:<lam>, e.g. eqa:m:inst:0.5:power:0:0.")
            kw.update(variant='equil', equil_src=src, equil_mem=mem,
                      equil_alpha=float(alpha), mode=mode, p=float(p),
                      lam_scale=float(lam), equil_side=side,
                      equil_k=kk, equil_beta=beta_k)
        elif spec.startswith('eqm:'):
            # H31: the falsifier for F39-F42. Same diagonal, applied INSIDE the
            # polar step, OUTSIDE it, or both:
            #
            #   eqm:m:inst:0.5:0    == eqa:m:inst:0.5  (bit-exact)  -- frame
            #   eqm:m:inst:0:0.5    D_r^-1/2 polar(M) D_c^-1/2      -- per-neuron lr
            #   eqm:m:inst:0.5:0.5  MALT's structure (2608.05088)
            #   eqm:m:inst:0:0      Muon's direction (both rescales off)
            #
            # F39-F42 have shown the operator, the elementwise structure, the
            # source and the memory are all removable, and concluded the effect
            # is a change of FRAME. That conclusion has never been tested
            # against the obvious alternative -- that the diagonal is just a
            # per-row/per-column learning rate and the polar step's position
            # relative to it is irrelevant. This spec is that test, and the two
            # single-sided arms differ in ONE thing only.
            # H36 appends an OPTIONAL 9th field, the norm the outer factor is
            # grafted on: 'fro' (default, and what every existing eqm: row in
            # the ledger used), 'spec', or 'mag'. It is optional precisely so
            # that every 8-field spec already written down keeps parsing and
            # keeps meaning exactly what it meant.
            #
            # H29 appends an OPTIONAL 10th and 11th, `K` and `beta` --
            # Aurora's iteration count and damping, defaulting to 1 and 0.5.
            # They sit AFTER `graft` because `graft` was already positional
            # there, so reaching K on this route means writing the graft you
            # already had (`eqm:m:inst:0.5:0:power:0:0:fro:2:0.5`). That is
            # ugly and it is deliberate: inventing a keyword token here would
            # give eqm: a different K syntax from eqa:/eqns:, and one axis
            # with three spellings is how a spec string comes to mean
            # something different depending on which branch parsed it. Ten
            # fields raised before this, so nothing already written moves.
            parts = spec.split(':')
            if len(parts) == 8:
                parts = parts + ['fro']
            if not 9 <= len(parts) <= 11:
                raise ValueError(
                    f"spec {spec!r}: eqm takes 8 to 11 fields, got "
                    f"{len(parts)}. Expected eqm:<g|m>:<ema|inst>:<a_in>:"
                    f"<a_out>:<mode>:<p>:<lam>[:<fro|spec|mag>[:<K>[:<beta>]]].")
            _, src, mem, a_in, a_out, mode, p, lam, graft, *rest = parts
            if src not in ('g', 'm'):
                raise ValueError(
                    f"spec {spec!r}: eqm src must be 'g' or 'm', not {src!r}. "
                    f"Expected eqm:<g|m>:<ema|inst>:<a_in>:<a_out>:<mode>:"
                    f"<p>:<lam>, e.g. eqm:m:inst:0.5:0:power:0:0.")
            if mem not in ('ema', 'inst'):
                raise ValueError(
                    f"spec {spec!r}: eqm mem must be 'ema' or 'inst', not "
                    f"{mem!r}. Expected eqm:<g|m>:<ema|inst>:<a_in>:<a_out>:"
                    f"<mode>:<p>:<lam>, e.g. eqm:m:inst:0.5:0:power:0:0.")
            if graft not in ('fro', 'spec', 'mag'):
                # Checked BEFORE K, because `graft` is positional: a 10-field
                # eqm: string that skipped the graft and wrote K in its slot
                # must be told it dropped a field, not handed a confusing
                # complaint that its graft is not an integer.
                raise ValueError(
                    f"spec {spec!r}: eqm graft must be 'fro', 'spec' or "
                    f"'mag', not {graft!r}.")
            kk, beta_k = _equil_k(
                spec, 'eqm', rest,
                'eqm:<g|m>:<ema|inst>:<a_in>:<a_out>:<mode>:<p>:<lam>'
                '[:<fro|spec|mag>[:<K>[:<beta>]]], e.g. '
                'eqm:m:inst:0.5:0:power:0:0:fro:2:0.5')
            kw.update(variant='equil', equil_src=src, equil_mem=mem,
                      equil_alpha=float(a_in), equil_out=float(a_out),
                      mode=mode, p=float(p), lam_scale=float(lam),
                      equil_graft=graft, equil_k=kk, equil_beta=beta_k)
        elif spec.startswith('eqwg:'):
            # H41: precondition by the WEIGHT Gram.
            #
            #   eqwg:<alpha>[:<period>]
            #
            # Survives the polar because W's singular subspaces are not M's,
            # which is exactly the gap the invariance theorem leaves open. The
            # period amortises the eigendecomposition; W moves by O(lr) per
            # step, so its Gram is smooth by construction and staleness here is
            # not the staleness R38-L refuted for derivative statistics.
            parts = spec.split(':')
            if len(parts) not in (2, 3):
                raise ValueError(
                    f"eqwg takes alpha and an optional period: {spec!r}")
            per = int(parts[2]) if len(parts) == 3 else 1
            if per < 1:
                raise ValueError(f"eqwg period must be >= 1: {spec!r}")
            kw.update(variant='eqwg', equil_alpha=float(parts[1]),
                      equil_wg_period=per)
        elif spec.startswith('eqblk:'):
            # H40: the block-diagonal row preconditioner.
            #
            #   eqblk:<k>:<alpha>
            #
            # A separate variant rather than another token on `eqns:` because
            # it is a different KIND of operator -- a block matrix multiply,
            # not a diagonal divide -- and keeping it out of the eqns parser
            # means no existing spec string can change meaning.
            #
            # Motivated by the polar invariance theorem: the FULL row Gram is
            # provably a no-op inside the polar, so the only way to use second
            # moments across rows is to use them incompletely. k = 1 is RC's
            # row side and k = dout is exactly Muon; everything between is
            # unexplored, and `scripts/frame_displacement.py` prices it at
            # 0.08-0.20 overlap with RC, i.e. close to orthogonal to the
            # incumbent.
            parts = spec.split(':')
            if len(parts) not in (3, 4):
                raise ValueError(
                    f"eqblk takes k, alpha and an optional side: {spec!r}")
            k = -1 if parts[1] == 'full' else int(parts[1])
            if k == 0 or k < -1:
                raise ValueError(f"eqblk block size must be >= 1: {spec!r}")
            side = parts[3] if len(parts) == 4 else 'rc'
            if side not in ('rc', 'r'):
                raise ValueError(
                    f"eqblk side must be 'rc' or 'r': {spec!r}")
            kw.update(variant='eqblk', equil_blk=k, equil_side=side,
                      equil_alpha=float(parts[2]))
        elif spec.startswith('eqns:'):
            # H34: the same equilibration, but through Muon's own quintic
            # instead of an exact SVD.
            #
            #   eqns:<src>:<mem>:<alpha>[:<side>[:<K>[:<beta>]]]
            #        with order-free ns<k>, q<idx>, or pe<k> keyword tokens
            #
            # `side` is H32's knob and DEFAULTS to 'rc', so every eqns: row
            # already in the ledger parses to exactly the same kwargs it did
            # before the field existed. 'r' keeps only the row scale, 'c' only
            # the column scale. F57 proves these are structurally different
            # operations rather than two halves of one.
            #
            # `K` and `beta` are H29's axis -- Aurora's iteration count
            # (2606.27715) and its damping. Both default to the pre-H29
            # behaviour (K = 1, a single rescale and a single polar step), so
            # every 4- and 5-field eqns: string in the ledger is untouched.
            # K sits AFTER side because the NS route is the one H29's K2/K3
            # predict on, and side is the field that was already there; beta
            # sits last because Aurora never varies it.
            #
            # Every equil:/eqa:/eqm: row in the ledger costs ~400 s against
            # muon's ~25 s, because shaped() takes a full SVD. That was
            # deliberate -- it is what lets equil:m:inst exclude MuonEq's
            # finite-step Newton-Schulz mechanism -- but it means the frame
            # gain has never been measured on a route anyone would deploy.
            #
            # alpha = 0 is the WIRING CONTROL: the rescale becomes the
            # identity, so the operator is ns_quintic(m_hat) and must match
            # `muon` in DIRECTION. Not bitwise: ns_quintic casts to bf16
            # BEFORE it normalises, so scaling its input by the bias
            # correction changes the rounding of the input itself. That is a
            # property of Muon's own kernel, not of this spec, and pretending
            # otherwise would make the control a lie rather than a check.
            #
            # H37 adds the OPTIONAL `ns<k>` KEYWORD token -- the quintic's step
            # count, which is Muon's `ns:<k>` axis and was reachable only from
            # the `muon`/`nsf32` heads. F73 measured K = 2 gaining on the exact
            # route and losing on this one, and the only surviving account is
            # that Aurora's diagonal is updated from the row norms of a polar
            # output that F72 measured 0.20 relF from the true factor. Testing
            # that means varying the accuracy of THIS route's polar step, which
            # is what `ns<k>` does. It is stripped BEFORE the positional parse,
            # so it composes with `side` and `K` in either order; see
            # `_equil_ns` for why it cannot collide with a spec string already
            # in the ledger. It is deliberately NOT offered on eqa:/eqm:/equil:
            # -- those reach their polar through an exact SVD, which has no
            # step count, so a token that parsed there would name a knob that
            # does nothing.
            # H38 adds the OPTIONAL `pe<k>` KEYWORD token on the same route and
            # by the same mechanics -- but it names the POLYNOMIAL, not the
            # step count. F74 killed H37's lever by measuring that Jordan's
            # quintic has no fixed point at 1: its iterates fall onto a
            # period-4 orbit and relF plateaus at 0.2136, so `ns<k>` cannot
            # buy polar accuracy at any k. Polar Express (arXiv:2505.16932)
            # solves a per-step minimax problem over the shrinking singular
            # value interval and does converge, at the same quintic degree and
            # therefore the same cost. It is stripped alongside `ns<k>` and
            # before the positional parse, so it is order-free against `side`
            # and `K` too. The two tokens are MUTUALLY EXCLUSIVE -- see below.
            #
            # R38F's OPTIONAL `q<idx>` token asks the question those accuracy
            # studies expose: whether Jordan's three coefficients are right
            # for LOSS rather than for polar approximation. It selects one
            # stability-screened triple from
            # results/r38f_quintic_candidates.json, and composes with ns<k> so
            # coefficient shape and iteration count remain separate axes.
            # `_equil_q` claims every q-prefixed field before the positional
            # parse, including malformed ones, and records why that cannot
            # collide with a ledger string.
            _, src, mem, alpha, *rest = spec.split(':')
            rest, ns_coeffs = _equil_q(
                spec, 'eqns', rest,
                'eqns:<g|m>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]]'
                '[:q<idx>][:ns<k>], e.g. eqns:m:inst:0.5:q0 or '
                'eqns:m:inst:0.5:rc:2:0.5:q10:ns8')
            rest, ns_steps = _equil_ns(
                spec, 'eqns', rest,
                'eqns:<g|m>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]]'
                '[:ns<k>][:q<idx>], e.g. eqns:m:inst:0.5:ns8:q0 or '
                'eqns:m:inst:0.5:rc:2:0.5:q10:ns8')
            rest, pe_steps = _equil_pe(
                spec, 'eqns', rest,
                'eqns:<g|m>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]][:pe<k>]'
                ', e.g. eqns:m:inst:0.5:pe8 or eqns:m:inst:0.5:rc:2:0.5:pe8')
            rest, wbeta = _equil_w(
                spec, 'eqns', rest,
                'eqns:<g|m|w>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]]'
                '[:w<beta>], e.g. eqns:m:inst:0.75:w0.5 or '
                'eqns:m:inst:0.75:rc:w-0.5')
            rest, ms_b3 = _equil_ms(
                spec, 'eqns', rest,
                'eqns:<g|m|w>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]]'
                '[:ms<beta3>], e.g. eqns:m:ema:0.75:ms0.99 or '
                'eqns:m:ema:0.75:rc:ms0.995')
            rest, snr_gamma = _equil_snr(
                spec, 'eqns', rest,
                'eqns:<g|m|w>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]]'
                '[:snr<gamma>], e.g. eqns:m:ema:0.75:snr0.25 or '
                'eqns:m:ema:0.75:rc:snr-0.25')
            rest, sub_lam = _equil_sub(
                spec, 'eqns', rest,
                'eqns:<g|m|w>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]]'
                '[:sub<lam>], e.g. eqns:m:ema:0.75:sub1 or '
                'eqns:m:ema:0.75:rc:sub0.5')
            rest, stu_theta = _equil_act(
                spec, 'eqns', rest,
                'eqns:<g|m|w>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]]'
                '[:stu<theta>], e.g. eqns:m:ema:0.75:stu-0.333')
            if ns_steps is not None and pe_steps is not None:
                # Refused rather than resolved by precedence. `ns_steps` is not
                # read at all on the Polar Express route, so a spec carrying
                # both would name a step count that does nothing -- the same
                # class of lie as a spec that names 5 steps and runs 8, which
                # is F8.
                raise ValueError(
                    f"spec {spec!r}: eqns takes `ns<k>` OR `pe<k>`, not both. "
                    f"They name different polynomials, not two settings of "
                    f"one: ns<k> is Jordan's fixed quintic k times, pe<k> is "
                    f"Polar Express's per-step minimax schedule (2505.16932) "
                    f"for k steps, which does not read ns_steps at all. Write "
                    f"the one you mean.")
            if ns_coeffs is not None and pe_steps is not None:
                # q<idx> selects coefficients for the fixed-coefficient
                # quintic. Polar Express supplies a different triple at every
                # step and never reads ns_coeffs, so accepting both would make
                # the q token a silent no-op -- precisely the F8 failure mode.
                raise ValueError(
                    f"spec {spec!r}: eqns takes `q<idx>` OR `pe<k>`, not "
                    f"both. q<idx> selects a fixed quintic from "
                    f"results/r38f_quintic_candidates.json; pe<k> selects "
                    f"Polar Express's per-step schedule and never reads "
                    f"ns_coeffs. Write the operator you mean.")
            side = rest[0] if rest else 'rc'
            if side not in ('rc', 'r', 'c'):
                raise ValueError(
                    f"spec {spec!r}: eqns side must be 'rc', 'r' or 'c', not "
                    f"{side!r}. Expected eqns:<g|m>:<ema|inst>:<alpha>"
                    f"[:<side>[:<K>[:<beta>]]], e.g. eqns:m:inst:0.5:r.")
            if len(rest) > 3:
                raise ValueError(
                    f"spec {spec!r}: too many fields. Expected "
                    f"eqns:<g|m>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]].")
            kk, beta_k = _equil_k(
                spec, 'eqns', rest[1:],
                'eqns:<g|m>:<ema|inst>:<alpha>[:<side>[:<K>[:<beta>]]], e.g. '
                'eqns:m:inst:0.75:rc:2:0.5')
            if src not in ('g', 'm', 'w'):
                raise ValueError(
                    f"spec {spec!r}: eqns src must be 'g', 'm' or 'w', not "
                    f"{src!r}. Expected eqns:<g|m|w>:<ema|inst>:<alpha>, e.g. "
                    f"eqns:m:inst:0.5.")
            if mem not in ('ema', 'inst'):
                raise ValueError(
                    f"spec {spec!r}: eqns mem must be 'ema' or 'inst', not "
                    f"{mem!r}. Expected eqns:<g|m|w>:<ema|inst>:<alpha>, e.g. "
                    f"eqns:m:inst:0.5.")
            if src == 'w' and mem != 'inst':
                # `mem` selects how a SAMPLED statistic is smoothed over time.
                # The weights are not sampled -- there is exactly one W per
                # step -- so `w:ema` names a smoothing that the code does not
                # and cannot perform. Accepting it would put a spec string in
                # the ledger whose `ema` field changed nothing, which is the
                # F8 failure mode this route already refuses `p` for. Write
                # `w:inst`, which is what any `w` arm actually runs.
                raise ValueError(
                    f"spec {spec!r}: eqns src 'w' requires mem 'inst', not "
                    f"{mem!r}. The weight matrix is not a sampled statistic, "
                    f"so there is no second moment to average and 'ema' would "
                    f"be a silent no-op. Write eqns:w:inst:<alpha>.")
            if src == 'w' and wbeta != 0.0:
                # Both terms would read W, so the pair (alpha, beta) would only
                # ever act through alpha + beta -- two named axes collapsing to
                # one number, and a ledger in which two different spec strings
                # denote the same operator. The COMBINATION arm this token
                # exists for is a derivative source plus a weight term; write
                # `eqns:m:inst:<alpha>:w<beta>`.
                raise ValueError(
                    f"spec {spec!r}: eqns src 'w' cannot also carry a "
                    f"w<beta> token -- both diagonals would be built from the "
                    f"weights, so only alpha + beta = "
                    f"{float(alpha) + wbeta:g} would be identifiable. Use "
                    f"src 'm' or 'g' for the combination arm, or drop the "
                    f"token for the pure weight frame.")
            if src == 'w' and snr_gamma != 0.0:
                # The gate is EMA[m^2]/EMA[g^2], a property of the DERIVATIVE.
                # With src 'w' the diagonal it multiplies is built from the
                # weights, so the spec would name one object and gate it by a
                # statistic of another -- and `base` would carry w^2 while the
                # numerator of the ratio came from the momentum, which is not
                # a ratio of anything. Refused rather than silently mixed.
                raise ValueError(
                    f"spec {spec!r}: eqns src 'w' cannot carry an snr<gamma> "
                    f"token -- the reliability gate is EMA[m^2]/EMA[g^2], a "
                    f"property of the derivative, and there is no weight "
                    f"analogue of it. Use src 'm'.")
            if snr_gamma != 0.0 and (src != 'm' or mem != 'ema'):
                # The gate's numerator IS `base`, and `base` is only
                # EMA_b2[m*m] on the src='m'/mem='ema' path. On src='g' the
                # numerator would BE the denominator's statistic (ratio
                # identically ~1 up to the b2 mismatch, a no-op token); on
                # mem='inst' it would be an instantaneous m^2 divided by an
                # AVERAGED g^2, so the ratio would read the momentum's own
                # jitter as unreliability. Both are spec strings that mean
                # something other than what they say.
                raise ValueError(
                    f"spec {spec!r}: eqns snr<gamma> requires src 'm' and mem "
                    f"'ema', not {src!r}/{mem!r}. The gate is the ratio of "
                    f"EMA_b2[m^2] to EMA_b2[g^2] at a MATCHED window; with "
                    f"src 'g' the two are the same statistic and the token is "
                    f"a no-op, and with mem 'inst' the numerator is not "
                    f"averaged at all.")
            if ms_b3 != 0.0 and (src != 'm' or mem != 'ema'):
                # The buffer replaces what gets SQUARED into `vm`, and `vm` is
                # only reached on the src='m'/mem='ema' path. On src='g' the
                # metric is Adam's own second moment and never squares a first
                # moment at all, so the token would name a buffer that is built
                # and never read; on mem='inst' the metric is an instantaneous
                # square with no EMA to feed. Both are spec strings that mean
                # something other than what they say -- the F8 failure mode.
                raise ValueError(
                    f"spec {spec!r}: eqns ms<beta3> requires src 'm' and mem "
                    f"'ema', not {src!r}/{mem!r}. The token replaces the first "
                    f"moment that is SQUARED into the metric EMA, and only "
                    f"m/ema squares one.")
            if sub_lam != 0.0 and (src != 'm' or mem != 'ema'):
                # The subtraction cancels the bias of ONE specific estimator:
                # `base` = EMA_b2[m*m], whose noise floor is k*sigma^2 because
                # m is a first moment. Only the src='m'/mem='ema' path builds
                # that. On src='g' the metric IS EMA_b2[g*g], so `vg` is the
                # same statistic and vm - k vg would subtract a quantity from
                # itself -- a rescale by (1-k), invisible to the scale-free
                # polar, i.e. a silent no-op. On mem='inst' the numerator is a
                # single m^2 with no averaging, so the subtraction would be
                # differencing an unaveraged square against an averaged one
                # and the residual would be dominated by the numerator's own
                # jitter rather than by the signal. Both are spec strings that
                # mean something other than what they say -- F8's failure mode.
                raise ValueError(
                    f"spec {spec!r}: eqns sub<lam> requires src 'm' and mem "
                    f"'ema', not {src!r}/{mem!r}. The token cancels the noise "
                    f"floor of EMA_b2[m^2] using EMA_b2[g^2] at a MATCHED "
                    f"window; with src 'g' those are the same statistic and "
                    f"the subtraction is a scalar rescale the polar cannot "
                    f"see, and with mem 'inst' the minuend is not averaged.")
            if sub_lam != 0.0 and snr_gamma != 0.0:
                # Refused rather than composed. Both tokens act on exactly the
                # same pair of buffers and both change how steeply the metric
                # depends on per-row SNR -- snr<gamma> by reweighting a ratio,
                # sub<lam> by cancelling a floor. Run together, a win could not
                # be attributed to either, and the two are being compared
                # PRECISELY to find out which route to the axis is better.
                raise ValueError(
                    f"spec {spec!r}: eqns takes `snr<gamma>` OR `sub<lam>`, "
                    f"not both. They are two routes to the same axis -- how "
                    f"steeply the metric depends on per-row SNR -- built from "
                    f"the same two buffers, so together they are not "
                    f"separately identifiable. Write the one you mean.")
            if stu_theta is not None and (src != 'm' and src != 'g'):
                # The sufficient-statistic identity being exploited is
                # E[G_ij^2] ~ BT * E[delta_i^2] E[x_j^2] -- a statement about
                # the GRADIENT's second moment, inherited by the momentum's
                # because m is a linear filter of g. It says nothing whatever
                # about W, so on src='w' the arm would replace a weight-derived
                # profile with a gradient-derived one while still calling
                # itself `w`: a spec that names one statistic and applies
                # another, which is F8's failure mode.
                raise ValueError(
                    f"spec {spec!r}: eqns stu<theta> requires src 'm' or 'g', "
                    f"not {src!r}. The rank-1 identity it rests on is a fact "
                    f"about the gradient's second moment; with src 'w' the "
                    f"profile would silently stop being weight-derived.")
            if stu_theta is not None and sub_lam != 0.0:
                # `act` REPLACES r and c wholesale; sub<lam> and snr<gamma>
                # both transform the r and c that the collapsed path built.
                # Composed, the later token would operate on a profile whose
                # noise floor is not the one its algebra assumes -- sub's k
                # is the variance gain of the COLLAPSED estimator, and it is
                # simply the wrong constant for this one.
                raise ValueError(
                    f"spec {spec!r}: eqns stu<theta> cannot be combined with "
                    f"sub<lam>. sub subtracts a multiple of k*vg from r and c "
                    f"to cancel a NOISE FLOOR, and its constant k is the "
                    f"variance gain of the collapsed estimator; applied to a "
                    f"profile already reweighted by sigma^(2 theta) it is "
                    f"simply the wrong constant. snr<gamma> composes fine and "
                    f"is deliberately allowed -- gamma moves SNR steepness, "
                    f"theta moves studentisation, and they are the two "
                    f"independent exponents of the same closed form.")
            # No mode/p/lam on this route, and that is enforced rather than
            # documented: a quintic computes the p = 0 polar factor and
            # nothing else, so accepting `p` here would silently run a
            # DIFFERENT operator than the spec string claims. That exact
            # class of bug cost this program F8.
            kw.update(variant='equil', equil_src=src, equil_mem=mem,
                      equil_alpha=float(alpha), equil_polar='ns',
                      equil_side=side, equil_k=kk, equil_beta=beta_k,
                      equil_wbeta=wbeta, equil_snr=snr_gamma,
                      equil_ms=ms_b3, equil_sub=sub_lam,
                      equil_act=(0.0 if stu_theta is None else stu_theta),
                      mode='power', p=0.0, lam_scale=0.0)
            if stu_theta is not None:
                # Built HERE rather than in Muon because the hooks live on the
                # model, which the optimizer never sees. Constructed only when
                # the token is present, so no existing eqns: row pays for a
                # forward/backward hook it does not read.
                kw['actstat'] = ActStats(model, mats, beta=F2X2_ACT_BETA)
            if ns_steps is not None:
                # Written ONLY when the token is present. With it absent `kw`
                # carries no ns_steps at all and the group takes Muon's own
                # default of 5 -- the same object, built by the same call, that
                # every eqns: row in results/ledger.jsonl was built by.
                kw['ns_steps'] = ns_steps
            if ns_coeffs is not None:
                # Same absent-token contract as ns<k>: old arms do not get an
                # explicit copy of Jordan's numbers. They reach Muon's actual
                # NS_QUINTIC default object; only q<idx> writes this key.
                kw['ns_coeffs'] = ns_coeffs
            if pe_steps is not None:
                # Same contract: absent means the key is never written, so
                # `_equil` does not reach the polar_express branch at all and
                # the ledger's rows run the identical sequence of tensor ops.
                # `ns_steps` is deliberately left alone here -- it is unread on
                # this route, and writing PE's step count into it would put the
                # same number in two places with two meanings.
                kw['equil_pe_steps'] = pe_steps
        elif spec.startswith('eqpm:'):
            # F119: per-MATRIX equilibration. `eqns:` runs one scalar alpha on
            # every matrix; this names a PROFILE that gives a different alpha
            # to each matrix ROLE, so a study can ask whether the frame gain
            # wants a different exponent on (say) the MLP down-projection than
            # on qkv, at a MATCHED mean alpha.
            #
            #   eqpm:<g|m>:<ema|inst>:<profile>[:<side>]
            #
            # It is the per-matrix twin of `eqns:<g|m>:<ema|inst>:<alpha>
            # [:<side>]`: the SAME NS-quintic route (equil_polar='ns',
            # power:0:0) and the SAME src/mem/side knobs, with the scalar alpha
            # replaced by a per-role table from profiles/alpha_profiles.json.
            # The `flat` profile is one alpha on every role, so it is the same
            # operator as the scalar arm at that alpha -- scripts/
            # alpha_profile_tests.py pins that equality on real tensors, which
            # is the check that proves the multi-group machinery adds nothing.
            #
            # A NEW HEAD, not a token on eqns:, and on purpose. The alpha field
            # of eqns: is a decimal literal; a profile is a NAME, and making
            # one positional field sometimes a float and sometimes a lookup key
            # is exactly the "one field, two meanings" ambiguity this file
            # rejects for ns<k>/pe<k>. A fresh head also makes bit-exactness
            # of every eqns: row in results/ledger.jsonl a matter of
            # CONSTRUCTION: nothing already written starts with 'eqpm:', so no
            # existing ledger string can reach this branch. K/beta and the
            # ns<k>/pe<k> tokens are deliberately NOT offered here -- the
            # profiles were measured for the single-shot Jordan quintic, and a
            # study wanting those axes runs eqns: with a scalar alpha.
            parts = spec.split(':')
            if len(parts) not in (4, 5):
                raise ValueError(
                    f"spec {spec!r}: expected "
                    f"eqpm:<g|m>:<ema|inst>:<profile>[:<side>], e.g. "
                    f"eqpm:m:inst:equal or eqpm:m:inst:anti:rc. Profiles: "
                    f"{sorted(_alpha_profiles())}.")
            _, src, mem, profile, *rest = parts
            if src not in ('g', 'm'):
                raise ValueError(
                    f"spec {spec!r}: eqpm src must be 'g' or 'm', not "
                    f"{src!r}. Expected eqpm:<g|m>:<ema|inst>:<profile>, e.g. "
                    f"eqpm:m:inst:equal.")
            if mem not in ('ema', 'inst'):
                raise ValueError(
                    f"spec {spec!r}: eqpm mem must be 'ema' or 'inst', not "
                    f"{mem!r}. Expected eqpm:<g|m>:<ema|inst>:<profile>, e.g. "
                    f"eqpm:m:inst:equal.")
            side = rest[0] if rest else 'rc'
            if side not in ('rc', 'r', 'c'):
                raise ValueError(
                    f"spec {spec!r}: eqpm side must be 'rc', 'r' or 'c', not "
                    f"{side!r}. Expected eqpm:<g|m>:<ema|inst>:<profile>"
                    f"[:<side>], e.g. eqpm:m:inst:equal:r.")
            # Same NS-route kwargs as eqns:, minus the scalar equil_alpha --
            # that is supplied PER GROUP by _alpha_profile_groups so the groups
            # differ only in their exponent. equil_k / equil_beta / ns_steps
            # are left at Muon's defaults (1, 0.5, 5), the same values eqns:
            # takes when its own K/ns<k> tokens are absent.
            kw.update(variant='equil', equil_src=src, equil_mem=mem,
                      equil_polar='ns', equil_side=side,
                      mode='power', p=0.0, lam_scale=0.0)
            mats = _alpha_profile_groups(spec, model, mats, profile)
        elif spec.startswith('shrink:'):
            _, lam, rn = spec.split(':')
            kw.update(variant='shrink', lam_scale=float(lam),
                      renorm=bool(int(rn)), ns_steps=8)
        elif spec.startswith('nshrink:'):
            # H19: noise-anchored spectral shrinkage through the exact SVD
            # route. nshrink:C sets lam = C*edge_hat (units of a singular
            # value); C=0 is the exact polar factor. Distinct key nshrink_c,
            # NOT lam_scale (whose meaning is multiples of the RMS singular
            # value and is read by shape/shrink -- reusing it would silently
            # rewrite old ledger rows).
            kw.update(variant='nshrink', nshrink_c=float(spec.split(':')[1]))
        elif spec.startswith('nfloor:'):
            # Round 03's floored negative-exponent operator, floor anchored to
            # the measured noise edge. nfloor:p:C applies
            # f = (max(S, C*edge_hat)/smax)^p. C reuses nshrink_c because it is
            # the same quantity in the same units (noise-edges); only its role
            # differs. nfloor:p:0 is exactly shape:power:p:0 and nfloor:0:C is
            # exactly shape:flat:1:0 (the exact polar factor, NOT NS5-Muon),
            # which is what makes both control arms free.
            _, p, c = spec.split(':')
            kw.update(variant='nfloor', p=float(p), nshrink_c=float(c))
        elif spec.startswith('tr:'):
            kw.update(variant='tr', trust=float(spec.split(':')[1]))
        elif spec.startswith(('gain:', 'jitter:', 'rot:')):
            parts = spec.split(':')
            kw.update(variant=parts[0], alpha=float(parts[1]),
                      snorm=parts[2] if len(parts) > 2 else 'spec')
        elif spec.startswith(('band:', 'bandinv:')):
            parts = spec.split(':')
            kw.update(variant=parts[0], frac=float(parts[1]),
                      snorm=parts[2] if len(parts) > 2 else 'spec')
        elif spec.startswith(('white:', 'wtr:')):
            # The two whitened-polar families through Muon (round 03/H16):
            #   white:p -> A(p) = polar(M Sd^-p)         A(0)=Muon, A(1)=Newton-Muon
            #   wtr:q   -> B(q) = polar(M Sd^-q) Sd^-q   B(0)=Muon, B(1/2)=H16
            # Optional damping suffix, e.g. white:0.5:0.01. The WhitenState is
            # built here because this is where the model is; it registers the
            # forward hooks and is handed to the optimizer, which never sees the
            # model directly.
            #
            # `lam` is validated here as well as in WhitenState so the message
            # can quote the spec string the operator actually typed. lam=0 was
            # accepted silently before: it removes the damping floor, leaving
            # Sd^-p bounded only by the 1e-12 eigenvalue clamp, so one
            # near-singular activation direction can produce an update ~1e12x
            # Muon's. lam=1 is the opposite failure -- Sd = I, so the arm is
            # Muon under another name and the study measures nothing.
            parts = spec.split(':')
            lam = float(parts[2]) if len(parts) > 2 else 0.01
            if not (0.0 < lam < 1.0):
                raise ValueError(
                    f"spec {spec!r}: damping lam={lam:g} must be in (0, 1). "
                    f"lam=0 disables the damping floor and Sd^-p can explode "
                    f"on a near-singular covariance; lam=1 makes Sd = I, which "
                    f"turns the arm into muon while still calling itself "
                    f"{parts[0]}. Omit the suffix for the default 0.01.")
            kw.update(variant=parts[0], p=float(parts[1]),
                      whiten=WhitenState(model, mats, lam=lam))
        else:
            raise ValueError(spec)
        main = Muon(mats, **kw)
    return main, aux


@torch.no_grad()
def evaluate(model, data, gen, iters=40):
    model.eval()
    tot = 0.0
    for _ in range(iters):
        x, y = data.batch('val', gen)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tot += model(x, y).item()
    model.train()
    return tot / iters


_DATA = {}


def get_data(corpus, T, B, download=False):
    """Cache the corpus across runs in one process. Loading the corpus and
    pushing it to the GPU costs a few seconds, which is a third of an AdamW
    run -- and on fil9 it is 708 MB of VRAM, so it must not be duplicated.
    The key is the RESOLVED path, so `None` and `'text8'` share one tensor."""
    key = (resolve_corpus_path(corpus), T, B)
    if key not in _DATA:
        if download:
            download_text8(corpus)
        # text8 keeps its historical train set of exactly arr[:90M] so that
        # every row already in the ledger stays reproducible. A larger corpus
        # uses everything outside the fixed [90M, 95M) validation window.
        # Data decides this from the corpus length, so a caller cannot get it
        # wrong by forgetting a flag.
        _DATA[key] = Data(load_corpus(corpus), T, B)
    return _DATA[key]


def _build(spec, lr_m, lr_a, seed, data, d, nl, nh, T):
    torch.manual_seed(seed)
    model = GPT(data.vocab, d=d, nl=nl, nh=nh, T=T).to(DEV)
    main, aux = build_opt(spec, model, lr_m, lr_a)
    return model, main, aux


def measure_step_cost(spec, lr_m, lr_a, data, seed=0, cal=40, warm=15,
                      d=384, nl=6, nh=6, T=256):
    """Seconds per training step for this arm, warm.

    Timed on a throwaway model that is thrown away: the calibration must not
    touch the RNG stream the real run uses. `warm` steps are discarded because
    the first CUDA calls into cuBLAS cost several times their steady-state
    price -- an un-warmed measurement here would mis-set the whole compute
    budget (see AGENTS.md: this exact mistake produced a false 2.2x speed
    claim in round 00).
    """
    gen = torch.Generator(device=DEV).manual_seed(1234)
    model, main, aux = _build(spec, lr_m, lr_a, 12345, data, d, nl, nh, T)
    for t in range(warm + cal):
        if t == warm:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        x, y = data.batch('train', gen)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(x, y)
        loss.backward()
        main.step(); aux.step()
        main.zero_grad(set_to_none=True); aux.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / cal
    del model, main, aux
    torch.cuda.empty_cache()
    return dt


def train_model(spec, lr_m, lr_a=3e-3, steps=1200, seed=0, T=256, B=48,
                d=384, nl=6, nh=6, warmup=0.05, quiet=True, corpus=None,
                download=False, on_step=None, shape='cos', decay_frac=0.2,
                wema=0.0, curve_out=None):
    """Train one arm and hand back the trained model plus its harness.

    Split out of `run` so that experiments which want to interrogate a trained
    model (rather than reduce it to a single number) share exactly the training
    path the sweeps use, instead of a re-implementation that can drift.

    `on_step(t, model, main, aux)` is an optional per-step observer, called
    AFTER `main.step(); aux.step()` and BEFORE the `zero_grad` calls -- so it
    sees the applied update in the optimizer state and `p.grad` still
    populated, which is what an instrumented probe needs. It exists so a probe
    can ride the real training path instead of forking this loop (round 16's
    magnitude probe is the first caller; `experiments/momentum_knee.py`
    predates it and does fork it). It is observational by contract: a callback
    that mutates the model, the optimizers or the RNG stream changes the
    trajectory and the run is no longer the arm it claims to be. Default None,
    so no existing run changes behaviour or cost.
    """
    data = get_data(corpus, T, B, download=download)
    gen = torch.Generator(device=DEV).manual_seed(seed + 1)
    model, main, aux = _build(spec, lr_m, lr_a, seed, data, d, nl, nh, T)

    wsteps = max(1, int(warmup * steps))

    def sched(t):
        if t < wsteps:
            return (t + 1) / wsteps
        q = (t - wsteps) / max(1, steps - wsteps)
        if shape == 'cos':
            return 0.5 * (1 + math.cos(math.pi * q))
        if shape == 'lin':
            return 1.0 - q
        if shape == 'const':
            # H132 needs a rate that does NOT anneal. The argument for weight
            # averaging is that decay-to-zero spends its last third taking
            # steps too small to make progress, whose only real job is variance
            # reduction. If an EMA does that job instead, those steps can stay
            # large and do work -- but only a schedule that never decays can
            # test it. Warmup still applies.
            return 1.0
        if shape == 'pow':
            # H131: linear is (1-q)^1, so this is the family linear sits inside.
            # H128 measured cosine < linear and a monotone WSD decay-fraction
            # trend, both of which say this setup wants MORE rate late. If that
            # reading is right the optimum is at an exponent BELOW 1, which
            # decays more slowly than linear for most of the run. `p = 1.0`
            # reproduces `lin` bit-exactly, since pow(x, 1.0) == x in IEEE.
            return (1.0 - q) ** decay_frac
        if shape == 'wsd':
            # Warmup-Stable-Decay: hold the peak rate flat, then decay linearly
            # over the last `decay_frac` of the post-warmup budget.
            #
            # H128's reason for testing it is specific to this program rather
            # than borrowed. Five separate static rescalings washed out with
            # horizon (H64, H66, H69, H89, H92c) and the reading each time was
            # that "the cosine decay absorbs" them: a schedule that is
            # continuously shrinking the step can compensate for an operator
            # that makes the step slightly too large or small, so an
            # intervention which only rescales cannot show up. WSD spends most
            # of its budget at a CONSTANT rate, so it has far less to absorb
            # with -- which makes it both a candidate schedule and a diagnostic
            # for whether those five nulls were real or masked.
            if q <= 1.0 - decay_frac:
                return 1.0
            return (1.0 - q) / decay_frac
        raise ValueError(f"unknown schedule shape {shape!r}")

    base_m = [g['lr'] for g in main.param_groups]
    base_a = [g['lr'] for g in aux.param_groups]
    # H132: an EMA of the WEIGHTS, evaluated in place of the last iterate.
    #
    # The program's own low-rank oracle is the reason to try this. It fitted a
    # free rank-8 preconditioner with direct loss access and got 6.35x on the
    # batch it was fitted on and 1.01x on fresh batches -- so the per-batch
    # optimal preconditioner is almost entirely batch NOISE. If noise rather
    # than curvature is the binding constraint, no preconditioner can help and
    # the lever is variance reduction on the iterate itself, which averaging
    # gives for one buffer and one lerp per step.
    #
    # `wema = 0` allocates nothing and is bit-exact against the pre-edit code.
    shadow = None
    if wema:
        if not 0.0 < wema < 1.0:
            raise ValueError(f"wema must be in (0, 1), got {wema!r}")
        # Zero-init + Adam-style bias correction, NOT shadow = w_0. Seeding the
        # buffer with the initial weights leaves beta^T of the INITIAL RANDOM
        # WEIGHTS in the reported iterate: at beta = 0.9999 over 9600 steps
        # that is 0.38, which would have read as "averaging fails" when it is
        # really "the average is 38% noise". Bias correction makes large beta
        # degrade gracefully to a uniform trajectory average instead.
        shadow = [torch.zeros_like(p) for p in model.parameters()]
    # M3: a LOWER-VARIANCE ESTIMAND.
    #
    # Final val loss is one sample of a stochastic process, and it is too noisy
    # to rank optimizers with: the champion's paired seed-to-seed spread is
    # ~2e-3, as large as the effects being screened, so a 1e-3 result needs
    # ~16 seeds. The training curve is not one sample -- averaging it over a
    # window averages out the per-step fluctuation that final-loss inherits.
    #
    # This is free. `loss` is already materialised every step for backward, and
    # writing it into a preallocated GPU buffer adds no host sync (calling
    # .item() every step would). 9600 floats is 38 KB.
    curve = torch.zeros(steps, device=DEV)
    t0 = time.perf_counter()
    for t in range(steps):
        s = sched(t)
        for g, b in zip(main.param_groups, base_m):
            g['lr'] = b * s
        for g, b in zip(aux.param_groups, base_a):
            g['lr'] = b * s
        x, y = data.batch('train', gen)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(x, y)
        loss.backward()
        curve[t] = loss.detach()
        main.step(); aux.step()
        if shadow is not None:
            with torch.no_grad():
                for _s, _p in zip(shadow, model.parameters()):
                    _s.lerp_(_p.detach(), 1 - wema)
        if on_step is not None:
            on_step(t, model, main, aux)
        main.zero_grad(set_to_none=True); aux.zero_grad(set_to_none=True)
        if not quiet and (t % 200 == 0 or t == steps - 1):
            print(f"  [{spec} lr={lr_m:g}] step {t:5d} loss {loss.item():.4f}",
                  flush=True)
    torch.cuda.synchronize()
    if curve_out is not None:
        # Windowed means of the training curve. `tail` is the estimand meant to
        # replace final val loss for ranking; `aulc` scores the whole
        # trajectory, which is the right summary when the question is rate of
        # progress rather than endpoint.
        curve_out['tail'] = curve[int(steps * 0.9):].mean().item()
        curve_out['aulc'] = curve[int(steps * 0.1):].mean().item()
        curve_out['tail50'] = curve[int(steps * 0.5):].mean().item()
    if shadow is not None:
        # The averaged iterate IS the arm's answer, so hand it back in the
        # model the caller is about to evaluate.
        corr = 1.0 - wema ** max(1, steps)
        with torch.no_grad():
            for _s, _p in zip(shadow, model.parameters()):
                _p.copy_(_s / corr)
    assert_split_fired(main)
    if hasattr(main, 'assert_stepped'):
        # The optimizer's own end-of-run invariant. Cheap (two integers) and
        # placed HERE rather than inside `step()` so it is impossible for a
        # run to finish without it having been checked.
        main.assert_stepped()
    return model, data, main, aux, time.perf_counter() - t0


def run_to_model(spec, lr_m, **kw):
    return train_model(spec, lr_m, **kw)[0]


def run(spec, lr_m, lr_a=3e-3, steps=1200, seed=0, T=256, B=48,
        d=384, nl=6, nh=6, warmup=0.05, log=None, quiet=False,
        corpus=None, download=False, budget=None, extra=None,
        shape='cos', decay_frac=0.2, wema=0.0):
    """Train one arm and return its record.

    `budget` (seconds of wall clock) switches the run from matched-*steps* to
    matched-*compute*: the arm's per-step cost is measured first and the step
    count is set to whatever fits. This is the comparison that actually
    matters, and the one round 00 did not make -- Muon costs ~2.2x AdamW per
    step here, so equal steps hands it 2.2x the compute.
    """
    data = get_data(corpus, T, B, download=download)

    cal_dt = None
    if budget is not None:
        cal_dt = measure_step_cost(spec, lr_m, lr_a, data, seed=seed,
                                   d=d, nl=nl, nh=nh, T=T)
        steps = max(1, int(budget / cal_dt))
        if not quiet:
            print(f"  [{spec}] {cal_dt*1e3:.2f} ms/step -> {steps} steps "
                  f"in {budget:g}s", flush=True)

    cv = {}
    model, data, main, aux, wall = train_model(
        spec, lr_m, lr_a=lr_a, steps=steps, seed=seed, T=T, B=B, d=d, nl=nl,
        nh=nh, warmup=warmup, quiet=quiet, corpus=corpus,
        shape=shape, decay_frac=decay_frac, wema=wema, curve_out=cv)

    val = evaluate(model, data, eval_gen(), iters=EVAL_ITERS)
    rec = dict(spec=spec, lr=lr_m, seed=seed, steps=steps, val=val, wall=wall,
               eval=f'fixed{EVAL_SEED}x{EVAL_ITERS}', det=DETERMINISTIC,
               shape=shape, warmup=warmup, **cv)
    if budget is not None:
        rec.update(budget=budget, ms_per_step=cal_dt * 1e3)
    # H42's realised feasible fraction, recorded WITH the result because
    # docs/h42-preregistration.md S7 makes it the bound on the stage's power:
    # the infeasible-update fallback is identical across arms, so the feasible
    # fraction IS the fraction of updates on which the arms could differ. The
    # banked-spectra figure (36/96) is a proxy from another run's checkpoints;
    # this is the run's own. `hump_stats()` returns None unless the arm actually
    # took the nshump path, so no existing arm's ledger row grows a field --
    # rows stay comparable to every row already banked.
    hump = main.hump_stats() if isinstance(main, Muon) else None
    if hump is not None:
        rec.update(hump=hump)
    if extra:
        rec.update(extra)
    if log:
        with open(log, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    del model, main, aux
    return rec
