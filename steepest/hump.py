"""H42 design 3's operator: NS5's hump FAMILY -- random hump DIRECTIONS held at
NS5's own tilt and NS5's own polar inexactness.

CONTEXT (docs/research-program.md, H42). Muon's NS5 gain curve decomposes as

    log g(sigma) = mu + p*x_c + a*h(sigma)      x_c = log sigma - mean(log sigma)

with h NS5's own least-squares residual, so h is orthogonal to {1, x_c} BY
CONSTRUCTION (F82). p is the tilt (F7/F34's established active axis); a*h is the
hump; D^2 = p^2*S_xx + a^2*S_hh is the total departure from flat, and D IS the
polar inexactness relF that F80 found monotonically active. Two earlier designs
died on CPU: sweeping a re-measured F80 (hump at fixed tilt necessarily adds
polar inexactness), and rotating the budget between tilt and hump re-measured
the tilt. The one question that survives is whether NS5's PARTICULAR hump is
special or whether ANY deviation of the same size, at the same tilt and the same
polar inexactness, would do as well. Two scalars held (tilt and relF) plus two
orthogonal components fix the hump's MAGNITUDE, so the only remaining freedom is
the DIRECTION of h -- the hump's SHAPE. This module is that operator.

WHAT THIS BUILDS. For a draw index r, a random hump direction u_r (a pure,
deterministic function of r alone), Gram-Schmidt'd against {1, x_c}, unit
normalised, then amplitude-solved so that relF matches NS5's own EXACTLY. The
output gain curve is exp(mu + p*x_c + a_r*u_r) with mu, p, and the relF target
all read from NS5's own curve on THIS spectrum. r = REF (-1) reserves NS5's own
hump, so the reference arm reproduces `nsgain:5:0` bit-for-bit through the same
decompose->exp path the test arms take.

WHY relF IS HELD BY AN AMPLITUDE SOLVE, NOT A FIXED NORM (F86). Fixing ||hump||
to |a|*||h_ns5|| does NOT hold relF, because exp() is nonlinear: a peaky hump of
the same L2 norm lands a larger RMS(g-1). F86 measured that drift at ~0.09.
Using an L2 norm would re-introduce the exact confound that killed design 1. So
the size actually held is the polar inexactness itself, via a per-draw bisection
(relF is monotone in the amplitude, so the root is unique and exact).

WHY THIS FILE EXISTS SEPARATELY, AND ITS RELATIONSHIP TO h42_hump_span.py. The
precondition probe scripts/h42_hump_span.py (F86, 12 checks, exit 0) already
contains this construction, and F86's whole value is that this random-hump
family spans ~7 directions (PC1 <= 39.7%) rather than collapsing onto one the
way round 13's family did (98.2% on PC1). If the operator drew humps DIFFERENTLY
from that probe, F86 would no longer apply to it. So the maths here is copied
from h42_hump_span.py *exactly* -- same Chebyshev basis, same Gram-Schmidt, same
amplitude solve, same relF convention -- and scripts/h42_construct.py PROVES the
two agree (it cannot be a shared import: h42_hump_span.py imports
steepest.optim, so a dependency the other way would be circular). Keeping them
byte-equivalent is what makes F86's PCA clearance transfer to the shipped arm.

CONVENTION NOTE, load-bearing (H42): relF here is the SCALE-NORMALISED gain-curve
RMS(g-1) (median 0.1642, matching H42's table value 0.1628), NOT F80's
full-matrix Frobenius relF (median 0.1900). They differ by the overall gain
scale mu, which /||f|| divides out. H42's decomposition is written in the
gain-curve convention, so that is the one held here; the two must never be
quoted against each other.

THE DOMAIN LIMIT, AND WHAT A RUN DOES ABOUT IT. The amplitude solve has no
solution on an ill-conditioned momentum (see solve_amplitude), and that is
concentrated in EARLY training: 0/24 of the banked step0 spectra are feasible
against 18/24 at step1200. The operator still REFUSES to ship a mis-calibrated
arm -- it raises HumpInfeasible -- and the training path, and only the training
path, catches exactly that one exception and applies `nsgain:5:0` for that
single update (docs/h42-preregistration.md S7). The fallback is per-update, not
latched, and identical in every arm, so infeasible updates DILUTE the contrast
instead of confounding it; HumpTally counts how often it fired, because that
fraction is what bounds the stage's power.

CPU-only, float64. No ambient RNG is ever consumed (see _draw_coeffs): this
operator must not consume training RNG. The current same-recorded-key repeat
spread does not identify its cause, and this invariant needs no scalar floor.
"""
import math

import torch

from steepest.polar import NS_QUINTIC

# The draw index r is carried in the spec's `p` field (shape:nshump:R:0).
REF = -1          # reserved r: NS5's own hump -- reproduces nsgain:5:0 bit-for-bit
N_FAMILY = 256    # F86 cleared exactly a 256-draw family; r must live in [0, N_FAMILY)
CHEB_K = 8        # Chebyshev degrees 2..K -- matches h42_hump_span.build_family's default
# build_family(kind='poly', seed=0) is precisely the family F86 PCA-cleared on
# the representative matrix (its seed is 1000*fi+mi = 0 for the poly/rep case).
# Seeding the operator's draws with 0 makes draw r reproduce that family's r-th
# member bit-for-bit, so the operator IS the family F86 measured, not merely one
# from the same distribution. h42_construct.py checks that equality.
HUMP_SEED = 0
_SOLVE_ITERS = 60  # 2^-60 ~ 1e-18 bracket: exact to well under float32, matches the probe
# Post-solve convergence tolerance. A converged bisection lands relF within
# ~1e-16 of target (60 halvings of an O(1..1e2) bracket, dwarfed by float64 eps);
# a genuine infeasible miss is O(0.1..0.5) (idx 41 of round-02-spectra-h19.json
# misses by 0.43). 1e-9 sits decades above the former and below the latter, so it
# passes every real solve and catches every silent miss. See solve_amplitude.
_SOLVE_TOL = 1e-9


class HumpInfeasible(ValueError):
    """Design 3 has NO SOLUTION on this spectrum. The ONE condition a training
    run is allowed to survive -- and nothing else.

    solve_amplitude has three guards and they are not the same kind of thing.
    The PRIMARY one is a statement about the MATHS: where NS5's pure-tilt curve
    is already more inexact than NS5 itself, no hump amplitude a >= 0 can bring
    relF back DOWN to the target, so design 3 is undefined there and no amount
    of correct code would change it. It is a property of the momentum, not of
    the arm -- the draw index r never enters the condition -- and it is
    CONCENTRATED IN EARLY TRAINING: on results/round-02-spectra-h19.json,
    partitioned by tag, 0/24 spectra are feasible at step0, 2/24 at step100,
    16/24 at step400 and 18/24 at step1200 (36/96 overall; 24/24 on the steady
    dump). A run that raised here would die in its first hundred steps.
    docs/h42-preregistration.md S7 pre-registers the answer: fall back to
    `shape:nsgain:5:0` for that single update, identically in every arm.

    The other two guards -- the doubling overflow and the post-convergence
    |relF - target| catch-all -- are statements about the CODE: they fire only
    where a root should exist and the bisection failed to find it. They stay
    plain ValueError, deliberately, so that the training path's
    `except HumpInfeasible` cannot swallow them and a genuine bug still kills
    the run loudly. Only the mathematically-undefined case is survivable.

    Subclasses ValueError rather than Exception so that introducing the type
    moves NO existing behaviour: every caller already written as
    `except ValueError` around this operator (h42_construct.py sections 5 and 7,
    the mutation battery) catches it exactly as before.
    """


class HumpTally:
    """Counts of feasible vs fallen-back nshump updates, over one run.

    WHY THIS EXISTS. The 36/96 feasible fraction above is measured on BANKED
    spectra -- a proxy for in-training conditioning, sampled from one earlier
    run's checkpoints, not a measurement of the run being scored. Since the
    fallback makes infeasible updates IDENTICAL across arms, the feasible
    fraction is exactly the fraction of updates on which the arms could differ
    at all: it bounds the stage's statistical power, and the pre-registration
    (S7) requires it be reported with the result. So it is counted, per run,
    rather than assumed from the proxy.

    COST. Two Python ints, incremented once per matrix per step on a path that
    has just paid for an exact SVD -- no tensor op, no allocation, no device
    sync. Non-hump arms never reach the increment at all (the counter lives
    inside `shaped`'s nshump branch), so their step is bit-identical and
    cycle-identical to before this existed.

    A PER-STEP-BAND PROFILE NEEDS NO EXTRA STATE HERE. `train_model` already
    calls `on_step(t, model, main, aux)` after every optimizer step, so a stage
    that wants the S7 per-band breakdown differences `main.hump_stats()` at its
    own band edges. Keeping the optimizer's own state to two monotone counters
    is what makes that differencing valid.
    """
    __slots__ = ('feasible', 'fallback')

    def __init__(self):
        self.feasible = 0
        self.fallback = 0

    @property
    def total(self):
        return self.feasible + self.fallback

    def fraction(self):
        """Realised feasible fraction, or nan when no hump update ever ran.

        nan, not 1.0 and not 0.0: an arm that never took this path has no
        feasible fraction, and reporting either endpoint would be a number that
        reads like a measurement.
        """
        n = self.total
        return self.feasible / n if n else float('nan')

    def asdict(self):
        return dict(feasible=self.feasible, fallback=self.fallback,
                    frac=self.fraction())

    def __repr__(self):
        return (f'HumpTally(feasible={self.feasible}, '
                f'fallback={self.fallback}, frac={self.fraction():.4f})')


def relF_rms(f):
    """Scale-invariant polar inexactness of a gain vector f.

    f/||f|| * sqrt(n) rescales the gains to unit RMS, so this measures the
    departure of the gain SHAPE from flat and is invariant to the overall gain
    scale mu. Copied verbatim from h42_hump_span.relF_rms; this is H42's 0.1628
    convention, deliberately LOWER than F80's full-matrix 0.1899 (which also
    counts the mu mismatch).
    """
    n = f.numel()
    fn = f / f.norm()
    v = fn * math.sqrt(n) - 1.0
    return float((v * v).mean().sqrt())


def ns5_curve(S):
    """NS5's own gain curve on singular values S.

    Computed EXACTLY as steepest.optim.shaped(mode='nsgain', p=5, lam=0) does --
    S.double()/||.|| then the scalar quintic five times -- so the reference draw
    (r = REF) reconstructs to this curve and reproduces `nsgain:5:0` bit-for-bit.
    The clamp_min is a no-op on any real spectrum (matches nsgain's guard) and is
    kept only so this path is character-for-character that arm's.
    """
    a_, b_, c_ = NS_QUINTIC
    x = S.double() / S.double().norm().clamp_min(1e-30)
    for _ in range(5):
        x2 = x * x
        x = a_ * x + b_ * x2 * x + c_ * x2 * x2 * x
    return x


def decompose(S):
    """log g = mu + p*x_c + h for NS5 on spectrum S.

    Returns (x_c, mu, p, S_xx, h, f_ns5). h is NS5's own least-squares residual,
    orthogonal to {1, x_c} by construction (a == 1). Byte-for-byte identical to
    h42_hump_span.decompose given the same S -- same ns5 curve, same log(S/||S||),
    same slope formula -- which is what lets h42_construct.py prove the operator's
    family equals the family F86 cleared.
    """
    f = ns5_curve(S)
    x = torch.log(S.double() / S.double().norm())
    xc = x - x.mean()
    y = torch.log(f)
    mu = y.mean()
    Sxx = (xc * xc).sum()
    p = (xc * (y - mu)).sum() / Sxx
    h = (y - mu) - p * xc
    return xc, float(mu), float(p), float(Sxx), h, f


def cheb_cols(xc, K=CHEB_K):
    """Chebyshev polynomials T_2..T_K on x_c rescaled to [-1, 1].

    Degrees 0 and 1 are omitted on purpose: T_0 and T_1 are exactly the constant
    and linear parts the hump must NOT carry, so starting at degree 2 keeps the
    family close to the {1, x_c} complement before the explicit Gram-Schmidt
    removes the residual overlap. Copied verbatim from h42_hump_span.cheb_cols.
    """
    t = 2.0 * (xc - xc.min()) / (xc.max() - xc.min()) - 1.0
    cols = [torch.ones_like(t), t]
    for _ in range(2, K + 1):
        cols.append(2.0 * t * cols[-1] - cols[-2])
    return torch.stack(cols[2:], dim=1)       # (n, K-1), degrees 2..K


def gram_schmidt(v, xc):
    """Project v onto the orthogonal complement of {1, x_c} on THIS sample.

    Explicit and un-clever on purpose: the whole family's validity rests on the
    hump carrying no constant and no tilt part. Copied verbatim from
    h42_hump_span.gram_schmidt.
    """
    one = torch.ones_like(xc)
    v = v - (v @ one) / (one @ one) * one
    v = v - (v @ xc) / (xc @ xc) * xc
    return v


def solve_amplitude(u, xc, mu, p, target, iters=_SOLVE_ITERS):
    """Smallest a >= 0 with relF(exp(mu + p*x_c + a*u)) == target, or RAISE.

    relF_rms is monotone increasing in the hump amplitude a on the well-behaved
    regime, so when target is reachable from a = 0 the bracket [0, hi] contains
    the root after a few doublings and bisection is exact and deterministic. This
    is H42's Design-2 device applied to hold the polar inexactness fixed while the
    hump DIRECTION varies. The bisection body is copied verbatim from
    h42_hump_span.solve_amplitude, so on any spectrum where BOTH run the returned
    amplitude is bit-for-bit identical (h42_construct.py checks this).

    FEASIBILITY, load-bearing (measured on results/round-02-spectra-h19.json).
    h42_hump_span.py only ever runs on the steady-state dump momenta, which are
    well conditioned (smin/smax median 2.3e-2), so its comment that "target is at
    least the pure-tilt relF at a = 0" holds there and it never guards the solve.
    It is NOT universally true. On ill-conditioned spectra (idx 41, smin/smax
    4.3e-7) NS5 fails to orthogonalise the tail, its tilt blows up to ~0.76, and
    the PURE-TILT relF at a = 0 (1.269) already OVERSHOOTS NS5's own total relF
    (0.839). No hump amplitude a >= 0 can then bring relF DOWN to the target --
    adding a hump only raises relF -- so design 3 is INFEASIBLE and the un-guarded
    bisection silently collapses to a ~ 0, returning a mis-calibrated arm whose
    relF is wrong by ~0.43. That silent-miss branch is exactly the failure mode
    this program has been burned by before (a null arm that passed because an
    unmeasurable denominator took an inf branch; AGENTS.md), so this operator
    REFUSES it: it raises rather than shipping an arm that does not hold relF. The
    feasibility boundary is tilt ~ 0.22; on round-02-spectra-h19.json 36/96 draws
    are feasible (0/24 at step0, up to 18/24 at step1200) and all 24/24 dump
    steady momenta are feasible. h42_construct.py exercises BOTH branches: it
    proves relF is held on feasible spectra AND that infeasible spectra raise.

    WHICH EXCEPTION, AND WHY IT MATTERS. The primary guard raises
    HumpInfeasible; the other two raise plain ValueError. That distinction is
    the whole safety of the training-path fallback: `shaped()` catches
    HumpInfeasible ONLY, so an undefined-by-the-maths update degrades to
    nsgain:5:0 for that one update, while a bisection that has genuinely gone
    wrong still crashes the run. A blanket `except ValueError` here would turn
    every one of this operator's loud failures -- including an out-of-range draw
    index -- into a silent arm substitution, which is the failure mode the
    guards exist to prevent.
    """
    def rf(a):
        return relF_rms(torch.exp(mu + p * xc + a * u))
    # Primary feasibility guard: the hump can only ADD polar inexactness, so if
    # the pure-tilt curve at a = 0 is already past NS5's relF the root does not
    # exist for a >= 0. Fail here, loudly, with the two numbers that prove it.
    r0 = rf(0.0)
    if not (r0 <= target):
        raise HumpInfeasible(
            "nshump: design 3 INFEASIBLE on this spectrum -- pure-tilt relF at "
            "a=0 is %.6f but NS5's own relF is only %.6f. NS5's tilt alone "
            "overshoots its total inexactness (ill-conditioned tail), so no hump "
            "amplitude a>=0 can match relF. Refusing a mis-calibrated arm."
            % (r0, target))
    lo, hi = 0.0, 1.0
    n_double = 0
    while rf(hi) < target:
        hi *= 2.0
        n_double += 1
        if n_double > 100:            # 2^100; exp(mu+p*xc+a*u) overflows long before
            raise ValueError(
                "nshump: relF failed to reach target %.6f even at a=%.3e; the "
                "hump direction cannot raise relF to NS5's value on this "
                "spectrum. Refusing a mis-calibrated arm." % (target, hi))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if rf(mid) < target:
            lo = mid
        else:
            hi = mid
    a = 0.5 * (lo + hi)
    # Catch-all: never return an amplitude that misses the target (e.g. a
    # non-monotone rf that brackets but lands wrong). This is the check that
    # cannot be silently skipped -- a converged solve passes it by >7 decades.
    miss = abs(rf(a) - target)
    if miss > _SOLVE_TOL:
        raise ValueError(
            "nshump: amplitude solve did not converge -- relF(a=%.6e)=%.6f vs "
            "target %.6f, |miss|=%.2e > %.0e. Refusing a mis-calibrated arm."
            % (a, rf(a), target, miss, _SOLVE_TOL))
    return a


def draw_coeffs(r, ncols):
    """The Chebyshev coefficient vector for draw index r -- a PURE FUNCTION OF r.

    h42_hump_span.build_family(kind='poly', seed=HUMP_SEED) seeds the global RNG
    once and then draws torch.randn(ncols) one per family member, in order. This
    reproduces its r-th draw by seeding an EXPLICIT torch.Generator with the same
    seed and advancing it r+1 times. On CPU an explicit generator produces the
    same float64 stream as torch.manual_seed + torch.randn (verified in
    h42_construct.py), so draw r here IS build_family's draw r, bit-for-bit.

    Using an explicit generator is load-bearing, not stylistic. Consuming the
    ambient RNG would advance training's seeded stream by a matrix-, step- and
    layer-dependent amount and make the arm depend on the training seed rather
    than on r. The requirement is simply not to consume training RNG. Current
    same-recorded-key repeat spread does not identify a cause, and no scalar is
    needed here. The spec string shape:nshump:R:0 must fully determine the
    operator, and it does: r is the only input to this function.

    O(r) work per call is deliberate -- it is what makes draw r the SAME member
    of the SAME sequential ensemble F86 cleared, rather than an independent draw
    from the same distribution (whose PC1 would only match F86 in expectation).
    r is a small arm index in practice and this runs once per matrix per step,
    dwarfed by the exact SVD on the same path.
    """
    gen = torch.Generator()           # CPU generator; the whole construction is CPU float64
    gen.manual_seed(HUMP_SEED)
    c = None
    for _ in range(r + 1):
        c = torch.randn(ncols, dtype=torch.float64, generator=gen)
    return c


def nshump_curve(S, r):
    """Output gain spectrum f for draw index r, on singular values S.

    r == REF (-1): NS5's own hump -- reconstructs NS5's curve, reproducing
        `nsgain:5:0` bit-for-bit through the identical decompose->exp path.
    r in [0, N_FAMILY): a random hump DIRECTION (deterministic in r), amplitude-
        solved to hold NS5's polar inexactness relF, at NS5's own tilt.
    anything else: raised. An illegal token must fail loudly, never coerce -- a
        spec that silently parses into the wrong operator has burned this program
        before (AGENTS.md), and nsgain raises on the same principle for lam not
        in {0, 1, 2}.
    """
    ri = int(r)
    if ri != r or ri < REF or ri >= N_FAMILY:
        raise ValueError(
            f"nshump draw index (spec `p`) must be an integer in "
            f"[{REF}, {N_FAMILY}): {REF} selects NS5's own hump (the reference "
            f"control) and 0..{N_FAMILY - 1} select the random-hump directions "
            f"F86 PCA-cleared. Got {r!r}, which is out of range or non-integer.")

    xc, mu, p, Sxx, h, f_ns5 = decompose(S)
    if ri == REF:
        # NS5's own residual at amplitude 1: exp(mu + p*x_c + h) == f_ns5, so this
        # arm is the route-matched reference for every test arm -- same code path,
        # NS5's own shape. No amplitude solve is needed because NS5 already sits
        # at its own relF by definition of the decomposition.
        hump = h
    else:
        B = cheb_cols(xc)
        # `draw_coeffs` builds `c` on the CPU with a private generator, by
        # design: the draw must be a pure function of r and must never touch
        # ambient RNG. `B` however inherits the momentum's device, so on a GPU
        # run every test draw died here with a device mismatch -- which is the
        # whole reason this operator had never been run on a GPU. The move is
        # exact (float64 -> float64), so the drawn DIRECTION is bit-identical to
        # the family F86 PCA-cleared, and only the downstream reduction order
        # differs from the CPU probe. The r == REF reference path is deliberately
        # untouched, so its bit-for-bit agreement with `nsgain:5:0` still holds
        # on whichever device the run uses.
        c = draw_coeffs(ri, B.shape[1]).to(B.device)
        u = gram_schmidt(B @ c, xc)
        u = u / u.norm()
        target = relF_rms(f_ns5)
        a = solve_amplitude(u, xc, mu, p, target)
        hump = a * u

    f = torch.exp(mu + p * xc + hump)
    return f.to(S.dtype)
