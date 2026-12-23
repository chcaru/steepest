"""Optimizers: faithful Muon reference plus experimental variants.

Convention follows Keller Jordan's reference implementation:
  buf  = beta*buf + (1-beta)*g
  u    = (1-beta)*g + beta*buf          (Nesterov)
  W   -= lr * sqrt(max(1, dout/din)) * NS5(u)
with decoupled weight decay. Applied only to hidden 2D matrices.
"""
import math
import torch

from steepest.noise import noise_edge
from steepest.hump import HumpInfeasible, HumpTally, ns5_curve, nshump_curve
from steepest.perm import matched_perm
from steepest.polar import (NS_QUINTIC, ns_cubic, gain_band, gain_interp, gain_interp_ns,
                            gain_jitter, gain_ns_raw, gain_shuffle, ns_quintic,
                            orth_perturb, polar_express, polar_ns,
                            shape_spectrum)
from steepest.shrink import polar_shrink
from steepest.whiten import apply_family


# --- exact spectral shaping, for ablations only (SVD-based, slow) ----------

# Lower bound on sigma_i/sigma_max in `power` mode when p < 0. See the comment
# at its use site: this exists to stop a zero singular value turning the whole
# update into nan, and it does not bind on any spectrum measured here.
POWER_RATIO_FLOOR = 1e-8

# Drawn curves for mode 'mono', keyed (p, seed, n, device). A curve must be
# fixed for the whole run: redrawing it per step would make the arm a noise
# injection rather than a fixed operator, which is a different experiment.
_MONO_CACHE = {}

# Kaon (arXiv:2605.11181, Algorithm 2). lambda=4.1 is past the map's stability
# boundary -- its nontrivial fixed point s*=0.7114 has g'=-3.10, so the
# iteration is chaotic and the output gains are pseudorandom. 1.175 is the
# paper's rescale, and it is very close to the map's own maximum on [0,1]
# (4.1 * max_x x(1-x^2)^2 = 1.1728 at x=1/sqrt(5)), which is what keeps the
# iterate bounded.
KAON_LAMBDA = 4.1
KAON_RESCALE = 1.175
KAON_STEPS = 5

# Shaping modes whose `lam` has UNITS OF A SINGULAR VALUE, and which therefore
# want the spec's `lam_scale` multiplied by the RMS singular value ||u||_F/sqrt(r)
# before it reaches `shaped()`. Every other mode takes `lam` as a dimensionless
# quantity -- an exponent for 'split', a quantile for 'topq'/'topflat' -- or
# ignores it entirely. Rescaling those was a bug; see Muon._orth.
#
# ADDING A MODE: if its `lam` is a singular value, add it here. If it is
# dimensionless, do not. Getting this wrong is silent -- the spec string still
# parses, the run still completes, and the ledger still records a plausible
# number for an operator that was never actually run.
LAM_IN_SIGMA_UNITS = frozenset({'shrink', 'floorpow'})

# f2x2 (round 17): the 2x2 that swaps Adam's DIRECTION and MAGNITUDE for Muon's
# on ONE shared state, so the only difference between the four cells is the two
# swapped factors. The second-moment EMA uses build_opt's AdamW settings
# (betas=(0.9, 0.95), eps torch-default 1e-8), so beta2/eps below match the aux
# path this round holds fixed; the first moment is Muon's Nesterov blend at
# grp['momentum'] (0.95), reused bit-for-bit from the muon path. m_hat and v_hat
# are bias-corrected exactly as torch.optim.AdamW (and round 16's adam_dir): the
# hat convention is m/(1-b1^t) / (sqrt(v/(1-b2^t)) + eps), with b1 = grp
# ['momentum'] because the first moment IS Muon's momentum, not Adam's 0.9.
F2X2_BETA2 = 0.95
F2X2_EPS = 1e-8
# H136's clamp, as a fraction of the row's OWN noise scale. After the noise
# floor is subtracted the residual is an unbiased estimate of a quantity that
# is genuinely near zero for most rows -- the probe puts the median row at
# 0.0008 sigma^2 with the 5th percentile BELOW zero -- so roughly half the
# rows must be floored, and the floor is what those rows are then divided by.
# 1e-3 sits a few multiples above the estimator's own resolution (~3e-4
# sigma^2 after row averaging at beta2=0.98), so the metric is never allowed
# to read structure below the level at which it can actually measure it. It
# is also two orders of magnitude below the champion's own k = 0.0304, which
# is what leaves lam a full sweep before the clamp starts to bind.
F2X2_SUB_FLOOR = 1e-3


def _snorm2(X):
    """Spectral norm, as a 0-dim tensor, clamped away from zero.

    H36 grafts on ||.||_2 rather than ||.||_F, which puts this on the step
    path: once per matrix per step, 1200 steps. The first implementation used
    `torch.linalg.matrix_norm(ord=2)` -- a full general SVD -- and it was
    measured, not guessed, to be unaffordable: the first `spec` run had not
    finished after 25 minutes against a ~8 minute baseline for the same arm.

    So this takes the largest eigenvalue of the Gram matrix instead, formed on
    the SMALLER side so the decomposition is as small as the matrix allows.
    `eigvalsh` is a far better-conditioned problem for cuSOLVER than a general
    SVD. scripts/snorm_bench.py prices both on the real layer shapes and
    checks this route against the exact SVD: agreement to 5.8e-5 relative,
    1.6x faster. The value is only ever consumed inside a scalar ratio, where
    5.8e-5 is nothing against a seed sd of ~2e-3 on the loss.

    Power iteration was measured too and REJECTED at 3.1e-2 relative error:
    arm B's output is a polar factor that has been row/column scaled, so its
    spectrum is spread but has no dominant gap -- precisely the case power
    iteration handles worst.
    """
    A = X.float()
    G = A.T @ A if A.shape[0] >= A.shape[1] else A @ A.T
    return torch.linalg.eigvalsh(G)[-1].clamp_min(0).sqrt().clamp_min(1e-12)


def shaped(G, mode, p=1.0, lam=0.0, hump_tally=None):
    """Exact-SVD spectral shaping. `hump_tally` is H42's per-update fallback.

    `hump_tally` is read by the `nshump` branch and by nothing else. Left at its
    default of None -- which is every call site outside the optimizer's own
    step, and every CPU proof script -- this function behaves exactly as it
    always has, including RAISING on a momentum where design 3 has no solution.
    Passed a HumpTally (the training path, which cannot afford to die mid-run),
    that ONE condition instead falls back to `nsgain:5:0` for that single
    update and is counted. See the `nshump` branch for why that is safe and
    docs/h42-preregistration.md S7 for why it does not confound the contrast.
    """
    U, S, Vh = torch.linalg.svd(G.float(), full_matrices=False)
    if mode == 'flat':          # Muon target
        f = torch.ones_like(S)
    elif mode == 'power':       # U S^p V^T  (p=0 -> Muon, p=1 -> raw)
        ratio = S / S.max()
        if p < 0:
            # (0/smax)**negative is +inf in torch, and that inf survives the
            # renormalisation below as an all-nan update -- a silent kill, in
            # that nothing reports it until the loss itself goes nan. Clamp the
            # RATIO rather than S so the guard is scale-invariant as the
            # momentum's magnitude drifts over training; it caps amplification
            # at POWER_RATIO_FLOOR**p. MEASURED: across the 96 layer-checkpoints
            # in results/round-02-spectra-h19.json the smallest ratio observed
            # is 3.2e-8, so at 1e-8 this never binds on real spectra -- it is a
            # guard, not a change of operator. p >= 0 is left bit-identical so
            # no existing ledger row moves.
            ratio = ratio.clamp_min(POWER_RATIO_FLOOR)
        f = ratio.pow(p)
    elif mode == 'floorpow':    # ((max(S, lam))/smax)^p  -- round 03's floored p<0
        # Round 03 (results/round-03-negative-exponent.txt) concluded that an
        # UNFLOORED p<0 puts essentially all of the update's energy in the
        # numerical null space, and that DynMuon's p=-0.25 is a different
        # operator because its Newton-Schulz polynomial floors it implicitly.
        #
        # That second half was recorded as an open question for several rounds
        # and is now RESOLVED TRUE against primary sources. DynMuon
        # (arXiv 2605.17109) dispatches p<0 to `fast_spectral`, which returns
        # C @ newton_schulz(Xn) with C the 2nd-order Taylor expansion of S^p
        # about S=I; its true-SVD path exists in the repo but is never called.
        # Since the NS factor is an odd polynomial it vanishes on the null
        # space and C @ 0 = 0, so DynMuon's gain at sigma=0 is ZERO rather than
        # divergent -- floored, exactly as round 03 guessed. Measured on the 96
        # real spectra in results/round-02-spectra-h19.json, its realised
        # exponent is -0.0003 in the tail (an identity bulk) against a nominal
        # p of -0.25. See docs/literature.md for the full reading.
        # It also required that any floor be recorded as part of the arm rather
        # than hidden in a guard. `lam` is that floor, in absolute singular-value
        # units, so the caller chooses it and the ledger records it.
        #
        # Two degeneracies make this arm self-controlling:
        #   lam = 0  ->  identical to mode 'power' (no clamp binds)
        #   p   = 0  ->  f = 1 identically, i.e. exact Muon, for ANY lam
        # so the C=0 column reproduces the unfloored sweep and the p=0 column
        # reproduces the EXACT POLAR FACTOR -- `shape:flat:1:0` / `nshrink:0`,
        # not NS5-Muon. The two are statistically indistinguishable in round 04
        # (1.1593 vs 1.1600, noise floor 0.0011) but they are different code,
        # and treating them as the same control is round 00's defect 2.
        ratio = S.clamp_min(lam) / S.max()
        if p < 0:
            ratio = ratio.clamp_min(POWER_RATIO_FLOOR)
        f = ratio.pow(p)
    elif mode == 'invert':      # deliberately inverted spectrum
        f = (S.max() / S.clamp_min(1e-12)).pow(0.5)
        f = f / f.max()
    elif mode == 'random':      # random gains, same subspaces
        f = torch.rand_like(S) + 0.5
    elif mode == 'nsgain':      # H41: NS5's OWN gain curve, and its rearrangements
        # H41 asks whether ORDER INVERSION is the active ingredient in Muon's
        # inexactness. Answering it needs a control that differs from Muon's
        # operator in the ordering ALONE, and every previous attempt at such a
        # control (round 13's `mono`) had to argue that it was "matched" on
        # some chosen summary. That argument is what this mode removes.
        #
        # Two facts make an exact control possible:
        #
        # 1. `ns_quintic` normalises by ||G||_F and then iterates
        #    X <- aX + b XX^T X + c (XX^T)^2 X, which in the singular basis is
        #    the SCALAR recurrence s <- a s + b s^3 + c s^5 applied
        #    independently to each s_i, leaving U and V untouched. So Muon's
        #    operator IS exactly U diag(f(s)) V^T for a computable f.
        #    scripts/h41_premise.py V1 verifies that against the shipped
        #    ns_quintic on this repo's real momenta: worst relative
        #    disagreement 2.07e-12.
        #
        # 2. f is NOT monotone. The single quintic decreases on
        #    (0.5545, 1.0501); the deployed 5-step composite has EIGHTEEN
        #    disjoint decreasing runs spanning (0.0041, 1.2636). On the
        #    equilibrated alpha=0.75 operand it reorders a median 0.4174 of
        #    all singular-value pairs, on 128/128 measured cells.
        #
        # So the perfect control for "does the ORDER matter" is the MONOTONE
        # REARRANGEMENT of f's own values. `lam` selects it:
        #
        #   lam = 0  the gains in NS5's own (non-monotone) order  -- TREATMENT
        #   lam = 1  the same gains sorted so the LARGEST gain goes to the
        #            LARGEST singular value  (order-preserving control)
        #   lam = 2  the same gains sorted the other way, so the largest gain
        #            goes to the SMALLEST singular value (order-reversing --
        #            the direction the winning tilt p<0 pushes)
        #
        # All three arms apply the IDENTICAL MULTISET of gains. Not "matched"
        # -- identical, elementwise, by construction. Therefore they agree
        # exactly on every symmetric functional of the gain curve: cap,
        # tail-energy share, every moment, the Frobenius norm of the output,
        # the nuclear norm, the whole singular-value distribution of the
        # update. F81 showed those global summaries cannot distinguish Muon's
        # quintic from the exact polar factor; here they cannot distinguish the
        # arms from EACH OTHER, because they are equal. The only remaining
        # degree of freedom is WHICH DIRECTION GETS WHICH GAIN.
        #
        # `p` is the step count (default 5 = deployed Muon). It is read as an
        # int; p=5 reproduces Muon's own curve.
        #
        # NOTE ON THE ROUTE. This is the exact-SVD path, so `nsgain:5:0` is not
        # bit-identical to `eqns` -- it computes the same MAP through a
        # different numerical route (fp32 SVD vs bf16 iteration). That is
        # deliberate and it is why lam=0 must be run as an arm rather than
        # assumed: it is the route-matched control for lam=1 and lam=2, so all
        # three contrasts hold the route fixed and vary only the permutation.
        steps = int(p) if p >= 1 else 5
        a_, b_, c_ = NS_QUINTIC
        x = S.double() / S.double().norm().clamp_min(1e-30)
        for _ in range(steps):
            x2 = x * x
            x = a_ * x + b_ * x2 * x + c_ * x2 * x2 * x
        srt = int(lam)
        if srt == 0:
            f = x
        elif srt == 1:
            # S arrives sorted DESCENDING, so descending gains give the
            # largest gain to the largest singular value.
            f = x.sort(descending=True).values
        elif srt == 2:
            f = x.sort(descending=False).values
        else:
            raise ValueError(
                f"nsgain lam must be 0 (NS order), 1 (order-preserving) or "
                f"2 (order-reversing), not {lam!r}")
        f = f.to(S.dtype)
    elif mode == 'nsperm':      # H41b: NS5's multiset at FIXED TILT AND ALIGNMENT
        # H41a's correction. Its three `nsgain` arms shared a gain multiset and
        # it argued from that to "only the order differs". That inference has a
        # hole: NEITHER LOG-TILT NOR ALIGNMENT IS A SYMMETRIC FUNCTIONAL OF THE
        # MULTISET -- both depend on the PAIRING with sigma, which is precisely
        # what a rearrangement varies. Measured, the three arms came out at
        # effective exponents +0.238 / +0.060 / -0.200 and at alignment cosines
        # 0.747 / 0.655 / 0.544, so H41a's ladder moved along axes this program
        # had already measured. Order was never isolated, whatever the ladder
        # meant. See docs/research-program.md, H41a.
        #
        # This mode removes BOTH confounds. Both arms carry NS5's own gain
        # multiset (bit-exactly, as before) AND are constructed to share NS5's
        # own log-tilt and its own alignment sum. What differs is the inversion
        # fraction:
        #
        #   lam = 0  pi_low   -- matched, FEW inversions
        #   lam = 1  pi_high  -- matched, MANY inversions
        #
        # so `nsgain:5:0` (Muon's own order, inversion 0.38-0.48) sits between
        # them at the same tilt and alignment, and the pair BRACKETS Muon
        # rather than sitting off to one side. If inversion is inert, these two
        # must tie.
        #
        # Holding only the tilt is NOT enough, and this is not hypothetical: an
        # earlier version of this mode did exactly that, and an independent
        # audit measured alignment still drifting by 10.5% of its own range,
        # with the sign REVERSED relative to H41a's ladder. That would have
        # left a win for either arm with a live alternative explanation.
        #
        # The construction is deterministic and cheap next to this path's exact
        # SVD; see steepest/perm.py for why both transposition effects are
        # closed-form, and scripts/h41b_construct.py for the proof on real
        # momenta through this very function.
        steps = int(p) if p >= 1 else 5
        a_, b_, c_ = NS_QUINTIC
        x = S.double() / S.double().norm().clamp_min(1e-30)
        for _ in range(steps):
            x2 = x * x
            x = a_ * x + b_ * x2 * x + c_ * x2 * x2 * x
        srt = int(lam)
        if srt not in (0, 1):
            raise ValueError(
                f"nsperm lam must be 0 (matched, few inversions) or "
                f"1 (matched, many inversions), not {lam!r}")
        f = matched_perm(S.double(), x, low=(srt == 0)).to(S.dtype)
    elif mode == 'nshump':      # H42 design 3: NS5's hump FAMILY, random DIRECTIONS
        # H42's surviving design. nsgain/nsperm vary the ORDER of NS5's gains;
        # this varies the SHAPE of NS5's hump while holding, EXACTLY, the two
        # scalars this program has already measured as active: the log-log tilt
        # (F7/F34) and the polar inexactness relF (F80). With both held and the
        # hump orthogonal to {1, x_c}, only the hump's DIRECTION is free -- so
        # this arm asks the one open H42 question: is NS5's particular hump
        # special, or would any deviation of the same size, at the same tilt and
        # the same inexactness, do as well? The falsifier is a tie against
        # nsgain:5:0 (r = REF).
        #
        # `p` is the DRAW INDEX r, read as an integer (NOT a tilt, NOT a step
        # count): r = -1 is NS5's own hump and reproduces nsgain:5:0 bit-for-bit
        # through the identical decompose->exp path, r = 0..255 are the random
        # directions F86 PCA-cleared. The direction is a PURE FUNCTION OF r --
        # an explicitly seeded generator, never the ambient RNG -- so the spec
        # string shape:nshump:R:0 fully determines the operator and the ledger
        # row that records it is reproducible independent of seed, layer or step.
        #
        # The construction (Chebyshev direction, Gram-Schmidt onto the {1, x_c}
        # complement, per-draw amplitude bisection to hold relF) lives in
        # steepest/hump.py, copied byte-for-byte from the F86 probe
        # scripts/h42_hump_span.py so F86's clearance transfers to this arm;
        # scripts/h42_construct.py proves the two families are equal and
        # scripts/h42_construct_mutate.py mutation-tests that proof. Holding relF
        # by BISECTION and not by a fixed hump norm is load-bearing: exp() is
        # nonlinear, so a fixed-norm peaky hump drifts relF ~0.09 (F86) and
        # re-opens the design-1 confound.
        #
        # `lam` is reserved and must be 0; an out-of-range `lam` or `p` raises
        # rather than coercing, exactly as nsgain raises for lam outside {0,1,2}.
        if lam != 0:
            raise ValueError(
                f"nshump lam is reserved and must be 0 (the draw index lives in "
                f"`p`); got {lam!r}. An illegal token must fail, not coerce.")
        # THE INFEASIBLE-UPDATE FALLBACK (docs/h42-preregistration.md S7).
        #
        # Design 3 has NO SOLUTION on an ill-conditioned momentum -- NS5's own
        # pure-tilt curve is already more inexact than NS5 itself, so no hump
        # amplitude can hold relF -- and hump.py refuses to ship a mis-calibrated
        # arm there. Measured on results/round-02-spectra-h19.json that is 0/24
        # of the step0 spectra feasible, 2/24 at step100, 16/24 at step400,
        # 18/24 at step1200: a raise on the step path would kill an nshump run
        # inside its first hundred steps, so the arm could never be measured at
        # all. This is the wiring that lets it run.
        #
        # FOUR PROPERTIES, each load-bearing and each checked in
        # scripts/h42_construct.py section 8:
        #
        #  1 OPT-IN. Without a tally the exception propagates untouched, so
        #    every existing caller -- and every CPU proof that the operator
        #    REFUSES the infeasible case (section 5) -- is unchanged. The
        #    training path is the only caller that passes one.
        #  2 PER-UPDATE, NOT LATCHED. The state is a counter, never a flag: the
        #    next update re-solves and uses the hump the moment the momentum is
        #    well conditioned again. Since infeasibility is an early-training
        #    phenomenon, latching would silently convert the whole run into
        #    nsgain after its first bad step.
        #  3 IDENTICAL ACROSS ARMS. The fallback curve is NS5's own, and reading
        #    the line is the proof: `ns5_curve(S)` takes the spectrum ALONE. The
        #    draw index `p` -- the only thing that distinguishes one nshump arm
        #    from another, direction r included -- does not reach it. So on an
        #    infeasible update every arm, reference included, applies exactly
        #    the same update; the infeasible fraction DILUTES the contrast
        #    rather than biasing it. `nshump:-1` is nsgain:5:0 bit-for-bit
        #    anyway (section 1), so the reference arm does not even notice.
        #  4 ONLY THE MATHEMATICALLY-UNDEFINED CASE. `except HumpInfeasible`,
        #    never `except ValueError` and never `except Exception`: the
        #    overflow guard, the post-convergence miss and the out-of-range spec
        #    index all still crash the run. A blanket catch here would turn a
        #    typo'd draw index into a silent nsgain arm, which is the exact
        #    class of defect (a null arm passing on a swallowed branch) this
        #    program has already been burned by.
        try:
            f = nshump_curve(S, p).to(S.dtype)
        except HumpInfeasible:
            if hump_tally is None:
                raise
            f = ns5_curve(S).to(S.dtype)
            hump_tally.fallback += 1
        else:
            if hump_tally is not None:
                hump_tally.feasible += 1
    elif mode == 'mono':        # round 13: a random MONOTONE curve at a matched tilt
        # The null the exponent search never tested. Every arm in the winning
        # band -- power -0.1, power -0.25, split -0.1, split -0.25 -- lands at
        # d = -0.007 despite spanning 3.5x in RMS log-tilt (0.117 to 0.403) and
        # 8x in endpoint ratio. That is a PLATEAU, not a fitted optimum. And
        # split +0.25 has exactly the same tilt magnitude as split -0.25 (0.2918)
        # while losing 0.0722, so the effect is about DIRECTION, not distance
        # from flat.
        #
        # Which leaves one hypothesis standing that no round has tried to kill:
        # that any monotone curve boosting small singular values, at any tilt in
        # the band, buys the same fixed -0.007 -- and the power law is not
        # special at all. This mode draws exactly that: a random monotone gain
        # curve whose RMS log-deviation is set to `p` and whose shape is
        # otherwise arbitrary. `lam` selects the curve.
        #
        # A curve here is a cumulative sum of random positive increments. The
        # trap, and it caught this code twice: **i.i.d. increments of ANY
        # distribution self-average by the CLT into a straight line in index.**
        # The first version drew Exponential increments and produced three
        # "random" curves 0.007 apart while sitting 0.075 from the power law.
        # The second version drew Gamma(alpha) with alpha log-uniform per curve,
        # which was verified to span -- but only in ROUGHNESS. An independent
        # audit put 98.2% of the family's variance on a single principal
        # component, and that component was the straight index ramp: |cos| to it
        # was 0.999 / 0.997 / 0.980 for the three pre-registered seeds, and the
        # index at which half the rise had happened sat at 0.45-0.51 for 88% of
        # 200 seeds. Varying the increment DISTRIBUTION cannot escape the CLT.
        #
        # What escapes it is varying the increments' expected SIZE with index.
        # Weighting by a Beta density over the index does that: `a < b` puts the
        # rise at low index (the top of the spectrum, where the power law puts
        # it -- half its rise is inside the first 6.5% of indices), `a > b` puts
        # it in the tail, `a = b = 1` recovers the old uniform behaviour. So the
        # family now spans WHERE the tilt sits, which is the axis round 13 is
        # actually about, while alpha still varies how jumpy it is.
        #
        # Draws are cached on (p, seed, n, device) so a curve is FIXED for the
        # whole run -- a curve resampled per step would be a noise injection, a
        # different experiment. `p` belongs in that key: without it the cache
        # silently served a tilted curve for a p=0 request.
        n = S.numel()
        ck = (float(p), int(lam), n, str(S.device))
        lf = _MONO_CACHE.get(ck)
        if lf is None:
            import numpy as _np
            rs = _np.random.default_rng(int(lam) * 1_000_003 + n)
            alpha = float(10.0 ** rs.uniform(-1.7, 0.3))
            m = max(n - 1, 1)
            a = float(10.0 ** rs.uniform(-0.52, 0.78))
            b = float(10.0 ** rs.uniform(-0.52, 0.78))
            x = (_np.arange(m) + 0.5) / m
            w = x ** (a - 1.0) * (1.0 - x) ** (b - 1.0)
            # Normalise then floor, so a sharply peaked Beta still leaves every
            # increment strictly positive and the curve strictly monotone.
            w = w / w.max() + 1e-3
            e = w * rs.gamma(alpha, size=m)
            v = _np.concatenate([[0.0], _np.cumsum(e)])[:n]
            v = v - v.mean()
            # Exact target RMS. Renormalisation later shifts log f by a constant,
            # which leaves this centred quantity untouched, so the tilt the arm
            # declares is the tilt it trains with.
            r = float((v ** 2).mean() ** 0.5)
            if r <= 0.0:
                raise ValueError(
                    f'mono: degenerate curve for seed {int(lam)} at n={n} '
                    f'(zero spread). Refusing to return a flat curve for '
                    f'p={float(p)!r}, which would be a silent no-op arm.')
            v = v * (float(p) / r)
            lf = torch.as_tensor(v, dtype=torch.float64, device=S.device)
            _MONO_CACHE[ck] = lf
        # S is sorted descending, so index increases as sigma falls; a curve
        # increasing in index boosts SMALL singular values, the same direction
        # a negative exponent tilts.
        f = lf.to(S.dtype).exp()
    elif mode == 'split':       # H20: independent exponents above/below the median
        # The power family f = (sigma/sigma_max)^p ties two things together with
        # one parameter: how much the LARGEST direction dominates the step, and
        # how much of the update reaches the sub-noise tail. Round 04 found no
        # single scalar that orders the arms by loss, but a two-factor account
        # fits every one. This unties the knobs so the two can be varied
        # independently.
        #
        # `p` is the exponent above the median singular value and `lam` is the
        # exponent below it, both measured relative to sigma_med so the curve is
        # CONTINUOUS at the split -- a discontinuity there would be a third
        # difference between arms and would confound the comparison.
        #
        # Self-controlling by construction: p == lam reproduces mode 'power'
        # exactly (up to the renormalisation, which is scale-invariant), so the
        # diagonal of any p_top x p_tail grid re-runs the existing family and
        # any disagreement with the ledger is a bug in this branch.
        smed = S.median()
        ratio = (S / smed.clamp_min(1e-30)).clamp_min(POWER_RATIO_FLOOR)
        f = torch.where(S >= smed, ratio.pow(p), ratio.pow(lam))
    elif mode == 'topq':        # how CONCENTRATED is the top effect? (see F15)
        # F8 put essentially the whole p<0 effect above the median, and F10/F11
        # proved that a five-step polynomial can only ever produce an IDENTITY
        # bulk (every odd polynomial has phi(0)=0, so the bulk exponent is
        # pinned at +1). This mode is the intersection of those two facts: tilt
        # the top `1-lam` fraction of the spectrum by `p`, and leave everything
        # below it exactly alone.
        #
        # `lam` is the QUANTILE of the cut, not an exponent, which is the one
        # place this family departs from the rest of `shaped`. It is spent that
        # way because the bulk exponent is not a free parameter any more -- the
        # bound fixes it at identity -- so the interesting third knob is WHERE
        # the cut falls, and `split` hard-codes that at the median.
        #
        # Referencing the ratio to sigma_q makes the curve continuous at the cut
        # for free: below it f = ratio^1 = ratio, above it f = ratio^p, and both
        # equal 1 at sigma = sigma_q. A discontinuity there would be a second
        # difference between arms and would confound the comparison.
        #
        # Self-controlling by construction, and this is the load-bearing check:
        #   lam = 0.5  ->  BIT-IDENTICAL to `split:p:1.0`
        #   p   = 0    ->  f = 1 above the cut, ratio below: NOT Muon, it is the
        #                  identity-bulk control, which is round 11's control.
        # so round 11's runs ARE the lam=0.5 column of any sweep over this
        # family and do not need to be re-run -- 135 min of GPU, and an exact
        # self-control rather than an approximate one.
        #
        # That first equivalence is why the cut is an ORDER STATISTIC and not
        # `torch.quantile`. MEASURED: torch.median takes the lower of the two
        # middle elements while torch.quantile(0.5) averages them, so on the
        # even-length spectra every real layer has (768, 3072) the two cut at
        # different places and the operators differ by 4.0e-04 relative -- small
        # enough to look like noise in a diff and large enough to make the
        # comparison a different arm. kthvalue(ceil(q*n)) reproduces
        # torch.median exactly at q=0.5 for BOTH parities.
        n = S.numel()
        k = max(1, min(n, math.ceil(float(lam) * n)))
        sq = S.kthvalue(k).values
        ratio = (S / sq.clamp_min(1e-30)).clamp_min(POWER_RATIO_FLOOR)
        f = torch.where(S >= sq, ratio.pow(p), ratio)
    elif mode == 'topflat':     # is it the SHAPE of the top, or just the top?
        # The mechanism question behind the whole p<0 result (see
        # docs/theory-why-p-negative.md S3) is whether sigma^p matters as a
        # CURVE or whether all that matters is that the dominant subspace gets
        # attenuated. This mode is the controlled answer.
        #
        # It is `topq` with the top block's gains replaced by their own RMS, so:
        #   - the bulk is BIT-IDENTICAL to topq's bulk (same cut, same ratio)
        #   - the top block's total squared mass is IDENTICAL to topq's, because
        #     sum(rms^2) over the block == sum(g^2) over the block by definition
        #   - the ONLY surviving difference is the shape WITHIN the top block
        # so topflat:p:q vs topq:p:q is a single-variable comparison, which is
        # the discipline round 00's defect 2 cost us for not having.
        #
        # Matching by RMS rather than by a free constant is what makes it
        # parameter-free: there is no c to tune and therefore no way to tune it
        # into or out of a win. p=0 collapses it onto topq exactly, since the
        # RMS of a block of ones is one.
        #
        # If this matches topq, the expensive part of the operator is
        # unnecessary and a subspace method suffices -- no accurate singular
        # values needed, just the dominant subspace.
        n = S.numel()
        k = max(1, min(n, math.ceil(float(lam) * n)))
        sq = S.kthvalue(k).values
        ratio = (S / sq.clamp_min(1e-30)).clamp_min(POWER_RATIO_FLOOR)
        top = S >= sq
        g = ratio.pow(p)
        rms = g[top].pow(2).mean().sqrt()
        f = torch.where(top, rms.expand_as(S), ratio)
    elif mode == 'kaon':        # arXiv:2605.11181 Alg. 2 -- chaotic pseudorandom gains
        # Kaon's matrix iteration X <- 4.1 (I - X X^T)^2 X is unitarily
        # covariant and acts only through X X^T, so it never mixes singular
        # directions and reduces EXACTLY to this scalar map on the singular
        # values. That reduction is not assumed: it is verified to 3e-14
        # against the literal matrix form, and the left singular subspace is
        # verified preserved to 1e-13, by
        # `experiments/kaon_tail_energy.py --self-test`.
        #
        # Applying it here rather than as a separate matrix routine means Kaon
        # goes through the same normalisation, dtype and batching path as every
        # other arm, so a Kaon-vs-power comparison differs in the gain curve
        # ALONE. `p` is the iteration count (the paper's T), defaulting to the
        # deployed depth of 5; the ledger records it either way.
        x = S / S.norm().clamp_min(1e-12)          # X_0 = G / ||G||_F
        for _ in range(int(p) if p >= 1 else KAON_STEPS):
            x = KAON_LAMBDA * x * (1.0 - x * x) ** 2
        f = x / KAON_RESCALE
    elif mode == 'shrink':      # sigma / sqrt(sigma^2 + lam^2)
        f = S / torch.sqrt(S * S + lam * lam)
    else:
        raise ValueError(mode)
    out = (U * f) @ Vh
    return out * (S.numel() ** 0.5 / out.norm().clamp_min(1e-12))


SPECTRAL = ('gain', 'nsf32', 'shuffle', 'jitter', 'band', 'bandinv', 'rot')

# Of those, only these genuinely need a decomposition. The gain interpolation
# does not: its endpoints share singular vectors, so it reduces to a convex
# combination of two Newton-Schulz outputs (MEASURED 3.7x Muon vs 29x for the
# SVD route, agreeing to 1.2e-4). Keeping the split explicit matters because
# the cheap route is only valid for curves that are affine in the two
# endpoints -- shuffling, jittering and masking gains are not.
NEEDS_SVD = ('shuffle', 'jitter', 'band', 'bandinv')


def _profile(rho, gamma, snorm, null_edge=False):
    """The retention weighting applied to (A^T A)'s eigen-directions.

    `rho` arrives already normalised to a maximum of 1. The clamp is on rho
    in rho's own units so it stays interpretable: gamma < 0 inverts the
    profile, so an unclamped direction with no retention would receive
    unbounded gain, and 1e-2 sits well below the 1/sqrt(24) = 0.204
    random-walk floor F59 measured -- it binds only on directions carrying
    no motion at all.

    WHICH IS THE PROBLEM `null_edge` EXISTS FOR. On a (384, 1024) matrix
    A^T A is 1024x1024 with rank at most 384, so 640 of its eigenvalues are
    zero STRUCTURALLY -- not small, not noisy, zero because the matrix
    cannot have more. Measured across all four shapes, the smallest REAL
    rho is 0.3987, so the 1e-2 clamp sits 40x below anything the data
    contains: it never binds on a real direction and binds on every
    structural null. It is therefore not a numerical guard at all, it is an
    undeclared hyperparameter that decides the whole gamma < 0 arm.

    What it decides, measured on real dumped momenta (blocks.3.down.weight,
    energy share of the update landing in A's null space; plain muon, w = I,
    puts 39.89% there):

        gamma = -1   clamp -> 99.97%     the update is essentially ALL
                                         null space, gain 100 on 640
                                         directions carrying no motion
        gamma = +1   clamp ->  0.01%     40% of muon's update DISCARDED,
                                         for a reason with no retention
                                         content in it

    So both signs are dominated by the clamp constant rather than by gamma,
    and `snorm` does not repair either -- it rescales the profile but
    preserves its ordering, so the null directions keep their rank.

    `null_edge` clamps rho at the smallest rho the SPECTRUM ITSELF contains
    instead of at 1e-2: the profile is extended to the undefined directions
    by continuity from the nearest observed value, which introduces no
    constant. Nulls are then treated as the least-retained real direction,
    which is the closest thing to a defensible reading of rho = 0, and the
    gain at gamma = -1 is bounded by 1/0.3987 = 2.51 rather than by 100.

    A weight of exactly 1 on the nulls was tried first and measured worse:
    it means "maximally retained", so at gamma = +1, where every real
    direction gets rho <= 1, the nulls become the HIGHEST-weighted
    directions in the operator and their energy share rises to 49.67%,
    above muon's own 39.89%. Recorded so it is not retried.

    The 1e-3 rank threshold separates the two populations with three orders
    of magnitude of margin on both sides: float32 eigh noise on a 1024-wide
    gram sits near max(n, m) * eps = 1.2e-4, and the smallest real rho is
    0.3987.

    `snorm` divides the profile by its own maximum. Because the weight
    matrix V diag(profile) V^T is symmetric PSD, its eigenvalues ARE the
    profile, so this pins ||w||_2 = 1 EXACTLY and at no cost -- no second
    decomposition, no power iteration. That matters: power iteration was
    measured at 2.9e-02 relative error after 40 sweeps on the (384, 1024)
    gamma = +1 case, because concentrating a profile does not by itself
    open a spectral gap, and an exact norm via a second eigh would double
    the very cost this operator is already too expensive for.
    """
    if null_edge:
        real = rho >= 1e-3
        floor = rho[real].min() if bool(real.any()) else rho.new_tensor(1.0)
    else:
        floor = 1e-2
    d = rho.clamp_min(floor).pow(gamma)
    return d / d.max().clamp_min(1e-30) if snorm else d


class Muon(torch.optim.Optimizer):
    """variant:
       'muon'      reference
       'shape'     exact SVD shaping (round-00 ablation; set mode/p/lam)
       'ashape'    H24: shape ADAM's RMS update a=m_hat/(sqrt(v_hat)+eps) by
                   the spectral exponent instead of the momentum. ashape_src
                   ='a' shapes Adam's update (the hypothesis); ='m' shapes the
                   Nesterov blend and is the WIRING CONTROL that reproduces
                   'shape' bit for bit. Takes mode/p/lam like 'shape', plus
                   ashape_src.
       'shrink'    Gram+ridge spectral shrinkage (round-00)
       'nshrink'   H19 (round-02): noise-anchored shrinkage through the EXACT
                   SVD route. o = shaped(u, 'shrink', lam=C*edge_hat), with
                   edge_hat the estimated Bai-Yin noise edge of the Nesterov
                   blend (steepest/noise.py). `lam` has units of a singular
                   value, so C is measured in noise-edges -- unlike 'shrink',
                   whose lam_scale is multiples of the RMS singular value and
                   drifts 13x against the floor (results/round-02-spectra-h19,
                   AGENTS.md). At C=0, lam=0 and f=S/sqrt(S^2)=1 identically, so
                   nshrink:0 IS the exact polar factor and goes through exactly
                   the same code as C>0 -- there is no Gram-route confound
                   (round 00's defect 2). Takes C in `nshrink_c`.
       'nfloor'    round 03's prescription, and H19's machinery pointed the
                   other way: amplify the tail as S^p with p<0, but CAP the
                   amplification at a floor anchored to the measured noise
                   edge. o = shaped(u, 'floorpow', p, lam=C*edge_hat). Round 04
                   showed attenuating the sub-noise tail costs 61-76 sigma and
                   that Muon itself applies no threshold there, so the open
                   question is not whether to suppress the tail but whether it
                   can be amplified without the unbounded blow-up round 03
                   measured. C=0 is the unfloored operator ('shape:power:p:0')
                   and p=0 is the exact polar factor ('nshrink:0'), both
                   bit-for-bit; neither is NS5-Muon, which is a separate arm.
                   Takes p in `p`, C in `nshrink_c` (same units: noise-edges).
       'tr'        spectral trust region: per-layer Polyak step size
       'gain'      H6: interpolate Muon's own gain curve -> exact polar
       'nsf32'     Muon's curve in float32 (bridge arm). NOTE, because the
                   old one-liner here read "through the SVD path" and that
                   misleads: this arm does NOT take an SVD. It is DISPATCHED
                   through the batched SPECTRAL branch (it is listed in
                   SPECTRAL, so `_orth_batched` handles it), but what that
                   branch runs for it is `ns_quintic(U, dtype=float32)` --
                   the SAME matmul iteration as plain `muon`, at higher
                   precision, and RAW (no sqrt(r) renormalisation, unlike
                   `shaped`). That makes `muon:k` vs `nsf32:k` a clean
                   precision contrast at fixed normalisation. Because the
                   SPECTRAL branch `continue`s before `_orth` is reached,
                   the `nsf32` branch inside `_orth` is unreachable.
       'shuffle'   Muon's gains, randomly reassigned across singular values
       'jitter'    flat gains x uniform noise of amplitude `alpha`
       'band'      hard rank-band mask, top `frac` of directions kept
       'bandinv'   the complement of 'band'
       'rot'       H12: exact polar factor, singular *vectors* perturbed by
                   `alpha`, spectrum left exactly flat. The only arm here whose
                   error is not spectral. rot:0 is gain:1 by construction.
       'preorth'   orthogonalize the gradient, *then* average (ordering test)
       'polaronly' orthogonalize the gradient, no momentum at all
       'white'     family A (round 03/H16): polar(M Sd^-p), the isometric
                   family. p=0 is Muon, p=1 is Newton-Muon. Needs `whiten`.
       'wtr'       family B (round 03/H16): polar(M Sd^-p) Sd^-p, which leaves
                   the Stiefel manifold. p=0 is Muon, p=1/2 is H16. Needs
                   `whiten`. Both take the exponent in `p` and the covariance
                   estimator in the `whiten` kwarg; at p=0 both are bit-
                   identical to muon.

    The variants in SPECTRAL go through one batched SVD per distinct parameter
    shape rather than one per matrix. With 24 matrices in 4 shapes that is
    MEASURED at 307 ms/step (`results/round-01-svd-bench.txt`, `svd default`)
    against 730 ms for float64 `eigh`. The 129-vs-306 figure that used to sit
    here appears in no result file; the batched-vs-unbatched saving is real but
    has not been measured separately from the driver choice.

    The 'tr' variant is the point of this file. Muon solves the fixed-radius
    LMO  argmin_{||D||<=rho} <G,D>, with rho supplied by hand. The penalized
    form has a closed-form optimal radius

        eta* = ||G||_nuclear / L ,     L = spectral-norm smoothness,

    and both quantities are nearly free here:
      * ||G||_nuclear = <G, polar(G)>, and polar(G) is already computed;
      * consecutive Muon iterates differ by *exactly* eta in spectral norm
        (the update is spectrally normalized by construction), so
            L ~ ||G_t - G_{t-1}||_nuclear / (eta_{t-1} * scale)
        needs only one extra polar on the gradient difference, amortized
        over `l_every` steps.
    No other optimizer family gets the denominator this cheaply.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 weight_decay=0.0, variant='muon', ns_steps=5,
                 ns_coeffs=NS_QUINTIC,
                 mode='flat', p=1.0, lam_scale=0.0, renorm=True,
                 trust=1.0, l_every=8, l_beta=0.9,
                 alpha=0.0, frac=0.5, snorm='spec', driver=None, whiten=None,
                 nshrink_c=0.0, f2x2_dir='muon', f2x2_mag='muon',
                 ashape_src='a', frame_beta=0.0, vsplit_part='full',
                 equil_src='g', equil_mem='ema', equil_alpha=0.5,
                 equil_out=0.0, equil_polar='svd', equil_side='rc',
                 equil_graft='fro', equil_k=1, equil_beta=0.5,
                 equil_pe_steps=None, equil_wbeta=0.0, equil_blk=0,
                 equil_snr=0.0, equil_ms=0.0, equil_sub=0.0, equil_act=False,
                 actstat=None,
                 equil_wg_period=1, trust_gamma=0.0, pn_beta=0.0, db_tau=0.0,
                 mcm=False, mp_period=1, mp_stagger=False, sm_p=2.0, polar_deg=5, shr=1.0, wlam=0.0, agc=0.0, wp=0.0,
                 sec=False,
                 reten_gamma=0.0, reten_beta=0.958, reten_mode='off',
                 reten_route='eigh', reten_norm='fro', reten_null='clamp'):
        # `_ashape` branches `if src == 'a' ... else m`, so before this guard
        # ANY unrecognised value silently ran the WIRING CONTROL while the
        # caller believed it was running the hypothesis arm. `build_opt`
        # validated the spec string, but scripts/frame_wiring.py and
        # scripts/vsplit_wiring.py construct Muon directly with a literal
        # `ashape_src='a'`, so a typo there bypassed every check. That is the
        # F8 dispatch failure with the sign reversed -- it degrades to the
        # control, so it produces a null rather than a false positive, which
        # is the harder kind to notice. Found by scripts/ashape_wiring.py.
        if ashape_src not in ('a', 'm'):
            raise ValueError(
                f"ashape_src must be 'a' (Adam's RMS-normalised update, the "
                f"hypothesis) or 'm' (the Nesterov blend, the wiring "
                f"control), not {ashape_src!r}. An unrecognised value used to "
                f"fall through to 'm' silently.")
        # R38F exposes alternate quintic coefficients only on the eqns: route.
        # The default above is deliberately the imported NS_QUINTIC object
        # itself -- not None, not tuple(NS_QUINTIC), and not three repeated
        # literals. `ns_quintic` has that exact object as its own default, so
        # every arm already in the ledger passes the identical tuple through
        # the identical arithmetic path even though `_equil` now names the
        # argument explicitly. A None-check at the call site would create two
        # paths and make bit-exactness a coincidence rather than a guarantee.
        super().__init__(params, dict(
            lr=lr, base_lr=lr, momentum=momentum, nesterov=nesterov,
            weight_decay=weight_decay, variant=variant, ns_steps=ns_steps,
            ns_coeffs=ns_coeffs,
            mode=mode, p=p, lam_scale=lam_scale, renorm=renorm, trust=trust,
            l_every=l_every, l_beta=l_beta, alpha=alpha, frac=frac,
            snorm=snorm, driver=driver, nshrink_c=nshrink_c,
            f2x2_dir=f2x2_dir, f2x2_mag=f2x2_mag, ashape_src=ashape_src,
            frame_beta=frame_beta, vsplit_part=vsplit_part,
            equil_src=equil_src, equil_mem=equil_mem,
            equil_alpha=equil_alpha, equil_out=equil_out,
            equil_polar=equil_polar, equil_side=equil_side,
            equil_graft=equil_graft, equil_k=equil_k, equil_beta=equil_beta,
            # H38. None -- not 5 -- when the `pe<k>` token is absent, so the
            # branch below is not even reached and every eqns: row already in
            # results/ledger.jsonl runs the identical sequence of tensor ops it
            # always did. Same rule `ns_steps` follows on this route.
            equil_pe_steps=equil_pe_steps, equil_wbeta=equil_wbeta,
            equil_snr=equil_snr, equil_ms=equil_ms, equil_sub=equil_sub,
            equil_act=equil_act,
            pn_beta=pn_beta, db_tau=db_tau, mcm=mcm, mp_period=mp_period,
            mp_stagger=mp_stagger, sm_p=sm_p, polar_deg=polar_deg,
            sec=sec, shr=shr, wlam=wlam, agc=agc, wp=wp,
            equil_blk=equil_blk, equil_wg_period=equil_wg_period,
            trust_gamma=trust_gamma,
            reten_gamma=reten_gamma, reten_beta=reten_beta,
            reten_mode=reten_mode, reten_route=reten_route,
            reten_norm=reten_norm, reten_null=reten_null))
        # WhitenState is optimizer-level, not a param-group hyperparameter: it
        # carries the forward hooks and the cached Sd^-p, shared across all
        # matrices. None for every variant except white/wtr.
        self.whiten = whiten
        # Optimizer-level like `whiten`, not a group hyperparameter: the
        # hooks live on the model, so the state is shared by every group.
        self.actstat = actstat
        self._n_upd = 0
        self._k = 0
        # Opt-in instrumentation, OFF by default so no existing run changes
        # behaviour or cost. When True, `step()` stashes ||o||_F -- the norm of
        # the orthogonalised update BEFORE lr and the sqrt(max(1,dout/din))
        # scale -- into state[p]['upd_fro'] on both apply paths. Stored as a
        # python float rather than a tensor: 24 matrices x 1200 steps of cloned
        # updates is memory this repo does not have to spend, and only the norm
        # is ever read. That float() is a GPU sync per parameter per step,
        # which AGENTS.md warns about for the *default* path; it is the price
        # of the probe and is why the flag defaults off.
        self.probe_updates = False
        # Opt-in instrumentation for round 17's f2x2, OFF by default. When True,
        # the f2x2 branch stashes the full pre-lr update vector u = dir*mag (and
        # m_eff, a) into state[p]['f2x2'] so the CPU self-test can read the real
        # code path rather than a reimplementation. Same cost/behaviour caveat
        # as probe_updates, hence default off.
        self.probe_f2x2 = False
        # H42's realised feasible fraction. Two ints, and the ONLY state the
        # infeasible-update fallback keeps -- a counter rather than a flag, so
        # the fallback is per-update and can never latch. Non-hump arms never
        # reach the increment (it lives inside `shaped`'s nshump branch), so
        # for them this is an unread attribute and their step is unchanged in
        # both bits and cycles. Read it back with `hump_stats()`.
        self.hump_tally = HumpTally()

    def hump_stats(self):
        """This run's realised nshump feasibility, or None if it never ran one.

        docs/h42-preregistration.md S7 requires the feasible fraction to be
        reported WITH the result: the fallback makes infeasible updates
        identical across arms, so the feasible fraction is exactly the fraction
        of updates on which the arms could differ at all, and it therefore
        bounds the stage's power. The banked-spectra figure (36/96) is a proxy
        measured on another run's checkpoints; this is the run's own.

        None -- not a zero row -- when no hump update ever ran, so `train.run`
        can attach it unconditionally and no non-hump arm's ledger row grows a
        field it has no measurement for.
        """
        return self.hump_tally.asdict() if self.hump_tally.total else None

    def _gain_fn(self, grp, fro):
        """The gain curve for a decomposition-based variant. `fro` is
        per-matrix and must broadcast against S, so it is shaped (b, 1) in the
        batched path."""
        v = grp['variant']
        if v == 'shuffle':
            return gain_shuffle(fro, grp['ns_steps'])
        if v == 'jitter':
            return gain_jitter(grp['alpha'])
        return gain_band(grp['frac'], invert=(v == 'bandinv'))

    def _split_budget(self, shape, k):
        """H129's Frobenius budget match for a k-way row split.

        k block polars carry `k * min(m/k, n)` unit singular values against the
        fused `min(m, n)`, so a raw concatenation is a strictly bigger step.
        Without this factor a split arm would measure step size rather than the
        operator -- the error findings-round-06 caught, where an apparent
        superadditivity vanished once the step size was matched. For the (3d, d)
        qkv this is exactly 1/sqrt(3) for both the role and the head split, and
        it coincides with spectral-norm matching for the role split.
        """
        m, n = shape
        return (min(m, n) / (k * min(m // k, n))) ** 0.5

    def _orth(self, u, grp):
        """The direction map for the non-batched variants."""
        variant = grp['variant']
        if variant == 'shape':
            # `lam` means different things to different shaping modes, and this
            # dispatch used to rescale it unconditionally. That was a real bug,
            # found in round 12's build and recorded here so it cannot return.
            #
            # For 'shrink' (f = S/sqrt(S^2+lam^2)) and 'floorpow' (S clamped
            # below at lam) the parameter has UNITS OF A SINGULAR VALUE, so the
            # spec carries a `lam_scale` in multiples of the RMS singular value
            # ||u||_F/sqrt(r) and the rescaling below is what gives it meaning.
            #
            # For 'split' (bulk EXPONENT) and 'topq'/'topflat' (a QUANTILE in
            # [0,1]) the parameter is dimensionless, and multiplying it by the
            # RMS singular value is meaningless. MEASURED: on a 768x768 layer
            # the factor is 0.027, so the spec `shape:split:-0.25:1.0` -- which
            # declares an identity bulk -- actually ran a bulk exponent of
            # 0.027, i.e. an almost perfectly FLAT bulk, and the value drifted
            # per layer (0.054 on 3072x768) and per step as ||u||_F moved.
            #
            # The affected arms were exactly those with a nonzero lam under a
            # dimensionless mode: 18 of 491 ledger rows, quarantined into
            # results/ledger-quarantine-lam-bug.jsonl. Modes ignoring lam
            # ('flat', 'power', 'invert', 'random', 'kaon') were never affected,
            # and neither was any `split:p:0` arm, because 0 is a fixed point of
            # the rescaling -- which is why most of the program survives it.
            lam = grp['lam_scale']
            if grp['mode'] in LAM_IN_SIGMA_UNITS:
                lam = lam * u.float().norm() / (min(u.shape) ** 0.5)
            return shaped(u, grp['mode'], grp['p'], lam,
                          hump_tally=self.hump_tally).to(u.dtype)
        if variant in NEEDS_SVD:
            f = self._gain_fn(grp, u.float().norm())
            return shape_spectrum(u, f, grp['snorm'],
                                  driver=grp['driver']).to(u.dtype)
        if variant == 'gain':
            return gain_interp_ns(u, grp['alpha'], grp['ns_steps']).to(u.dtype)
        if variant == 'rot':
            return orth_perturb(polar_ns(u), grp['alpha']).to(u.dtype)
        if variant == 'nsf32':
            return ns_quintic(u, steps=grp['ns_steps'],
                              dtype=torch.float32).to(u.dtype)
        return ns_quintic(u, steps=grp['ns_steps']).to(u.dtype)

    def _white(self, u, grp, minv):
        """Families A ('white') and B ('wtr'): the whitened polar update.

            A(p) = polar(M Sd^-p)
            B(q) = polar(M Sd^-q) Sd^-q

        `minv` is the cached Sd^-p for this parameter, or None at p=0. At p=0
        this returns the bare Muon path so white:0 is bit-identical to muon --
        not almost -- rather than trusting M @ I to survive a TF32 matmul
        unchanged. The Sd^-p multiply is float32 because it amplifies the input
        directions the data visits least, which is where a bf16 estimate is
        already worst; the polar itself stays Muon's bf16 quintic, so A and B
        differ from muon only by the float32 whitening they add.
        """
        if minv is None:
            return ns_quintic(u, steps=grp['ns_steps']).to(u.dtype)
        polar = lambda X: ns_quintic(X, steps=grp['ns_steps']).float()
        o = apply_family(u.float(), minv, grp['variant'], polar)
        return o.to(u.dtype)

    def _advance_v(self, g, st):
        """Advance the shared second-moment EMA and its own step counter.
        MUST be called exactly once per parameter per step by every arm that
        uses it, so that cells which never read `a` still see bit-identical
        buffers on identical gradients."""
        if 'v' not in st:
            st['v'] = torch.zeros_like(g)
            st['t2'] = 0
        v = st['v']
        v.mul_(F2X2_BETA2).addcmul_(g, g, value=1 - F2X2_BETA2)
        st['t2'] += 1
        return v, st['t2']

    def _adam_update(self, m, v, t, b1):
        """a = m_hat / (sqrt(v_hat) + eps), the torch.optim.AdamW hat
        convention. b1 is passed in because the FIRST MOMENT here is Muon's
        Nesterov blend at grp['momentum'], not Adam's 0.9."""
        return (m / (1 - b1 ** t)) / ((v.float() / (1 - F2X2_BETA2 ** t)).sqrt()
                                      + F2X2_EPS)

    def _f2x2(self, u, g, st, grp, scale):
        """Round 17's 2x2. `u` is Muon's Nesterov blend (the shared first
        moment, built above exactly as the muon path); a single second-moment
        EMA `v` is carried in state and BOTH are advanced every step in every
        cell, so the four cells see bit-identical buffers on identical
        gradients. `a = m_hat/(sqrt(v_hat)+eps)` is Adam's raw update and
        `O = U V^T` (exact SVD polar, matching shape:power:0:0) is Muon's;
        direction and magnitude are then picked independently from
        grp['f2x2_dir'/'f2x2_mag']. Returns u/scale so the shared apply
        (-lr*scale*o) lands exactly -lr*dir*mag: mag_muon already carries the
        s = sqrt(max(1,dout/din)) factor, which is why muon:muon is
        algebraically shape:power:0:0."""
        b1 = grp['momentum']
        v, t = self._advance_v(g, st)
        m = u.float()
        want_dir, want_mag = grp['f2x2_dir'], grp['f2x2_mag']
        a = None
        if want_dir == 'adam' or want_mag == 'adam':
            a = self._adam_update(m, v, t, b1)
        if want_dir == 'adam':
            d = a / a.norm().clamp_min(1e-30)
        else:
            U, S, Vh = torch.linalg.svd(m, full_matrices=False)
            d = (U @ Vh)
            d = d / d.norm().clamp_min(1e-30)
        dout, din = g.shape
        mag = a.norm() if want_mag == 'adam' else scale * min(dout, din) ** 0.5
        upd = d * mag
        if self.probe_f2x2:
            st['f2x2'] = dict(u=upd.detach().clone(), m=m.detach().clone(),
                              a=None if a is None else a.detach().clone())
        return (upd / scale).to(u.dtype)

    def _ashape(self, u, g, st, grp):
        """H24: shape ADAM'S update by the spectral exponent instead of shaping
        the momentum. grp['ashape_src'] selects the input:
          'a' -> a = m_hat/(sqrt(v_hat)+eps)   (the hypothesis)
          'm' -> the Nesterov blend itself     (the WIRING CONTROL: this must
                 reproduce variant 'shape' bit for bit)
        Everything downstream is `shaped`, unchanged, so the only difference
        between this and shape:<mode>:<p>:<lam> is which matrix is decomposed."""
        # _advance_v is called UNCONDITIONALLY, for both sources, so src='a' and
        # src='m' evolve the shared second-moment state identically and differ
        # ONLY in which matrix `shaped` decomposes. (src='m' never reads `v`,
        # but must still advance it, or the two sources would desynchronise.)
        v, t = self._advance_v(g, st)
        m = u.float()
        if grp['ashape_src'] == 'a':
            x = self._adam_update(m, v, t, grp['momentum'])
        else:
            x = m
        # The same lam rule the 'shape' variant uses (see _orth), replicated
        # against x rather than u: for a mode whose lam is a singular value
        # (LAM_IN_SIGMA_UNITS) the spec's lam_scale is multiplied by x's RMS
        # singular value ||x||_F/sqrt(r); dimensionless modes take it as-is.
        # At src='m', x = u.float(), so this is identical to _orth's rescale and
        # the whole operator is bit-for-bit shape:<mode>:<p>:<lam>.
        lam = grp['lam_scale']
        if grp['mode'] in LAM_IN_SIGMA_UNITS:
            lam = lam * x.float().norm() / (min(x.shape) ** 0.5)
        return shaped(x, grp['mode'], grp['p'], lam,
                      hump_tally=self.hump_tally).to(u.dtype)

    def _frame(self, u, g, st, grp):
        """H26: sweep the whitening strength of the frame-forming input.

            Psi_beta(m, v) = shaped( m_hat / (v_hat^(beta/2) + eps) )

        beta=0 is Muon's frame, beta=1 is AdamZ's, and the interior is the
        hypothesis: v_hat is a NOISY per-coordinate scale estimate, so beta is
        the strength of our trust in it and neither endpoint need be optimal.

        BOTH ENDPOINTS ARE SPECIAL-CASED TO BE BIT-EXACT, deliberately. That is
        what makes this operator auditable: frame:0:<...> must reproduce
        shape:<...> exactly, and frame:1:<...> must reproduce ashape:a:<...>
        exactly, so two of the grid's cells are wiring controls against arms
        already in the ledger rather than new measurements. Computing them
        through the general path instead would leave both differing in the last
        ulp -- pow(x, 0.5) is not guaranteed to equal sqrt(x), and 1/(1+eps) is
        not 1 -- and a wiring control that is only approximately equal cannot
        discharge the thing it exists to rule out.
        """
        # Advanced UNCONDITIONALLY, as in _ashape: every beta must evolve the
        # shared second-moment state identically, including beta=0 which never
        # reads it, or the cells desynchronise and the sweep is confounded.
        v, t = self._advance_v(g, st)
        m = u.float()
        beta = grp['frame_beta']
        if beta == 0.0:
            # v_hat^0 = 1 and the bias correction is a positive scalar; `shaped`
            # renormalises, so both are absorbed. Skip them to stay bit-exact.
            x = m
        elif beta == 1.0:
            x = self._adam_update(m, v, t, grp['momentum'])
        else:
            vhat = v.float() / (1 - F2X2_BETA2 ** t)
            x = (m / (1 - grp['momentum'] ** t)) / (vhat.pow(beta / 2)
                                                    + F2X2_EPS)
        # Same lam rule as _orth/_ashape, applied to x rather than u.
        lam = grp['lam_scale']
        if grp['mode'] in LAM_IN_SIGMA_UNITS:
            lam = lam * x.float().norm() / (min(x.shape) ** 0.5)
        return shaped(x, grp['mode'], grp['p'], lam,
                      hump_tally=self.hump_tally).to(u.dtype)

    def _vsplit(self, u, g, st, grp):
        """H27: split v into its rank-1 (row/column) part and the residual.

        Adafactor's reconstruction `r_i c_j / vbar` is used rather than the
        log-least-squares fit, for two reasons: it needs only row and column
        means (n+m state, the deployable form), and it is the same
        factorisation Frans 2510.25000 uses for their 'Variance-Factorized'
        arm, so the numbers here are directly comparable to their Table 3.

        `full` is special-cased through _adam_update so it is a BIT-EXACT
        reproduction of ashape:a -- the wiring control. Reconstructing it as
        sqrt(r1)*sqrt(v/r1) instead would differ in the last ulp and could not
        discharge what the control exists to rule out.
        """
        v, t = self._advance_v(g, st)
        m = u.float()
        part = grp['vsplit_part']
        if part == 'full':
            x = self._adam_update(m, v, t, grp['momentum'])
        else:
            vhat = v.float() / (1 - F2X2_BETA2 ** t)
            r = vhat.mean(dim=1, keepdim=True)
            c = vhat.mean(dim=0, keepdim=True)
            r1 = r * c / vhat.mean().clamp_min(1e-30)
            # `res` divides the rank-1 part back out, so its denominator times
            # r1's reconstructs vhat exactly. clamp_min guards the division
            # only; r1 is a product of means of a non-negative EMA and is
            # positive wherever any gradient has been non-zero.
            d2 = r1 if part == 'r1' else vhat / r1.clamp_min(1e-30)
            x = (m / (1 - grp['momentum'] ** t)) / (d2.sqrt() + F2X2_EPS)
        lam = grp['lam_scale']
        if grp['mode'] in LAM_IN_SIGMA_UNITS:
            lam = lam * x.float().norm() / (min(x.shape) ** 0.5)
        return shaped(x, grp['mode'], grp['p'], lam,
                      hump_tally=self.hump_tally).to(u.dtype)

    def _eqwg(self, u, g, st, grp, w):
        """H41: precondition by the WEIGHT matrix's Gram, not the gradient's.

        The polar invariance theorem kills any preconditioner assembled from M's
        OWN singular subspaces. It says nothing about a different matrix's
        subspaces, and W's eigenvectors are not M's, so (W W^T)^-a M survives
        the polar. `scripts/frame_displacement.py` measures it on 72 real pairs
        at displacement 0.371 with overlap 0.069 against RC -- large motion,
        very nearly orthogonal to the incumbent.

        The reason to reach for W specifically is R38-M: a frame built from W's
        ROW NORMS alone recovers 64% of RC's gain while reading no derivative
        information at all. R38-N then showed those norms add nothing to RC,
        because RC's own row statistic already correlates with them. But RC is
        diagonal in the standard basis, so it can only ever see W's norms and
        never W's ROTATION, and the screen says the rotation is where the
        remaining orthogonal content is. This operator is that rotation.

        AMORTISED, AND LEGITIMATELY SO. R38-L found the derivative statistic
        wants to be as current as possible -- averaging it cost +0.0034. That
        argument does not transfer here, because W is not a sample of anything:
        it moves by O(lr) per step, so its Gram is smooth by construction rather
        than by averaging. Recomputing the eigendecomposition every `period`
        steps is therefore a cost reduction and not an approximation of the same
        kind, which is what makes a full-matrix operator affordable at all.

        ALWAYS THE SMALL SIDE. For a dout x din matrix the Gram is formed on
        min(dout, din), so it is full rank and as cheap as possible: W W^T and a
        left multiply when dout <= din, W^T W and a right multiply otherwise.
        Taking the large side would give a rank-deficient Gram whose null space
        is an artifact of the shape, which is the same trap the clamped inverse
        power fell into before.
        """
        a = grp['equil_alpha']
        period = max(1, int(grp['equil_wg_period']))
        m = u.float()
        w = w.float()
        dout, din = m.shape
        left = dout <= din

        _, t = self._advance_v(g, st)
        m_hat = m / (1 - grp['momentum'] ** t)

        if st.get('wg') is None or (self._k % period == 0):
            gram = (w @ w.T) if left else (w.T @ w)
            n = din if left else dout
            vbar = (w * w).mean().clamp_min(1e-30)
            gram = gram.double() / (n * vbar.double())
            gram = 0.5 * (gram + gram.T)
            ev, q = torch.linalg.eigh(gram)
            keep = ev > ev.max() * 1e-12
            inv = torch.where(keep, 1.0 / (ev.clamp_min(0).pow(a) + F2X2_EPS),
                              torch.zeros_like(ev))
            st['wg'] = (q * inv).mm(q.T).to(m.dtype)

        p = st['wg']
        x = p @ m_hat if left else m_hat @ p
        return self._orth(x.to(u.dtype), grp)

    def _eqblk_pre(self, u, g, st, grp):
        """H40: the block-diagonal row preconditioner, before the polar.

        WHY THIS OPERATOR AND NOT A RICHER ONE. The polar invariance theorem
        says polar((M M^T)^-a M) = polar(M) exactly, for every a, because
        (M M^T)^-a M = U S^(1-2a) V^T and the polar throws away every positive
        power of S. The full row Gram is therefore a guaranteed no-op, and so is
        anything else assembled from M's own singular subspaces.

        Restricting that Gram to k x k diagonal blocks breaks the property. The
        block operator no longer commutes with M's SVD, so it survives the
        polar -- and `scripts/frame_displacement.py` measures the consequence on
        72 real momentum matrices: displacement RISES with block size, 0.147 at
        k=1 to 0.399 at k=128, then collapses to 5.5e-09 at k = dout. Capturing
        more curvature moves the frame further, right up to the single point
        where the curvature model is exactly right and the effect vanishes
        entirely. In this family an operator acts only through its ERROR
        relative to the true Gram, which is the reverse of the Adam-family rule
        that a better second moment is a better preconditioner.

        The same screen puts these operators at 0.08-0.20 overlap with RC's
        displacement, i.e. nearly orthogonal to the incumbent, while the DCT
        rotation it also priced came in at 0.919 and was dropped without ever
        being run. This is the direction with room in it.

        k = 1 IS RC. With the Gram normalised by din its diagonal is exactly
        RC's `r`, so `eqblk:1:<a>` reproduces `eqns:m:inst:<a>` up to the
        placement of eps, which is deliberately tiny. That is the wiring
        control, and `scripts/eqblk_wiring.py` checks it numerically rather
        than assuming it.

        COST. Only the block diagonal of the Gram is ever formed -- M is viewed
        as (nb, k, din) and batched against itself, so the work is dout*k*din,
        exactly k times the cost of the row norms RC already computes, not the
        dout^2*din of a full Gram. The eigendecomposition is batched over
        blocks of size k, with k small.
        """
        k = int(grp['equil_blk'])
        a = grp['equil_alpha']
        m = u.float()
        dout, din = m.shape
        if k < 0:
            # `eqblk:full` -- one block spanning the whole matrix, i.e. the
            # exact case the polar invariance theorem covers. Kept as a
            # runnable arm because it turns the theorem into an end-to-end
            # control: through the real training loop this must reproduce
            # plain Muon, and if it does not, the block machinery is wrong.
            k = dout
        if dout % k:
            raise ValueError(
                f"eqblk needs the block size to divide dout: {k} does not "
                f"divide {dout}")
        _, t = self._advance_v(g, st)
        m_hat = m / (1 - grp['momentum'] ** t)

        base = m * m
        c = base.mean(dim=0, keepdim=True)
        vbar = base.mean().clamp_min(1e-30)
        eps = F2X2_EPS if a == 0.5 else F2X2_EPS * vbar.pow(a - 0.5)

        # Block diagonal of (M M^T)/din. Its own diagonal is RC's `r`.
        blocks = m.view(dout // k, k, din)
        gram = torch.baddbmm(
            torch.zeros(1, dtype=m.dtype, device=m.device).expand(
                dout // k, k, k),
            blocks, blocks.transpose(1, 2)) / din
        # Symmetrise before eigh: the product is symmetric in exact arithmetic
        # but not to the last bit in float32, and eigh reads one triangle.
        gram = 0.5 * (gram + gram.transpose(1, 2))
        ev, q = torch.linalg.eigh(gram.double())
        # Moore-Penrose, not a clamp. When the block is rank deficient -- which
        # happens as soon as k > din, and in particular for `full` on the
        # 2048x384 matrices here -- the null directions have ev = 0 and a
        # clamped `1/(0 + eps)` would hand them a gain of 1e8. In exact
        # arithmetic that is harmless, because those directions are orthogonal
        # to every column of M, but in float32 it amplifies rounding noise by
        # 1e8 and manufactures exactly the rank artifact that once appeared to
        # refute the theorem. Zeroing them is both the correct pseudo-inverse
        # and the numerically safe choice. For the small blocks this study
        # actually runs (k <= 16, din = 384) no eigenvalue is ever masked.
        keep = ev > ev.max(dim=1, keepdim=True).values * 1e-12
        inv = torch.where(keep, 1.0 / (ev.clamp_min(0).pow(a) + float(eps)),
                          torch.zeros_like(ev))
        prec = torch.einsum('bik,bk,bjk->bij', q, inv, q).to(m.dtype)

        x = torch.bmm(prec, m_hat.view(dout // k, k, din)).view(dout, din)
        # RC's column side. At k=1 the row part above is r^-a and this is
        # (vbar/c)^a, whose product is RC's (r c / vbar)^-a.
        #
        # `side='r'` drops it, and that arm is not cosmetic -- it is the only
        # form in which the theorem is testable. polar((M M^T)^-a M) = polar(M)
        # holds for the row operator applied to M and polarised DIRECTLY. Once
        # a column scale is right-multiplied in, the product is
        # U S^(1-2a) V^T Dc, whose polar does depend on the exponent, because
        # right multiplication does not commute with the SVD. So `eqblk:full`
        # is a no-op only with `side='r'`, and that is what
        # `scripts/eqblk_wiring.py` checks.
        if grp['equil_side'] == 'rc':
            x = x * (vbar / c.clamp_min(1e-30)).pow(a)
        elif grp['equil_side'] != 'r':
            raise ValueError(
                f"eqblk side must be 'rc' or 'r', not {grp['equil_side']!r}")
        return x

    def _eqblk(self, u, g, st, grp):
        """H40 proper: the preconditioned matrix, then Muon's polar.

        Split from `_eqblk_pre` so the operator can be tested WITHOUT the
        quintic. The polar invariance theorem is a statement about the exact
        polar, so feeding `_eqblk_pre` through `ns_quintic` and comparing to
        Muon does not test it -- the quintic's own convergence error on a
        reconditioned input is far larger than the effect. `scripts/
        eqblk_wiring.py` calls `_eqblk_pre` directly and applies an exact SVD,
        which is the level at which the theorem actually lives.
        """
        return self._orth(self._eqblk_pre(u, g, st, grp).to(u.dtype), grp)

    def _scale(self, grp, dout, din):
        """Muon's static per-layer step scale, with its exponent exposed.

        H66. `sqrt(max(1, dout/din))` has been hardcoded at both application
        sites since round 00 and no spec could reach it, so this program has
        never swept it -- while H5 located Muon's ENTIRE advantage over Adam in
        the effective per-layer step size, derived and verified as exactly
        1/sqrt(fan_in). The one quantity the program's own founding result
        points at is the one quantity that was never a variable.

        `sc_p = 0.5` with the clamp on reproduces the literal original
        expression, so every row already in the ledger is bit-unchanged.

        The clamp is a second, separate arbitrary choice. `max(1, .)` pins
        `down` (384x1024, ratio 0.375) to exactly 1 alongside square `proj`,
        so of four roles only two are ever scaled. Unclamped, `down` would take
        a SMALLER step than `proj` rather than an equal one.

        H67's `wr_f` is a MULTIPLIER on the matrices with `dout <= din`. On this
        architecture that predicate selects exactly `proj` (384x384) and `down`
        (384x1024) -- the two roles that WRITE to the residual stream, and the
        two the clamp pins to 1.0 so that Muon gives them the smallest scale of
        any role. It exists as a control: H66 found lower exponents better, but
        every low-p arm also had a 4x larger learning rate, which moves the
        matrix step relative to the FIXED aux optimiser as well. `wr_f` moves
        `proj` and `down` alone at Muon's own lr, so it separates the two.
        `wr_f = 1.0` skips the multiply entirely and is bit-identical.
        """
        p = grp.get('sc_p', 0.5)
        if grp.get('sc_clamp', True):
            s = max(1.0, dout / din) ** p
        else:
            s = (dout / din) ** p
        rs = grp.get('rs', None)
        if rs is not None:
            # H69: a free multiplier per ROLE. Roles are identified by aspect
            # ratio, which separates all four on this architecture with wide
            # margins -- up 5.333, qkv 3.0, proj 1.0, down 0.375 -- and the
            # bands below are checked against the real model by
            # scripts/rs_wiring.py rather than assumed.
            #
            # Three stages converged on the same shape of answer and none of
            # them could isolate it: H66 found the exponent wants to be FLATTER
            # than Muon's 0.5 (p=0, i.e. no per-layer scale at all, replicates
            # at -0.00136, t=-2.90 on fresh seeds), H67 found boosting proj and
            # down helps a little, and both are the same direction -- shrink
            # `up` relative to `proj`/`down`. The one-parameter families cannot
            # express it because they tie all four roles to one exponent.
            #
            # (1,1,1,1) skips nothing but multiplies by exactly 1.0, and float
            # multiplication by 1.0 is exact, so it is bit-identical.
            # Band edges sit in the GAPS between this family's aspect ratios,
            # not at round numbers. Real model: up 5.333, qkv 3.0, proj 1.0,
            # down 0.375. Small test configs shrink `up` to exactly 4.0, so a
            # boundary at 4.0 silently reassigned it to the qkv band and the
            # `up` slot became a no-op -- caught by the per-slot check in
            # scripts/rs_wiring.py, which is there precisely because a factor
            # that does nothing looks identical to a factor that does nothing
            # useful. 3.5 separates qkv from up in every config tested.
            ratio = dout / din
            if ratio > 3.5:
                s = s * rs[2]        # up
            elif ratio > 2.0:
                s = s * rs[0]        # qkv
            elif ratio > 0.6:
                s = s * rs[1]        # proj
            else:
                s = s * rs[3]        # down
        f = grp.get('wr_f', 1.0)
        if f != 1.0 and dout <= din:
            s = s * f
        return s

    def _xl_pool(self, grp, beta):
        """Pooled residual-axis second moment, one vector per (shape, axis).

        H65. This model's 24 Muon matrices come in 4 roles x 6 depths, and the
        6 matrices of a role are the SAME LINEAR MAP at different depths. More
        importantly the short axis of every one of them IS the residual stream:

            qkv  (1152, 384)  columns are the residual basis   (reads)
            up   (2048, 384)  columns are the residual basis   (reads)
            proj  (384, 384)  rows    are the residual basis   (writes)
            down  (384, 1024) rows    are the residual basis   (writes)

        Coordinate j of `up`'s column axis in block 0 and coordinate j of
        `up`'s column axis in block 5 are the same feature of one shared vector
        space. RC estimates a scale for that axis once per matrix, from one
        matrix's momentum, so it makes up to 12 independent noisy guesses at one
        object and applies 12 mutually inconsistent corrections to it.

        `experiments/residual_shared.py` measured the agreement before this was
        built: mean pairwise Spearman +0.35 (read face) and +0.25 to +0.33
        (write face) across depth, rising over training, while read-vs-write is
        +0.02 -- so the two faces are genuinely different objects and are pooled
        separately, which falls out of pooling by (shape, axis).

        The other axis of each matrix is NOT pooled and must not be: the rows of
        `up` are that block's private MLP hidden units, and coordinate 5 of one
        block's hidden layer has no relationship to coordinate 5 of another's.

        Called once per step BEFORE any momentum buffer is mutated, so every
        matrix contributes from the same pre-update state. It therefore
        recomputes the Nesterov blend NON-destructively -- `lerp` not `lerp_` --
        and leaves `buf` for the main loop to advance exactly as it always has.
        """
        acc = {}
        for p in grp['params']:
            if p.grad is None or p.dim() != 2:
                continue
            g = p.grad
            buf = self.state.get(p, {}).get('buf')
            bn = g * (1 - beta) if buf is None else buf.lerp(g, 1 - beta)
            u = g.lerp(bn, beta) if grp['nesterov'] else bn
            base = u.float() ** 2
            dout, din = p.shape
            axis = 'row' if dout <= din else 'col'
            vec = (base.mean(dim=1, keepdim=True) if axis == 'row'
                   else base.mean(dim=0, keepdim=True))
            key = (dout, din, axis)
            s, n = acc.get(key, (None, 0))
            acc[key] = (vec if s is None else s + vec, n + 1)
        return {k: s / n for k, (s, n) in acc.items()}

    def _agc(self, o, st, grp):
        """H119: gate the step by measured agreement with the previous step.

        The largest inefficiency this program has measured is not in the
        operator at all -- it is in the PATH. Retention (displacement delivered
        per unit of budget spent) is 0.60-0.73 over 24-step windows and falls to
        0.35-0.38 over 280-step windows against a random-walk floor of 0.333.
        Over long windows the trajectory is barely better than a random walk, so
        almost all directed motion is cancelling.

        Per-direction reweighting cannot touch this: retention was measured to
        vary only 1.23x across the spectrum, which is why sigma-based shaping
        keeps failing and why Muon's flat allocation is near-optimal. The
        cancellation is nearly ISOTROPIC, so the only lever left is WHEN to
        step, not which directions to favour.

        This gates the step on `cos(o_t, o_{t-1})` per matrix: agree, and the
        path is locally directed, so lengthen; disagree, and it is oscillating,
        so shorten. One dot product per matrix per step.

        CENTRED, and that is the whole design. `cos` has a large positive mean,
        so an uncentred gate would raise the average step and be a disguised
        learning rate -- exactly the class of intervention the horizon law says
        the cosine decay absorbs, and which washed out five times (H64, H66,
        H69, H89, H92c). Subtracting a running mean makes the gate
        mean-neutral by construction, so it can only modulate, never rescale.

        That is also why this is worth trying after so many static failures: a
        closed-loop controller responds to the trajectory rather than imposing a
        fixed profile, so the schedule has nothing to absorb.
        """
        g = grp.get('agc', 0.0)
        if not g:
            return o
        p = st.get('agc_o')
        f = o.reshape(-1)
        n = f.norm().clamp_min(1e-30)
        st['agc_o'] = (f / n).clone()
        if p is None or p.shape != f.shape:
            return o
        c = torch.dot(f / n, p)
        st['agc_m'] = st.get('agc_m', c) * 0.98 + c * 0.02
        s = (1.0 + g * (c - st['agc_m'])).clamp(0.5, 1.5)
        return o * s

    def _secant(self, m, w, st, grp, r, c, vbar):

        """H112: estimate CURVATURE by a long-baseline secant, not gradient size.

        Every metric this program has built reads `E[m^2]` -- the second moment
        of the gradient, inherited from Adam. That is a scale, and the operator
        has always been described as using it as a "noisy rank-1 curvature
        estimate", but a gradient magnitude is not a curvature. The Hessian's
        row scale is what the secant equation measures:

            y = grad(w_1) - grad(w_0)  ~  H (w_1 - w_0) = H s

        so per row, ||y_i|| / ||s_i|| estimates the local curvature of that
        row's coordinates. This is Barzilai-Borwein's quantity, resolved per
        row instead of as one scalar.

        **Why this is only now testable.** The secant is notoriously useless
        under stochastic gradients: over one step `y` is dominated by minibatch
        noise rather than by curvature, which is why BB methods do not transfer
        to SGD. The baseline has to be long enough that the true change in
        gradient beats the noise. `mp:<k>` already refreshes the metric every
        32 steps and keeps `vm` advancing in between, so a 32-step secant is
        exactly what this operator is now shaped to provide -- and `m` is
        itself a smoothed gradient, which suppresses the noise further.

        The lazy metric was built to save cost. It turns out to also be the
        thing that makes a curvature estimate viable, which is not a
        coincidence: both want the same slow timescale.

        Falls back to the incumbent profile until two reference points exist,
        and wherever a row has not moved enough to divide by.
        """
        k = max(2, grp.get('mp_period', 1))
        st['sec_t'] = st.get('sec_t', 0) + 1
        if 'sec_m' not in st:
            st['sec_m'] = m.clone()
            st['sec_w'] = w.detach().float().clone()
            return r, c, vbar
        if st['sec_t'] % k != 0:
            return st.get('sec_r', r), st.get('sec_c', c), st.get('sec_v', vbar)
        y = m - st['sec_m']
        s = w.detach().float() - st['sec_w']
        st['sec_m'] = m.clone()
        st['sec_w'] = w.detach().float().clone()
        yy, ss = y * y, s * s
        # Row and column curvature, in the units the exponent expects. `base`
        # carries m^2, so returning (||y||/||s||)^2 per row keeps `d`'s units
        # and leaves alpha comparable to every measurement already banked.
        fl = ss.mean().clamp_min(1e-30) * 1e-6
        rr = yy.mean(dim=1, keepdim=True) / ss.mean(dim=1, keepdim=True).clamp_min(fl)
        cc = yy.mean(dim=0, keepdim=True) / ss.mean(dim=0, keepdim=True).clamp_min(fl)
        vv = (yy.mean() / ss.mean().clamp_min(fl)).clamp_min(1e-30)
        # A row that has barely moved gives a near-zero curvature and would
        # take a near-unbounded step, since `d` divides the update. The second
        # moment cannot do this -- it is bounded below by the gradient noise
        # floor -- so the failure mode is specific to a curvature estimate and
        # has to be handled rather than discovered on the GPU. Clamped
        # RELATIVE to the matrix's own mean curvature, so the bound carries no
        # units and does not interact with the alpha axis.
        rr = rr.clamp(vv * 1e-3, vv * 1e3)
        cc = cc.clamp(vv * 1e-3, vv * 1e3)
        st['sec_r'], st['sec_c'], st['sec_v'] = rr, cc, vv
        return rr, cc, vv

    def _deadband(self, d, st, grp):

        """H91: reject the metric's OSCILLATION while passing its DRIFT.

        Everything this program has learned about the metric says the same
        thing -- consecutive updates must live in nearly the same geometry, or
        they do not compose. Written properly, that is time-varying mirror
        descent, whose regret carries a penalty equal to the TOTAL VARIATION of
        the mirror map along the trajectory. Two consequences follow, and the
        first is already measured:

        1. Total variation is per-step jitter times steps, so the tolerable
           per-step jitter falls as 1/horizon -- the optimal window grows
           linearly with the budget. That is the horizon law (H74/H75/H76):
           beta2* = 0/0.95/0.98/0.99 at 1,200/4,800/9,600/19,200, a window that
           is a roughly constant fraction of the budget.

        2. The penalty TELESCOPES when the metric moves monotonically. A metric
           that drifts steadily from A to B pays |B - A| no matter how many
           steps it takes to get there; a metric that rattles between them pays
           per crossing. So oscillation is the expensive part, and drift is
           nearly free.

        An EMA cannot exploit (2), because it treats both the same: it damps
        real drift and residual rattle by the identical factor, which is why
        its stillness has to be bought with lag. A deadband separates them. It
        holds the metric FIXED until the candidate has moved more than `tau` in
        log units, then takes the new value in full -- zero jitter inside the
        band, undiminished tracking outside it.

        That makes this the experiment that distinguishes the program's two
        live readings of the calibration curve. If jitter is simply the thing,
        a deadband below the optimum must lose like every other over-still
        metric did. If the curve's rising left arm is really the COST OF LAG --
        stillness bought by no longer tracking -- then a deadband can go below
        the optimal jitter without paying, because it does not buy stillness
        with lag.

        `tau = 0` updates every element (nothing is strictly inside a
        zero-width band) and returns `d` unchanged, so it is identity by
        construction rather than by arithmetic coincidence.
        """
        tau = grp.get('db_tau', 0.0)
        if not tau:
            return d
        h = st.get('db')
        if h is None or h.shape != d.shape:
            st['db'] = d.clone()
            return d
        # Multiplicative band, so the test is scale-free and the same tau means
        # the same thing for every layer regardless of its gradient magnitude.
        r = d / h.clamp_min(1e-30)
        move = (r > math.exp(tau)) | (r < math.exp(-tau))
        h = torch.where(move, d, h)
        st['db'] = h
        return h

    def _pnrm(self, x, st, grp):
        """H115: the divisor NS5 enters its basin with, deliberately rescaled.

        `pn_beta = 0` and `shr = 1` return None, so `ns_quintic` evaluates its
        original expression and every row in the ledger is bit-unchanged.

        THE CUTOFF. The iteration multiplies small singular values by
        `a1 = 3.4445` per step and saturates large ones near 1, so after `k`
        steps a direction is lifted only if it starts above `1/a1^k`. That makes
        the operator a SPECTRAL CUTOFF at `1/A`, `A = a1^k`, which is why every
        route to a more accurate polar factor trains worse (F79): each extra
        step lowers the cutoff and amplifies more of the spectrum's noise floor.

        THE HEADROOM. `||M||_F` bounds `sigma_max` very loosely -- for a decaying
        spectrum `sigma_max/||M||_F` is typically 0.1-0.3 -- so the iteration
        starts well inside its basin and the slack is a free parameter. Dividing
        by `s ||M||_F` scales every singular value by `1/s` and moves the cutoff
        to `s/A`, making it CONTINUOUS where `k` only offered 41 / 141 / 485.

        `s < 1` is the valuable direction: it reaches cutoffs between `ns4` and
        `ns5` while still paying `ns4`'s four steps.

        This is not H90 repeated. That tried to SMOOTH this divisor and was
        refuted because `sigma_i/||M||_F` is scale-invariant, so smoothing moves
        no gain. A deliberate constant rescale is the one intervention
        scale-invariance says the operator does respond to.

        SAFETY. `s >= 1` is unconditionally safe since `||X||_2 <= ||X||_F`. For
        `s < 1` the divisor is floored at `sqrt(||M||_1 ||M||_inf) >= sigma_max`
        -- two cheap reductions -- so the iterate cannot leave the basin no
        matter how aggressive `s` is.
        """
        b2 = grp.get('pn_beta', 0.0)
        shr = grp.get('shr', 1.0)
        if not b2 and shr == 1.0:
            return None
        if not b2:
            f = x.float()
            nrm = shr * f.norm()
            if shr < 1.0:
                # The floor must be sigma_max, and it has to be TIGHT or the
                # knob does nothing. The cheap algebraic bound
                # sqrt(||M||_1 ||M||_inf) is ~0.8||M||_F on real momenta while
                # sigma_max/||M||_F is only 0.11-0.16, so that bound binds at
                # s ~ 0.8 and makes every smaller s identical -- measured, and
                # the reason this is a power iteration instead.
                #
                # The probe vector persists across steps and the momentum moves
                # slowly, so it is effectively warm-started and converges to the
                # top singular direction for free: two matvecs, O(mn), against
                # the polar's O(mn min(m,n)).
                v = st.get('pv')
                if v is None or v.shape[0] != f.shape[1]:
                    v = torch.randn(f.shape[1], device=f.device, dtype=f.dtype)
                    v /= v.norm().clamp_min(1e-30)
                for _ in range(2):
                    u = f @ v
                    u /= u.norm().clamp_min(1e-30)
                    v = f.transpose(0, 1) @ u
                    sig = v.norm()
                    v = v / sig.clamp_min(1e-30)
                st['pv'] = v
                # 1.02 covers the power iteration's under-estimate, which is
                # one-sided: it converges to sigma_max from BELOW.
                nrm = torch.maximum(nrm, sig * 1.02)
            return nrm
        n = x.float().norm()
        if 'pn' not in st:
            st['pn'] = torch.zeros((), dtype=torch.float32, device=n.device)
            st['pn_t'] = 0
        st['pn'].mul_(b2).add_(n, alpha=1 - b2)
        st['pn_t'] += 1
        return st['pn'] / (1 - b2 ** st['pn_t'])
    def _noise_gain(self, grp):
        """Variance gain of the first moment on iid noise, per unit sigma^2.

        The first moment has UNIT gain on any constant signal, by construction
        (both branches are convex blends that sum to one). Its gain on
        independent noise is not one, and the gap is exactly the bias H136
        cancels.

        Plain EMA, buf = (1-b) g + b buf:      Var = (1-b)/(1+b)
        Nesterov, u = (1-b) g + b buf, i.e.
        u = (1-b)(1+b) g + b^2 buf_{t-1}:      Var = (1-b)^2(1+b)^2
                                                   + b^4 (1-b)/(1+b)

        Derived rather than swept, and cross-checked against measurement:
        experiments/h134_snr_probe.py reports the median row's vm/vg at 0.0312
        against the 0.03039 this returns at b=0.95, and every individual
        matrix's median within 2% of it.
        """
        b = grp['momentum']
        ema = (1 - b) / (1 + b)
        if not grp.get('nesterov', True):
            return ema
        return (1 - b) ** 2 * (1 + b) ** 2 + b ** 4 * ema

    def _equil(self, u, g, st, grp, w):
        """H28: where do the equilibration scales come from?

        H27 says the frame gain rides on the RANK-1 (row/column) part of v, so
        `polar(m_hat / sqrt(r_i c_j))` is really row/column equilibration
        before the polar step. That immediately raises a question H27 cannot
        answer: does the equilibration need ADAM'S SECOND MOMENT at all, or
        would any reasonable row/column scale do? Two knobs, run as a 2x2.

          src  = 'g' -> scales from the gradient's second moment  (Adam's)
                 'm' -> scales from the momentum matrix itself    (MuonEq's)
          mem  = 'ema'  -> beta2 EMA, bias-corrected  (persistent, n*m -> n+m)
                 'inst' -> this step only, no memory  (no persistent state)

        `equil:g:ema` is the WIRING CONTROL: it must be bit-exact against
        vsplit:r1, which is why the r1 construction below is written out
        identically rather than refactored into a shared helper. A shared
        helper would make the control vacuous by construction.

        `equil:m:inst` is MuonEq (arXiv 2603.28254) mode RC, up to a positive
        scalar. Their Algorithm 2 uses rowSUM/colSUM where this uses row/col
        MEAN, and this additionally divides by the grand mean (Adafactor's
        `/vbar`); every one of those differences is a single positive scalar
        multiplying the whole matrix, and `shaped()` computes an EXACT polar
        factor via torch.linalg.svd, which is invariant to positive scaling.
        So this cell reproduces their operator's DIRECTION exactly.

        That matters because MuonEq's stated mechanism is the conditioning of
        a finite-step Newton-Schulz (their Thm 3.1). There is no finite-step
        error here. If this cell wins anyway, their mechanism is excluded and
        the effect is in the frame itself.
        """
        # Both EMAs advance unconditionally in every cell of the family, so
        # all four cells (and every other arm sharing `v`) see bit-identical
        # buffers on identical gradients. See _advance_v's docstring.
        v, t = self._advance_v(g, st)
        m = u.float()
        if 'vm' not in st:
            st['vm'] = torch.zeros_like(m)
        vm = st['vm']
        # H72: the EMA timescale. F2X2_BETA2 = 0.95 is inherited from Adam's
        # beta2 and has been a module constant since round 21, so no spec could
        # reach it and it has never been swept -- exactly the situation H66
        # found for the per-layer exponent. It matters now because `ema` is no
        # longer a losing arm: at 4,800 steps it beats `inst` by -0.00267 at
        # t = -16.42, reversing R38-L's 1,200-step verdict, and a statistic that
        # wins by averaging has a timescale worth tuning.
        # `b2` is only ever set for src='m', mem='ema' (enforced in build_opt),
        # so the `v` buffer that src='g' reads is never desynchronised from the
        # bias correction that _advance_v applies to it.
        b2 = grp.get('b2', F2X2_BETA2)
        b2r = grp.get('b2r', None)
        if b2r is not None:
            # H89: give each ROLE the beta2 that puts its metric at the same
            # jitter as every other role's.
            #
            # experiments/metric_stillness.py measured the step-to-step
            # log-jitter of the applied metric at beta2 = 0.98, alpha = 0.75:
            #
            #     qkv 0.00674   proj 0.00542   up 0.00311   down 0.00281
            #
            # a 2.4x spread. The same measurement located an INTERIOR optimum
            # in jitter at about 0.0045 (0.98 beats both 0.95 and 0.99), so a
            # single global beta2 necessarily places most roles off their own
            # optimum -- qkv too jittery, down too still. Equalising is the
            # obvious repair and it is derived rather than swept: jitter scales
            # as (1 - beta2)^0.83 on this harness, read off the 0.95/0.98/0.99
            # rows of that same table.
            #
            # Roles are identified by aspect ratio with the same band edges
            # scripts/rs_wiring.py verified against the real model.
            ratio = m.shape[0] / m.shape[1]
            b2 = (b2r[2] if ratio > 3.5 else b2r[0] if ratio > 2.0
                  else b2r[1] if ratio > 0.6 else b2r[3])
        if grp.get('b2_sched', False):
            # H77: hold the averaging window at constant PARAMETER MOTION
            # rather than at a constant number of steps.
            #
            # H74/H75 measured that the optimal window is ~0.5% of the total
            # budget, i.e. it grows with the horizon. The mechanism (F: the EMA
            # wins by making the preconditioner vary slowly, so consecutive
            # updates compose) says what the window is really tracking is how
            # far the geometry has moved, and motion per step is proportional
            # to the step size. Under a decaying schedule a FIXED beta2 is
            # therefore a compromise: too long early, too short late.
            #
            # `lr / base_lr` is the schedule multiplier the whole optimizer
            # already respects, so this needs no new state and no knowledge of
            # the schedule's shape. Clamped below at 0.1 because a cosine
            # decays to zero, and 1 - beta2 -> 0 is an EMA that never forgets.
            mult = min(1.0, max(0.1, grp['lr'] / grp['base_lr']))
            b2 = 1.0 - (1.0 - b2) * mult
        smp = grp.get('sm_p', 2.0)
        snr_g = grp.get('equil_snr', 0.0)
        sub_l = grp.get('equil_sub', 0.0)
        if snr_g or sub_l:
            # H134: the metric conflates SIGNAL with NOISE, and the separation
            # is already paid for.
            #
            # `vm` is EMA_b2[m*m] where m is itself EMA_b1[g]. Averaging the
            # gradient before squaring suppresses the noise term by the
            # momentum's effective sample size, so vm ~ signal^2 + noise^2/N
            # with N = (1+b1)/(1-b1) ~ 39 at b1 = 0.95. The SAME EMA applied to
            # the RAW gradient gives vg ~ signal^2 + noise^2, with no such
            # suppression. Two statistics, one window, one difference: the
            # noise.
            #
            # Their ratio vm/vg is therefore the fraction of a row's gradient
            # energy that is real, which is exactly the Wiener/Kalman gain --
            # the optimal linear shrinkage of a noisy observation toward zero.
            # It is bounded in (0, 1] and dimensionless, so it composes with
            # `alpha` without touching the units `eps` is calibrated against.
            #
            # WHY THIS IS A DIFFERENT AXIS AND NOT A REPARAMETRISATION. The
            # existing family scales rows by their MAGNITUDE (r^alpha, a
            # curvature proxy). This scales them by their RELIABILITY. A row
            # can be large and trustworthy, large and pure noise, small and
            # trustworthy, or small and noise -- magnitude alone cannot tell
            # those apart, and the frame the polar step returns is decided
            # entirely by the relative sizes it is handed. R38-L measured the
            # far endpoint of this segment (src='g', which is vg ALONE) at
            # +0.0039, so the two sources are known to differ materially; what
            # has never been run is the interior, where the ratio lives.
            #
            # WHY IT SHOULD MATTER HERE SPECIFICALLY. `equil_out` is 0 in the
            # champion, so the outer factor is absent and the operator is
            # polar(m_hat/d) -- the singular values are discarded and ONLY THE
            # FRAME survives. An operator whose entire output is a choice of
            # basis is exactly the kind that should care whether the directions
            # it is choosing between are estimated reliably. It is also the
            # standing explanation on offer for M2's finding that the champion
            # is 8x more seed-volatile than muon: a frame steered by unreliable
            # rows is a frame that follows the initialisation.
            #
            # MATCHED WINDOW IS LOAD-BEARING. `_advance_v`'s shared `v` runs at
            # F2X2_BETA2 = 0.95 while this route's `vm` runs at grp['b2'], so
            # dividing one by the other would report the ratio of two DIFFERENT
            # timescales and the gate would read a lag as a loss of signal.
            # This buffer is private and advanced at b2, so vm/vg isolates the
            # squaring order -- the only thing that separates signal from
            # noise -- and nothing else.
            if 'vg' not in st:
                st['vg'] = torch.zeros_like(m)
            st['vg'].mul_(b2).addcmul_(g.float(), g.float(), value=1 - b2)
        msrc = m
        ms_b = grp.get('equil_ms', 0.0)
        if ms_b:
            # H135: AVERAGE BEFORE SQUARING. The program has spent its whole
            # history averaging after.
            #
            # THE MEASUREMENT THAT FORCES THIS. experiments/h134_snr_probe.py
            # measured rho = EMA_b2[m^2]/EMA_b2[g^2] per row on the real model
            # and found the median row sitting AT the pure-noise floor -- 0.0245
            # at step 750 and 0.0312 at step 3000 against k = 0.03039, with 67%
            # to 99% of rows indistinguishable from pure minibatch noise, and
            # every matrix's median within 2% of k. The per-row gradient signal
            # is a rounding error on the per-row gradient noise.
            #
            # THE STRUCTURAL POINT. Write g = s + n. Then
            #
            #     E[u^2]        = s^2 + k sigma^2          (k = 0.0304 at b1=0.95)
            #     EMA_b2[u^2]  -> s^2 + k sigma^2          for ANY b2
            #
            # Averaging the SQUARE reduces the variance of the estimate and
            # leaves its LIMIT alone: b2 cannot touch the noise floor, because
            # the floor is a property of what was squared, not of how many
            # squares were averaged. Every beta2 result in the record -- H72,
            # H74, H75, H77, H78, H82, H89, H133 -- was tuning a knob that is
            # structurally incapable of raising the metric's signal content.
            #
            # Averaging BEFORE the square is the only operation that can:
            #
            #     E[(EMA_b3 g)^2] = s^2 + k3 sigma^2,   k3 = (1-b3)/(1+b3)
            #
            # and k3 -> 0 as b3 -> 1. At b3 = 0.99 the floor is 0.00503, six
            # times below the momentum's own 0.0304; at 0.995 it is twelve.
            #
            # THE LEDGER ALREADY PRICES THE LEVER. The metric's relative signal
            # content is s^2/(k sigma^2). Going from vg (k = 1) to vm
            # (k = 0.0304) multiplied it by 33 and bought -0.0039 (R38-L's
            # src='g' vs src='m'). This is the same axis, continued past the
            # only endpoint `src` could reach.
            #
            # WHY THE STALENESS OBJECTION DOES NOT TRANSFER. H80 raised the
            # momentum's beta and lost; H81 turned Nesterov off and lost; H130
            # re-ran the axis under determinism and found 0.95 optimal on both
            # arms. All three moved the UPDATE. This buffer feeds the METRIC
            # ONLY -- `x = m_hat / (d + eps)` below still divides the ORIGINAL
            # momentum -- and the metric is the one object this program has
            # repeatedly measured to WANT staleness: H74/H75 put its optimal
            # window at ~0.5% of the budget and F's account of the mechanism is
            # that a slow preconditioner lets consecutive updates compose.
            # Freshness is expensive in the signal and cheap in the metric,
            # which is exactly the asymmetry a single shared beta cannot express.
            #
            # A PLAIN EMA, NOT THE NESTEROV BLEND. The blend has variance ratio
            # 0.0304 against a plain EMA's (1-b)/(1+b) = 0.0256 at the same
            # beta -- Nesterov buys lookahead by paying variance, which is the
            # wrong trade for an object that is wanted still and clean. Using
            # the blend here would also re-import the lag it is designed to
            # cancel, on a buffer whose lag is deliberate.
            #
            # REGISTERED PREDICTION, BEFORE RUNNING. If this is the mechanism,
            # the beta2 optimum must MOVE DOWN: post-square averaging exists to
            # reduce the estimator's variance, and a cleaner pre-square average
            # supplies that more efficiently. A win that leaves beta2* at 0.98
            # would mean the gain is coming from somewhere else and the account
            # above is wrong.
            if 'ms' not in st:
                st['ms'] = torch.zeros_like(m)
            st['ms'].lerp_(g.float(), 1 - ms_b)
            msrc = st['ms'] / (1 - ms_b ** t)
        if smp == 2.0:
            vm.mul_(b2).addcmul_(msrc, msrc, value=1 - b2)
        else:
            # H106: the ORDER of the moment the metric is built from.
            #
            # Every arm this program has run reads the row/column profile off
            # E[m^2]. That choice has never been varied, and it is not obviously
            # the right one: the second moment is a natural estimator of scale,
            # but what the metric actually needs is a summary of "how large is
            # this row", and which entries dominate that summary is exactly what
            # the moment order controls. High p is set by the row's largest
            # entries; low p weights them evenly.
            #
            # There is a directional prediction from an established result. H82
            # replaced the arithmetic mean with a geometric one, which is far
            # LESS sensitive to the upper tail, and it lost -- so tail
            # sensitivity is load-bearing rather than incidental. Pushing the
            # same lever the other way says p > 2 should help.
            #
            # The exponent is rescaled to 2*alpha/p so `d` keeps the units it
            # has always had (m^(2*alpha)); otherwise this axis would be
            # confounded with alpha, which H30/H105 already pinned at 0.75.
            #
            # mp:<k> is what makes this affordable: the statistic is only read
            # every k steps, so even a costly one is amortised to nothing.
            vm.mul_(b2).add_(msrc.abs().pow_(smp) if smp != 1.0
                             else msrc.abs(),
                             alpha=1 - b2)

        if grp.get('gema', False):
            # H82: average the metric GEOMETRICALLY rather than arithmetically.
            #
            # The mechanism says the metric should be STILL. `m . m` is a
            # positive, heavy-tailed quantity spanning orders of magnitude, and
            # an arithmetic EMA of such a thing is jumpy by construction: one
            # large observation moves it much further than one small
            # observation moves it back, so it behaves partly like a running
            # maximum. A geometric mean is the natural average of a SCALE -- it
            # is the arithmetic mean in log space, it is equivariant under
            # rescaling, and it is far less sensitive to the upper tail. At the
            # same beta2 it is therefore STILLER, which is exactly the quantity
            # H71-H81 identified as the good.
            #
            # The floor is relative to the matrix's own mean square, because the
            # statistic's units drift by orders of magnitude over training, so a
            # fixed epsilon would dominate late and vanish early. Entries that
            # are exactly zero are real (dead units) and must not take log(0).
            sq = msrc * msrc
            floor = sq.mean().clamp_min(1e-30) * 1e-8
            lsq = torch.log(sq.clamp_min(floor))
            if 'lvm' not in st:
                st['lvm'] = lsq.clone()
            else:
                st['lvm'].mul_(b2).add_(lsq, alpha=1 - b2)
        # Bias correction. `1 - b2**t` is only valid for a CONSTANT b2, and
        # under H77's schedule it is both wrong and dangerous: during warmup
        # b2 sits near 1, so b2**t stays near 1 and the correction divides by
        # nearly zero. The exact generalisation is the running product of the
        # decay factors. It is used ONLY when the schedule is on, because a
        # running product and `pow` need not agree in the last ulp, and every
        # `ema` row already in the ledger was produced by `pow`.
        if grp.get('b2_sched', False):
            st['b2prod'] = st.get('b2prod', 1.0) * b2
            bias_corr = 1.0 - st['b2prod']
        else:
            bias_corr = 1 - b2 ** t
        if grp.get('dema', False):
            # H78: buy a longer window without paying its lag.
            #
            # The beta2 profile at 9,600 steps (0.95 -> 0.9617, 0.98 -> 0.9595,
            # 0.99 -> 0.9607, 0.995 -> ...) has an interior optimum, so the
            # limit on averaging further is STALENESS, not smoothness: an EMA
            # of window w lags the signal by about w/2, and past 0.98 that lag
            # costs more than the extra smoothing buys.
            #
            # A double EMA cancels the first-order lag. If `a` is the EMA of
            # the signal and `b` the EMA of `a` at the same rate, then both lag
            # by w/2 and 2a - b lags by ~0 while keeping most of the smoothing.
            # It is the standard construction and it needs one extra buffer of
            # the same shape, no extra matmul.
            #
            # The extrapolation can undershoot zero, which is meaningless for a
            # second moment and would produce a negative scale, so the result
            # is floored at a small fraction of the plain EMA rather than at an
            # absolute constant -- the statistic's units drift by orders of
            # magnitude over training.
            if 'vm2' not in st:
                st['vm2'] = torch.zeros_like(vm)
            vm2 = st['vm2']
            vm2.mul_(b2).add_(vm, alpha=1 - b2)
            a = vm / bias_corr
            b = vm2 / (bias_corr * bias_corr)
            vm_eff = (2.0 * a - b).clamp_min(0.05 * a)
        else:
            vm_eff = None

        src, mem = grp['equil_src'], grp['equil_mem']
        if src == 'w':
            # H39: read the frame off the WEIGHTS instead of the momentum.
            #
            # Every equilibration arm this program has run -- every alpha,
            # every side, every K -- builds its diagonal from the momentum or
            # the gradient, i.e. from a sample of the DERIVATIVE. That makes
            # the diagonal a rank-1 estimate of local curvature, and R38-L
            # showed the estimate wants to be as CURRENT as possible: averaging
            # it (`ema`) cost +0.0034 and taking it from `g` cost +0.0039.
            #
            # A weight-derived diagonal is not a better curvature estimate. It
            # is a different KIND of object, and that is the point. Muon's own
            # justification is a norm argument -- the update is the steepest
            # descent direction under a spectral norm whose scale is set by the
            # layer's geometry (hence `scale = max(1, dout/din)**0.5` in the
            # step loop, and the modular-norm framing of 2405.14813). That
            # argument fixes a scale PER LAYER and then stops. The per-neuron
            # refinement of it -- rows of W with larger norm live at a larger
            # radius, so a fixed-size step in their direction is a smaller
            # RELATIVE change -- has never been tested here.
            #
            # So this arm asks whether the right frame is set by where the
            # weights ARE rather than by where the gradient is pointing. It is
            # also the only statistic in the family that is not a noisy sample:
            # W changes by O(lr) per step, so this diagonal is smooth without
            # being stale, which is exactly the combination `ema` failed to buy.
            s = w.float()
            base = s * s
        elif mem == 'ema':
            if src == 'g':
                base = v.float() / bias_corr
            elif grp.get('gema', False):
                # No bias correction: the log-EMA is seeded with the first
                # observation rather than with zero, so it is unbiased from
                # step one and dividing would be wrong rather than merely
                # unnecessary.
                base = torch.exp(st['lvm'])
            elif vm_eff is not None:
                base = vm_eff                 # already bias-corrected
            else:
                base = vm / bias_corr
        else:
            s = g.float() if src == 'g' else m
            base = s * s
        r = base.mean(dim=1, keepdim=True)
        c = base.mean(dim=0, keepdim=True)
        vbar = base.mean().clamp_min(1e-30)
        if self.actstat is not None and grp.get('equil_act', 0.0):
            # H137 -- THE LEVER THAT DECOUPLES STUDENTISATION FROM SNR
            # STEEPNESS. Substituting the two-component model g = s + n into
            # the row statistic gives, for the whole metric family,
            #
            #     d_i  ~  sigma_i^(2 alpha) (rho_i + k)^(alpha - gamma)
            #                               (rho_i + 1)^gamma
            #
            # and H134's algebra established the load-bearing fact: **the
            # sigma exponent is 2*alpha for EVERY gamma.** `snr<gamma>` moves
            # only the metric's steepness in per-row SNR. `alpha` moves both
            # exponents together. `src`, `sm_p` and `ms` likewise. No knob in
            # this family can move studentisation alone, because every buffer
            # it can reach carries BOTH factors.
            #
            # The activation statistic is the first estimator available here
            # that carries only ONE of them. experiments/h137_diag.py measured
            # it against the raw gradient's own profile on the real config --
            # row 0.798, col 0.899, reaching 0.99 in the deeper blocks -- so it
            # is a clean read on sigma_i^2 with no rho contamination:
            #
            #     r_vm ~ sigma_i^2 (rho_i + k)        a_act ~ sigma_i^2
            #     r_vm * a_act^theta ~ sigma_i^(2(1+theta)) (rho_i + k)
            #     d ~ sigma^(2 alpha (1+theta)) (rho + k)^alpha
            #
            # so theta moves the studentisation exponent while holding SNR
            # steepness fixed at alpha. theta = 0 is the champion bit-exactly.
            # theta = -1/3 lands the sigma exponent on 1.0, which is ADAM's
            # studentisation, at the champion's own SNR steepness -- a point
            # this family has never been able to express.
            #
            # AND IT IS NEARLY FREE IN JITTER, which is what makes it testable
            # at all. H91 showed the metric pays for rms log-jitter and H136
            # measured the champion at 0.00443, sitting on H91's optimum of
            # 0.0045, so any factor multiplied into the profile normally
            # spends that budget. This one does not: scripts/act_wiring.py
            # measures the sufficient statistic at 15.4x lower variance than
            # the collapsed estimate (closed form sqrt(BT/din) = 13.1), and
            # the profile drifts on the timescale of the run rather than the
            # step (H127), so its contribution to shake is second order.
            #
            # WHY MULTIPLY RATHER THAN REPLACE. Replacing r and c outright was
            # the first version and it lost by +0.62. h137_diag.py explains
            # why: vm's profile is nearly ORTHOGONAL to the gradient's (row
            # log-corr 0.455, col 0.285) because the momentum's cross-row
            # cancellation varies enormously with rho, so vm's dynamic range is
            # ~100x vg's. The sufficient statistic is an excellent estimator of
            # sigma^2 and a poor one of what the champion actually uses. As a
            # FACTOR it contributes exactly the part it measures well.
            theta = float(grp['equil_act'])
            pr = self.actstat.profiles(id(w))
            if pr is not None:
                a_r, b_c = pr
                if (a_r.shape[0] == base.shape[0]
                        and b_c.shape[0] == base.shape[1]):
                    a_r = a_r.to(base.dtype).clamp_min(1e-30)
                    b_c = b_c.to(base.dtype).clamp_min(1e-30)
                    r = r * (a_r / a_r.mean()).pow(theta).reshape(-1, 1)
                    c = c * (b_c / b_c.mean()).pow(theta).reshape(1, -1)
                    # Restore r.mean() == c.mean() == vbar. Load-bearing, not
                    # tidiness: eps = F2X2_EPS * vbar^(alpha-0.5) is calibrated
                    # against that invariant, and a mean-1 factor raised to
                    # theta does not preserve a mean of 1.
                    r = r * (vbar / r.mean().clamp_min(1e-30))
                    c = c * (vbar / c.mean().clamp_min(1e-30))
        if sub_l:
            # H136: SUBTRACT the noise floor instead of trying to average it
            # away. The estimator the whole family has been using is BIASED,
            # the bias is known in closed form, and it is already measured.
            #
            # THE BIAS. Write g = s + n with n the minibatch noise. The metric
            # is built from the Nesterov blend u, which has unit gain on s and
            # a variance gain of k on n:
            #
            #     E[u^2] = s^2 + k sigma^2,   k = (1-b)^2(1+b)^2 + b^4(1-b)/(1+b)
            #     E[g^2] = s^2 +   sigma^2
            #
            # so `vm` overstates the signal power by exactly k*sigma^2 and
            # `vg` measures sigma^2 (up to the same s^2). H135 attacks that
            # floor by driving k down with a slower first moment, which works
            # -- vm/vg falls 6.6x at beta3=0.99 -- but only asymptotically, and
            # it pays for every factor with metric LAG (68 -> 148 steps).
            #
            # THE POINT: THE FLOOR NEED NOT BE AVERAGED AWAY, IT CAN BE
            # CANCELLED. Two buffers whose means differ by exactly the thing we
            # want removed admit a difference, not just a ratio:
            #
            #     vm - k*vg  =  (s^2 + k sigma^2) - k (s^2 + sigma^2)
            #                =  (1 - k) s^2
            #
            # an UNBIASED estimate of the per-row signal power, up to a global
            # constant that polar() cannot see. Zero staleness, zero extra
            # state beyond `vg`, one axpy. `lam` is expressed as a FRACTION of
            # k, so lam=0 is the champion bit-exactly and lam=1 is the exactly
            # unbiased estimator, with the interior a continuous bias/variance
            # dial. That dial is the real content: the subtraction removes bias
            # but amplifies the estimator's variance, and the analysis below
            # says the two are comparable here, so the optimum is interior and
            # has to be measured rather than derived.
            #
            # WHY THIS IS NOT `snr<gamma>` AND NOT REACHABLE BY ANY EXISTING
            # ARM. Every metric this program has run is a PRODUCT OF POWERS of
            # the available buffers -- src picks vm or vg, snr<gamma> gives
            # vm^(alpha-gamma) vg^gamma, sm_p changes the moment order. A
            # product of powers is monotone in each buffer and can never
            # cancel; it can only interpolate between the two floors. The
            # cancellation needs a DIFFERENCE, and no spec in the family could
            # express one.
            #
            # WHY r AND c AND NOT `base`. The subtraction is a cancellation of
            # two noisy quantities, so it amplifies relative error, and per
            # element the estimate is hopeless: the residual signal is ~0.0008
            # sigma^2 against a per-element fluctuation of order sigma^2. The
            # row and column MEANS are where it becomes usable -- averaging
            # over the 384-to-1152 entries of a row cuts the estimator's noise
            # by sqrt(n) to ~3e-4 sigma^2, of order the signal itself. The
            # subtraction is done exactly where the statistic can support it,
            # and nowhere finer. Linearity means this is identical to
            # subtracting elementwise and then reducing, so nothing is lost by
            # waiting: mean_j(vm) - k mean_j(vg) = mean_j(vm - k vg).
            #
            # THE FLOOR. After subtraction roughly half the rows go negative --
            # that is not a bug, it is what an unbiased estimator of a quantity
            # near zero does, and the probe measured the median row at rho-k ~
            # 0.0008 with q05 BELOW k. They are clamped to a small multiple of
            # that row's own noise scale, so the metric never claims to read
            # below its own resolution and the clamp is per-row rather than
            # global. Rows that clamp all receive the same treatment, which is
            # the correct answer for rows with no detectable signal: divide by
            # the noise scale, and by nothing else.
            k = self._noise_gain(grp)
            gb = st['vg'] / bias_corr
            rg = gb.mean(dim=1, keepdim=True)
            cg = gb.mean(dim=0, keepdim=True)
            lk = sub_l * k
            r = (r - lk * rg).clamp_min(F2X2_SUB_FLOOR * rg)
            c = (c - lk * cg).clamp_min(F2X2_SUB_FLOOR * cg)
            # The untouched path guarantees r.mean() == c.mean() == vbar, both
            # being grand means of the same `base`. The clamp breaks that, and
            # `eps` is calibrated as vbar**(alpha-1/2) against exactly that
            # invariant, so it is restored: c is rescaled to r's mean (a
            # positive scalar, invisible to the scale-invariant polar) and vbar
            # is taken from r. Without this the eps floor would drift with lam
            # and the sweep would confound the subtraction with an eps change.
            vbar = r.mean().clamp_min(1e-30)
            c = c * (vbar / c.mean().clamp_min(1e-30))
        if grp.get('sec', False):
            r, c, vbar = self._secant(m, w, st, grp, r, c, vbar)
        # H65: blend the residual-axis profile toward the depth-pooled one.
        # lam == 0 skips the block outright, so every equil:/eqa:/eqm:/eqns:
        # row already in the ledger is BIT-unchanged; scripts/xl_wiring.py
        # checks that. The blend is GEOMETRIC because these are scales and the
        # exponent below is a power, and the pooled vector is first rescaled to
        # the private vector's own mean so `vbar` and the eps-vs-d unit matching
        # argued below are untouched.
        xlam = grp.get('xl_lam', 0.0)
        if xlam:
            dout, din = u.shape
            axis = 'row' if dout <= din else 'col'
            pv = (self._xl or {}).get((dout, din, axis))
            if pv is not None:
                if axis == 'row':
                    pv = pv * (r.mean() / pv.mean().clamp_min(1e-30))
                    r = r.clamp_min(1e-30).pow(1 - xlam) * pv.clamp_min(1e-30).pow(xlam)
                else:
                    pv = pv * (c.mean() / pv.mean().clamp_min(1e-30))
                    c = c.clamp_min(1e-30).pow(1 - xlam) * pv.clamp_min(1e-30).pow(xlam)
        # H32's side knob. F57 proves the two sides are structurally different
        # operations: the COLUMN scale is a right-preconditioner, so it leaves
        # the update's column space exactly invariant and only rotates within
        # it; the ROW scale is a left-preconditioner and moves that column
        # space. They have been run together since round 11 purely because
        # they arrive in one formula.
        #
        # `r` and `c` both have mean vbar, so replacing one profile by its own
        # mean is exactly "drop that side": r*vbar/vbar = r and vbar*c/vbar = c.
        # That keeps all three arms in the same units, which matters because
        # the eps below scales as vbar**(alpha-1/2).
        #
        # 'rc' is written as the literal original expression rather than as a
        # branch that happens to reduce to it, so every equil:/eqa:/eqm:/eqns:
        # row already in the ledger is BIT-unchanged. scripts/side_wiring.py
        # checks that in both directions.
        a = grp['equil_alpha']
        if grp.get('sm_p', 2.0) != 2.0:
            # Hold `d`'s units at m^(2*alpha) so the moment order is not
            # confounded with alpha. Branched rather than always evaluating
            # 2*a/p, so p == 2 traverses the identical arithmetic and every
            # row already in the ledger stays bit-exact.
            a = 2.0 * a / grp['sm_p']
        mp = grp.get('mp_period', 1)
        if mp > 1 and 'mp_phase' not in st:
            # H103: WHEN each matrix refreshes, not how often.
            #
            # With a single period every parameter refreshes on the same step,
            # so the entire preconditioner moves at once and then sits still
            # for k-1 steps. The update direction therefore takes one
            # synchronised kick per period. Spreading the phases costs exactly
            # nothing -- the same number of refreshes happen, on different
            # steps -- and turns one large simultaneous change into k small
            # staggered ones.
            #
            # This is the free half of H91's question. That experiment could
            # only trade rarer-and-larger against more-frequent-and-smaller by
            # also changing the metric's VALUES, and lost. Staggering changes
            # no value anywhere; each matrix sees exactly the metric it would
            # have seen, offset in time.
            nxt = getattr(self, '_mp_next', 0)
            st['mp_phase'] = (nxt * 7919) % mp if grp.get('mp_stagger') else 0
            self._mp_next = nxt + 1
        if mp > 1 and 'mp_d' in st and \
                ((st.get('mp_t', 0) + st.get('mp_phase', 0)) % mp) != 0:

            # H101: the metric is DELIBERATELY still, so stop paying full price
            # for it every step.
            #
            # The champion's whole content is that this diagonal wants a ~50
            # step timescale (beta2 = 0.98 at a 9,600-step budget), and the
            # horizon law says that window grows with the budget. A statistic
            # that is smoothed to move slowly is being recomputed from scratch
            # every single step, and experiments/equil_cost.py prices that at
            # ~2.0 ms of a ~25.6 ms step -- reductions, an m x n materialisation
            # of r*c/vbar, and an m x n transcendental.
            #
            # H100 is what makes this the highest-value change available: the
            # family runs at 1.20x muon's per-step cost for a 1.12x step ratio,
            # so RC is underwater and nearly all the headroom is in the price
            # rather than the behaviour. Cutting the metric's cost by `mp` is
            # a direct attack on the surcharge.
            #
            # `vm` still advances EVERY step (0.38 ms, and skipping it would
            # change the statistic rather than just its refresh rate), so this
            # samples the same trajectory on a coarser grid instead of
            # following a different one.
            #
            # The risk is priced and it is small. H91 measured what happens
            # when the metric's motion is concentrated into rarer, larger
            # jumps: it loses, but only by +0.0002..+0.0004. Against that, one
            # e-fold of compute is worth 0.0638 of loss on Muon's measured
            # curve, so saving even 5% of the step is worth ~0.0031 -- an order
            # of magnitude more than the staircase is expected to cost.
            st['mp_t'] += 1
            d, eps = st['mp_d'], st['mp_eps']
        else:
            side = grp['equil_side']
            if side == 'rc':
                r1 = r * c / vbar
            elif side == 'r':
                r1 = r
            elif side == 'c':
                r1 = c
            else:
                raise ValueError(
                    f"equil_side must be 'rc', 'r' or 'c', not {side!r}")
            d = r1.sqrt() if a == 0.5 else r1.pow(a)
            if snr_g:
                # The gate, built on the SAME side as `r1` so the two factors
                # act on the same axes and `equil_side` keeps its meaning.
                #
                # Each side's ratio is normalised to unit mean before the
                # power. That is not cosmetic: `eps` below is calibrated as
                # vbar**(alpha-1/2) to hold eps/d constant along the alpha
                # axis, and a gate with unit mean leaves d's SCALE alone so
                # that calibration still holds. It also makes gamma a pure
                # measure of how much SPREAD in reliability is exploited,
                # unconfounded with an overall step change -- which would be
                # invisible anyway, since polar() is scale-invariant in its
                # input, but would silently move the eps floor.
                #
                # The ratio is clamped into (1e-6, 1]. Above 1 is not
                # meaningful -- vm cannot exceed vg except by sampling error,
                # since squaring after averaging cannot add energy -- and
                # letting a numerical excursion through would AMPLIFY the row
                # it should merely trust fully. Below, a dead row has vm and vg
                # both at roundoff and their ratio is arbitrary.
                gb = st['vg'] / bias_corr
                if side == 'rc':
                    sr = (base.mean(dim=1, keepdim=True)
                          / gb.mean(dim=1, keepdim=True).clamp_min(1e-30))
                    sc = (base.mean(dim=0, keepdim=True)
                          / gb.mean(dim=0, keepdim=True).clamp_min(1e-30))
                    sr = sr.clamp(1e-6, 1.0)
                    sc = sc.clamp(1e-6, 1.0)
                    gate = ((sr / sr.mean()) * (sc / sc.mean()))
                else:
                    dim = 1 if side == 'r' else 0
                    s1 = (base.mean(dim=dim, keepdim=True)
                          / gb.mean(dim=dim, keepdim=True).clamp_min(1e-30))
                    s1 = s1.clamp(1e-6, 1.0)
                    gate = s1 / s1.mean()
                # gamma > 0 SHRINKS d on reliable rows, so they are divided by
                # less and dominate the frame more. The sign convention is the
                # opposite of `alpha`'s on purpose: alpha damps large rows,
                # gamma promotes trustworthy ones, and writing them with the
                # same sign would make `snr<gamma>` read as a second alpha.
                d = d / gate.pow(snr_g)
            d = self._deadband(d, st, grp)
            eps = F2X2_EPS if a == 0.5 else F2X2_EPS * vbar.pow(a - 0.5)
            if mp > 1:
                st['mp_d'], st['mp_eps'] = d, eps
                st['mp_t'] = st.get('mp_t', 0) + 1

        # H30's exponent. alpha == 0.5 is special-cased to `.sqrt()` rather
        # than `.pow(0.5)` so the default path is BIT-identical to what every
        # `equil:` spec ran before this parameter existed -- torch.pow(x, 0.5)
        # and torch.sqrt(x) are not guaranteed to agree in the last ulp, and a
        # wiring control that is only almost exact is not a control.
        #
        # The eps must carry the SAME UNITS as d or the alpha axis is
        # confounded with eps-domination. r1 has the units of the second
        # moment, so d ~ vbar**alpha: a FIXED eps is negligible at alpha=1/2
        # (d ~ 1e-3) and total at alpha=2 (d ~ 1e-12). scripts/alpha_premise.py
        # measured that collapse directly -- at alpha=2 the operator returned
        # to MUON (relF vs alpha=0 of 0.0001, row imbalance back to its
        # unequilibrated 22.55) purely because eps had swallowed d. Scaling eps
        # as vbar**(alpha-1/2) holds eps/d constant along the axis, and
        # vbar**0 is exactly 1.0, so alpha=1/2 -- every `equil:` row already in
        # the ledger -- is bit-unchanged. The branch keeps that literal rather
        # than trusting float32 tensor-vs-python-scalar addition to agree.
        # `m_hat` is NAMING ONLY. The two lines below must stay the exact same
        # sequence of tensor ops the single expression
        # `x = (m / (1 - grp['momentum'] ** t)) / (d + eps)` performed, in the
        # same order, because that is what every equil:/eqa:/eqm:/eqns: row in
        # the ledger ran. Python already evaluated the parenthesised bias
        # correction first, so binding it to a name changes nothing -- but it
        # has to be BOUND, because H29's iteration below re-divides the SAME
        # bias-corrected momentum by a new diagonal each pass.
        m_hat = m / (1 - grp['momentum'] ** t)
        x = m_hat / (d + eps)
        if grp.get('mcm', False):
            # H93: the momentum buffer is STALE WITH RESPECT TO THE METRIC.
            #
            # The line above divides the whole accumulated history by TODAY's
            # diagonal. But the gradient that entered the buffer 50 steps ago
            # was a direction in the geometry of 50 steps ago, and it is being
            # re-expressed in today's. Unrolling makes the mismatch explicit --
            # the operator's input actually obeys
            #
            #     x_t = beta * (d_{t-1}/d_t) * x_{t-1} + (1-beta) * g_t/d_t
            #
            # so every step multiplies the ENTIRE history by the metric's
            # step-to-step ratio. A proper mirror-descent accumulation would
            # normalise each gradient by the metric contemporaneous with it,
            #
            #     xn_t = beta * xn_{t-1} + (1-beta) * g_t/d_t
            #
            # and the two differ by exactly the metric's drift. That is not a
            # coincidence: it says the champion's mechanism and this defect are
            # the same fact seen from two sides. Holding the metric still is
            # what makes the stale history approximately correct, which is why
            # smoothing it was worth 1.29x and why the tolerable jitter falls
            # as the horizon grows -- longer runs carry longer histories.
            #
            # This accumulates the normalised gradient directly, in a parallel
            # buffer with the same beta and the same Nesterov blend, so the
            # ONLY difference from the line above is which metric each
            # gradient meets. It costs one buffer and no matmul.
            #
            # Registered prediction, before running: if this is right, the
            # champion's beta2 optimum must WEAKEN -- a consistent history does
            # not need a still metric to stay correct. A win that leaves
            # beta2* where it is would mean the mechanism is something else.
            if 'bufn' not in st:
                st['bufn'] = torch.zeros_like(m)
            gn = g.float() / (d + eps)
            bufn = st['bufn']
            bufn.lerp_(gn, 1 - grp['momentum'])
            un = (gn.lerp(bufn, grp['momentum']) if grp['nesterov']
                  else bufn.clone())
            x = un / (1 - grp['momentum'] ** t)
        # H39b: the COMBINED frame. `equil_wbeta` folds a second, weight-derived
        # diagonal in alongside the derivative-derived one above.
        #
        # The two sources are not redundant. The momentum diagonal is a noisy
        # rank-1 curvature estimate; the weight diagonal says where the neuron
        # currently SITS, so a row of W at a larger radius takes a smaller
        # relative step. RC uses only the first and R38-M measured the second
        # alone recovering a large share of RC's gain with no derivative
        # information at all -- which is only possible if they overlap
        # partially, leaving something for a combination to collect.
        #
        # Sign matters and both are meaningful. beta > 0 damps large-norm rows
        # (equilibration, matching the sign convention of `alpha`). beta < 0
        # AMPLIFIES them, which makes the pair (alpha>0, beta<0) the per-neuron
        # analogue of LARS/LAMB's ||w||/||g|| trust ratio -- that rule is a
        # per-LAYER scalar in the literature, and this is the same quantity
        # resolved per row and applied inside the polar.
        #
        # It is normalised by its own mean, so `dw` is dimensionless with mean
        # about 1 and cannot disturb the `eps`-vs-`d` unit matching argued
        # above -- the alpha axis stays unconfounded. beta == 0 skips the block
        # outright so every equil:/eqa:/eqm:/eqns: row already in the ledger is
        # BIT-unchanged; scripts/wframe_wiring.py checks that.
        b = grp['equil_wbeta']
        if b != 0:
            wb = w.float() * w.float()
            rw = wb.mean(dim=1, keepdim=True)
            cw = wb.mean(dim=0, keepdim=True)
            vbw = wb.mean().clamp_min(1e-30)
            if side == 'rc':
                rw1 = rw * cw / vbw
            elif side == 'r':
                rw1 = rw
            else:
                rw1 = cw
            dw = (rw1 / vbw).clamp_min(1e-12).pow(b)
            x = x / dw
        lam = grp['lam_scale']
        if grp['mode'] in LAM_IN_SIGMA_UNITS:
            lam = lam * x.float().norm() / (min(x.shape) ** 0.5)
        if grp['equil_polar'] == 'ns':
            # H34: the DEPLOYABLE route. Every `equil:`/`eqa:` row in the
            # ledger reaches its polar factor through `shaped()`, which takes
            # an exact SVD -- measured at ~400 s/run against `muon`'s ~25 s,
            # a 16x tax. That was a deliberate choice, not an oversight: the
            # docstring above turns on it, because MuonEq's stated mechanism
            # is the conditioning of a FINITE-STEP Newton-Schulz (their Thm
            # 3.1), and an exact polar has no finite-step error to improve.
            # Excluding their mechanism required paying for the SVD.
            #
            # It also means the frame gain has only ever been measured on a
            # route nobody would ship. F31 established p = 0 is the one
            # exponent a polynomial iteration computes natively, and F42's
            # arm is p = 0 -- so this arm should exist, and its cost should
            # be Muon's plus an O(nm) elementwise divide.
            #
            # Two ways this can fail, and they are opposite:
            #   the gain DIES  -> the frame effect was an artifact of exact
            #                     spectra and F42 has no deployable form.
            #   the gain GROWS -> MuonEq's conditioning mechanism is real AND
            #                     additive to the frame effect, since F41
            #                     measured alpha=1/2 cutting the condition
            #                     number 184187 -> 114290, and NS's error is
            #                     what conditioning drives.
            # Both are worth the GPU time; neither is currently known.
            #
            # `mode`/`p`/`lam` are IGNORED on this route by construction --
            # a quintic cannot realise an arbitrary spectral shape -- so
            # train.py rejects any eqns spec with p != 0 rather than
            # silently dropping it.
            #
            # H38's `pe<k>` swaps the POLYNOMIAL, not the step count: Polar
            # Express (arXiv:2505.16932) runs a per-step minimax-optimal
            # schedule of the same quintic degree, so it costs the same two
            # matmuls per step and converges where Jordan's fixed coefficients
            # land on a period-4 orbit (F74). Measured on this dump at equal
            # steps, bf16: 0.1899 -> 0.0965 relF at k=5, 0.2135 -> 0.0230 at
            # k=8, winning every cell. The branch is skipped ENTIRELY when the
            # token is absent, which is what keeps the ledger's rows bit-exact.
            def _polar_of(xx, sst):
                """The route `x` takes to its polar factor.

                Factored out of the straight-line code so H129 can apply it per
                functional block. `sst` is the state the route may cache into
                (`_pnrm`'s power-iteration probe, any warm start); passing `st`
                reproduces the original expression exactly.
                """
                if grp['equil_pe_steps']:
                    return polar_express(xx.to(u.dtype),
                                         steps=grp['equil_pe_steps']).float()
                _pf = ns_cubic if grp.get('polar_deg', 5) == 3 else ns_quintic
                _pk = dict(coeffs=grp['ns_coeffs']) if _pf is ns_quintic else {}
                _wl = grp.get('wlam', 0.0)
                if _wl:
                    _pk['warm'] = sst.get('warm')
                    _pk['wlam'] = _wl
                r = _pf(xx.to(u.dtype), steps=grp['ns_steps'],
                        nrm=self._pnrm(xx, sst, grp), **_pk).float()
                if _wl:
                    sst['warm'] = r.detach().clone()
                return r

            _sk = (getattr(self, '_split_k', None) or {}).get(id(w), 1)
            if _sk > 1:
                # H129: the fused parameter is not one map. `qkv` is Q, K and V
                # (and nh heads inside each); `up` is a gated MLP's gate and
                # value branches. For a row split M = [A; B; C],
                #   polar(M) = [A; B; C] (A^T A + B^T B + C^T C)^{-1/2}
                # which equals the blockwise polar ONLY if the block Grams are
                # mutually proportional. They are not: split_headroom.py
                # measures a Gram defect of ~0.7 and the fused polar handing
                # Q/K/V up to 2.5x unequal Frobenius mass. Each block gets its
                # own polar AND its own sub-state, so the power-iteration probe
                # belongs to the block instead of being shared through `st`.
                _ss = st.setdefault('split_st', [dict() for _ in range(_sk)])
                o = torch.cat([_polar_of(b, _ss[i]) for i, b
                               in enumerate(torch.chunk(x, _sk, dim=0))], dim=0)
                # Frobenius budget match. k block polars carry k*min(m/k, n)
                # unit singular values against the fused min(m, n), so without
                # this the split update is simply a sqrt(3)x bigger step and the
                # arm would measure step size rather than the operator -- the
                # exact error findings-round-06 caught, where an apparent
                # superadditivity vanished once the step size was matched.
                _m, _n = x.shape
                o = o * self._split_budget(x.shape, _sk)
            else:
                o = _polar_of(x, st)
        else:
            o = shaped(x, grp['mode'], grp['p'], lam,
                       hump_tally=self.hump_tally)
        # H29's K axis: Aurora's ITERATION (arXiv 2606.27715). Everything above
        # takes ONE row/column rescale and ONE polar step. Aurora takes K of
        # them, and K = 1 -- every row already in the ledger -- is its first
        # pass exactly.
        #
        # THE SHIPPED CODE IS NOT THE PUBLISHED PSEUDOCODE, and the difference
        # is the whole operator. Their Algorithm 3 reads
        # `X_{k+1} = polar(sqrt(n/m) D_k^-1 X_k)`, i.e. the accumulated
        # diagonal applied to the PREVIOUS POLAR ITERATE. `src/aurora.py` in
        # github.com/tilde-research/aurora-release does something else: `D` is
        # initialised to `1/rownorm(G)` and every pass computes
        # `polar(D * G32)` against the FIXED ORIGINAL momentum, updating
        # `D = D * (target_row_sq / row_sq)**pp_beta` where `row_sq` are the
        # squared row norms of the POLAR OUTPUT and `target_row_sq = n/m`. So
        # the shipped algorithm is a damped multiplicative fixed-point search
        # for a diagonal `D` such that `polar(D M)` has uniform rows -- it
        # equilibrates the OUTPUT, not the operand. That is a different device
        # from this program's single-shot arm, which equilibrates the operand
        # from the momentum's own row norms, and it is the shipped one that is
        # ported here: reimplementing the pseudocode would price an algorithm
        # nobody ran. Their defaults are pp_iterations = 2 (this K) and
        # pp_beta = 0.5 (this equil_beta); rows are plain L2 norms.
        #
        # `1/(d + eps)` is Aurora's initial `D`: this codebase already built
        # the first diagonal from the momentum's row/column statistic, and
        # dividing by it is the same operation their `1/rownorm(G)` performs,
        # so the K = 1 pass is shared rather than duplicated.
        #
        # THE FIXED POINT IS PROVABLY UNREACHABLE, by Aurora's own Prop 3.1: a
        # tall matrix cannot be both column-orthogonal and row-uniform. Every
        # pass ends in a polar step, so the output is column-orthogonal by
        # construction and its rows CANNOT be made uniform. The iteration is
        # chasing a target its own paper proves it cannot hit, which is why K
        # is an empirical axis and not a convergence tolerance -- and why
        # `tgt` is a target the row norms approach rather than attain.
        #
        # K == 1 SKIPS THIS BLOCK ENTIRELY -- `dinv` and `tgt` are not even
        # computed -- rather than running one pass of a loop that happens to
        # reduce to the identity. Same reason `b == 0` skips the outer rescale
        # below and `alpha == 0.5` takes `.sqrt()` above: every spec string in
        # results/ledger.jsonl must be bit-unchanged BY CONSTRUCTION, not by a
        # float32 coincidence in the last ulp. scripts/kaxis_wiring.py checks
        # it in both directions.
        kk = int(grp['equil_k'])
        if kk > 1:
            beta_k = float(grp['equil_beta'])
            # n / m = cols / rows. For a column-orthogonal U the row squares
            # sum to ||U||_F^2 = n, so n/m is their MEAN and the only value a
            # uniform-row target could take.
            tgt = o.shape[-1] / o.shape[-2]
            dinv = 1.0 / (d + eps)
            for _ in range(kk - 1):
                rs = o.float().pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-30)
                dinv = dinv * (tgt / rs).pow(beta_k)
                # The ORIGINAL bias-corrected momentum, every pass. Feeding
                # the previous iterate here instead is the pseudocode's
                # algorithm, not the shipped one.
                xk = m_hat * dinv
                if grp['equil_polar'] == 'ns':
                    # The SECOND polar step, and on this route it is the one
                    # Aurora's diagonal is read off -- so it has to run the
                    # same polynomial as the first. A K=2 arm whose refinement
                    # pass quietly reverted to Jordan's quintic would be
                    # neither the PE arm nor the NS arm.
                    if grp['equil_pe_steps']:
                        o = polar_express(xk.to(u.dtype),
                                          steps=grp['equil_pe_steps']).float()
                    else:
                        o = ns_quintic(xk.to(u.dtype),
                                       steps=grp['ns_steps'],
                                       coeffs=grp['ns_coeffs']).float()
                else:
                    # `lam` is deliberately NOT recomputed from `xk`. It is
                    # non-zero only for the LAM_IN_SIGMA_UNITS modes, which no
                    # equil-family spec uses (all are power:0:0) and which the
                    # ns route rejects outright, so recomputing it would change
                    # nothing that is run and would silently make the K axis
                    # two variables wide if one ever were.
                    o = shaped(xk, grp['mode'], grp['p'], lam,
                               hump_tally=self.hump_tally)
        # H31: the OUTER rescale, applied to the polar factor instead of (or as
        # well as) its operand. This is the axis that separates the two
        # mechanisms the whole program has been unable to tell apart:
        #
        #   b = 0            polar(D_r^-a M D_c^-a)             a CHANGE OF FRAME
        #   a = 0, b > 0     D_r^-b polar(M) D_c^-b             PER-NEURON STEP SIZES
        #   a = b            D^-b polar(D^-a M D^-a) D^-b       MALT 2608.05088
        #
        # Both single-sided arms rescale by the same numbers; they differ only
        # in whether the rescale happens before or after the polar step, and
        # the polar step is exactly what does not commute with a diagonal. So
        # this is a genuinely single-variable contrast, which is why it is the
        # right falsifier for F39-F42 rather than a fourth variation on them.
        #
        # b == 0 skips the block ENTIRELY rather than multiplying by a tensor
        # of ones: every `equil:`/`eqa:` row already in the ledger must stay
        # bit-identical, and `o * ones` is not guaranteed to be a no-op in the
        # last ulp once the renormalisation below is folded in.
        b = grp['equil_out']
        if b:
            # H36: the outer factor changes TWO things at once, and F62 is the
            # reason that matters. Frobenius grafting pins ||o||_F while the
            # rescale reshapes the singular-value profile, so ||o||_2 -- the
            # norm Muon's step size is actually set by -- moves anyway.
            # scripts/outer_inflation.py measures it on this exact code path:
            # 1.296x at b=0.5, 1.65x at b=1, monotone, with ||o||_F flat to
            # 3e-8. So `fro` is the (shape=B, magnitude=B) corner, and the two
            # off-diagonal corners isolate the channels:
            #
            #   graft='fro'   o_d rescaled to ||o||_F      shape B, magnitude B
            #   graft='spec'  o_d rescaled to ||o||_2      shape B, magnitude MUON
            #   graft='mag'   o   rescaled to ||o_d||_2    shape MUON, magnitude B
            #
            # 'mag' keeps Muon's direction EXACTLY and applies only the scalar
            # spectral inflation the 'fro' arm would have taken -- a per-layer,
            # per-step adaptive step size and nothing else. 'spec' keeps the
            # per-neuron reweighting and removes the magnitude change.
            graft = grp['equil_graft']
            fro = o.norm()
            eps_b = F2X2_EPS if b == 0.5 else F2X2_EPS * vbar.pow(b - 0.5)
            if graft == 'fro':
                # Untouched, and it must stay untouched: every equil:/eqa:/eqm:
                # row already in the ledger came through these two lines.
                o = o / (r1.pow(b) + eps_b)
                o = o * (fro / o.norm().clamp_min(1e-12))
            elif graft in ('spec', 'mag'):
                od = o / (r1.pow(b) + eps_b)
                od = od * (fro / od.norm().clamp_min(1e-12))
                # ||o||_2 is EXACTLY 1 when `o` is an untilted exact polar
                # factor: `shaped(x, 'power', 0, 0)` returns U @ Vh, whose
                # every singular value is 1 by construction. That is the case
                # for every spec H36 runs -- the inner `a` knob preconditions
                # the polar's INPUT, so its output is still an exact polar
                # factor -- so the second spectral norm on the step path is
                # analytically removable rather than merely cheap. It halves
                # the remaining cost and it is exact, not approximate.
                # `ns` is excluded because a 5-step polynomial is only
                # approximately orthogonal. scripts/snorm_fastpath.py proves
                # the branch against the general route on the real code path.
                exact_polar = (grp['equil_polar'] != 'ns'
                               and grp['mode'] == 'power'
                               and grp['p'] == 0 and lam == 0)
                s0 = o.new_tensor(1.0) if exact_polar else _snorm2(o)
                sd = _snorm2(od)
                o = od * (s0 / sd) if graft == 'spec' else o * (sd / s0)
            else:
                raise ValueError(
                    f"equil_graft must be 'fro', 'spec' or 'mag', not "
                    f"{graft!r}")
        return o.to(u.dtype)

    def _orth_batched(self, us, grp):
        """Same map as _orth, applied to a stack of same-shape matrices."""
        U = torch.stack([x.float() for x in us])
        v = grp['variant']
        if v == 'gain':
            return gain_interp_ns(U, grp['alpha'], grp['ns_steps'])
        if v == 'rot':
            return orth_perturb(polar_ns(U), grp['alpha'])
        if v == 'nsf32':
            return ns_quintic(U, steps=grp['ns_steps'], dtype=torch.float32)
        fro = U.flatten(1).norm(dim=1).view(-1, 1)
        f = self._gain_fn(grp, fro)
        return shape_spectrum(U, f, grp['snorm'], driver=grp['driver'])

    @torch.no_grad()
    def _polar_ns(self, X, grp):
        """polar(X) by the same Newton-Schulz the step itself uses.

        NOT a polar in any convergent sense, and kept only because measuring
        that is what killed the fast route's first design. `ns_quintic` drives
        singular values into [0.682, 1.134] and leaves them there at 5, 8, 12,
        16 and 24 steps alike, in bf16 and in fp32. See `_reten`.
        """
        return ns_quintic(X, steps=grp['ns_steps']).float()

    @torch.no_grad()
    def _reten(self, o, st, grp):
        """H35: reweight the step by MEASURED RETENTION instead of by sigma.

        F59 measured, per spectral band, the ratio

            rho = || sum_t polar(M_t) v || / sum_t || polar(M_t) v ||

        -- how much of the budget spent in direction v survives as net
        displacement, against a random-walk floor of 1/sqrt(T). It is nearly
        FLAT across the spectrum (1.23x spread) where sigma varies 11.76x.

        The derivation in H35 says benefit carries a factor of rho and cost
        does not (an incoherent direction pays full price every step and
        delivers sqrt(T) instead of T), so the optimal gain is g ~ rho.

        The useful accident is that rho is not something to be estimated. Let
        A = mean_t polar(M_t). Then ||A v_i|| IS rho_i, so

            A = polar(A) . V diag(rho) V^T

        and A is ALREADY the flat update reweighted by retention. Two forms,
        which are deliberately not the same experiment:

          'shape' : o <- polar(M_t) . (A^T A)^{gamma/2}      -- shape only
          'lag'   : o <- A                                    -- shape + delay

        `lag` is one buffer and no decomposition, but using A as the step also
        delays it; `shape` applies the same reweighting to the CURRENT step's
        direction and so isolates the allocation from the filter. A result on
        `lag` that does not reproduce on `shape` is a momentum-schedule result.
        `lagctl` (handled in step(), before the operator) is the matched
        control: the same second filter with polar applied LAST.

        Three details that are load-bearing rather than incidental:

        * The right side, not the left. Retention was defined on INPUT
          directions v_i, so the gain is a right-multiplication V S^g V^T =
          (A^T A)^{g/2}. (A A^T)^{g/2} on the left is a different operator and
          would not be the measured quantity.
        * rho is normalised by its own max before exponentiating. The
          derivation is about the RELATIVE profile, and dividing it out makes
          the operator independent of A's overall scale -- which is what makes
          the EMA's bias correction cancel exactly, in both forms, so none is
          applied.
        * The early-step path needs no special case. At step 1, A is a multiple
          of a single polar output, whose spectrum is flat, so the operator
          warms up THROUGH muon rather than starting somewhere arbitrary.
        """
        gamma, mode = grp['reten_gamma'], grp['reten_mode']
        snm = grp.get('reten_norm', 'fro') == 'snorm'
        knl = grp.get('reten_null', 'clamp') == 'edge'
        of = o.float()
        if 'ra' not in st:
            st['ra'] = torch.zeros_like(of)
        ra = st['ra']
        ra.lerp_(of, 1 - grp['reten_beta'])

        if mode == 'shape' and gamma == 0.0:
            # The wiring control, returned EXACTLY rather than computed. At
            # gamma = 0 the operator is the identity, but building it as
            # V diag(1) V^T and multiplying leaves a V V^T round-trip residue
            # -- measured at 4.19e-18, tiny but not zero, which makes "bitwise
            # muon" false, and a control that is only almost exact is not one.
            # Same precedent as `white` returning the bare muon path at p = 0.
            #
            # `ra` is advanced BEFORE this return, so the control carries the
            # identical buffer state every other cell of the family does. See
            # _advance_v for why that convention is not optional here.
            return o

        if mode == 'lag':
            out = ra.clone()
        elif grp['reten_route'] == 'fast':
            # The deployable route, and the reason it exists is that the eigh
            # route is not deployable. `torch.linalg.eigh(gram.double())` on a
            # (384, 1024) matrix is a 1024x1024 FLOAT64 decomposition, once per
            # matrix per step, on a card that runs fp64 at 1/64 rate.
            #
            # THE ROUTE THIS REPLACED, AND WHY IT DIED. The research doc named
            # a Newton-Schulz identity as the deployable path: since
            # polar(A) = U V^T, polar(A)^T A = V S V^T = (A^T A)^{1/2}, one
            # quintic and two matmuls instead of a decomposition. It is
            # algebraically correct and it does not work, because `ns_quintic`
            # is not a polar approximation in any convergent sense. Measured:
            # its output's singular values sit in [0.682, 1.134] and STAY
            # there -- 5, 8, 12, 16, 24 steps, bf16 or fp32, the band does not
            # move. Jordan's quintic is tuned for slope at zero, not for
            # convergence to one. So polar_ns(A)^T A = V f(S) S V^T with f
            # off by up to 30%, and the end-to-end error against the eigh
            # route plateaus at 1.7e-01 and will not come down. That is not a
            # cheap version of the operator, it is a different operator, and
            # it is recorded here rather than shipped with a loose tolerance.
            #
            # What survives is exact:
            #
            #   gamma = 2   (A^T A)^1 = A^T A          one matmul, no eigh
            #   otherwise   the same eigh in FLOAT32 rather than float64
            #
            # The float32 switch is the mundane one and probably the whole
            # saving: the operator's output is renormalised to ||o||_F and
            # then multiplied by a learning rate, so the precision the
            # decomposition needs is set by what the STEP can resolve, not by
            # what an eigendecomposition can. Agreement against the float64
            # route is checked end to end in scripts/reten_wiring.py rather
            # than argued from that reasoning.
            if gamma == 2.0:
                if snm or knl:
                    # The combinations with no honest implementation. The
                    # fast route's whole saving at gamma = 2 is that it never
                    # decomposes -- so there is no eigenvalue profile to
                    # divide by its maximum, and no way to tell a structural
                    # null direction from a real one. For snorm, skipping
                    # BOTH normalisations leaves an update scaled like
                    # ||ra||^2, measured 35x too small in spectral norm and
                    # 52x too small in Frobenius against the eigh route it
                    # claims to approximate. train.py refuses both spec
                    # strings, but Muon is also constructed directly
                    # (scripts/reten_wiring.py does it), so the guard has to
                    # live where the invariant does.
                    raise ValueError(
                        f"reten_route='fast' at gamma = 2 skips the "
                        f"decomposition that "
                        f"{'snorm' if snm else 'null=edge'} needs. "
                        f"Use reten_route='eigh'.")
                w = ra.T @ ra
            else:
                ev, V = torch.linalg.eigh(ra.T @ ra)
                rho = ev.clamp_min(0).sqrt()
                rho = rho / rho.max().clamp_min(1e-30)
                w = (V * _profile(rho, gamma, snm, knl)) @ V.T
            out = of @ w.float()
        else:
            # eigh on the SHORT side would be cheaper but is the wrong
            # operator; see the docstring. Eigenvalues of A^T A are rho^2.
            gram = ra.T @ ra
            ev, V = torch.linalg.eigh(gram.double())
            rho = ev.clamp_min(0).sqrt()
            rho = rho / rho.max().clamp_min(1e-30)
            # gamma < 0 inverts the profile, so a direction with no retention
            # would receive unbounded gain. The floor is on rho, in rho's own
            # units, which keeps the clamp interpretable: 1e-2 is well below
            # the 1/sqrt(24) = 0.204 random-walk floor F59 measured, so it
            # binds only on directions that carry no motion at all.
            w = (V * _profile(rho, gamma, snm, knl)) @ V.T
            out = of @ w.float()

        # Renormalise to the BASE OPERATOR'S OWN Frobenius norm, so this arm
        # differs from its base in how a fixed budget is DISTRIBUTED and not in
        # how much of it is spent. Without this the arm is a disguised
        # learning-rate change.
        #
        # It is also, on its own, a CONFOUND, and `snorm` is the other half of
        # the pair. Holding the Frobenius norm while concentrating the profile
        # onto fewer directions raises the SPECTRAL norm -- measured on real
        # momenta at 1.24-1.51x for gamma = +1 and 1.52-10.74x for gamma = -1,
        # with the effective rank falling to 0.9% of Muon's in the worst cell.
        # The spectral norm is the one Muon exists to control, and the per
        # matrix SPREAD of that inflation is what no single learning rate can
        # absorb. So `fro` holds the budget and moves the max step, `snorm`
        # holds the max step and lets the budget fall; neither is clean alone
        # and the pair brackets the answer. Under `snorm` the profile has
        # already been divided by its own maximum, which pins ||w||_2 = 1
        # exactly and for free -- w is symmetric PSD, so its eigenvalues ARE
        # the profile -- and no renormalisation is applied here at all.
        #
        # The first draft renormalised to sqrt(r) instead, on the reasoning
        # that polar's output has every singular value equal to 1. It does not:
        # `ns_quintic` is a FIVE-STEP approximation evaluated in bf16, and
        # scripts/reten_wiring.py measures its output at 0.865*sqrt(r) -- so
        # that draft silently multiplied every retention arm's learning rate by
        # ~1.16 and would have been reported as a shape result. Anchoring to
        # ||o||_F instead also makes gamma = 0 an identity BY CONSTRUCTION
        # rather than by a numerical coincidence, which is what a wiring
        # control needs if it is to test dispatch instead of testing
        # Newton-Schulz's accuracy.
        if not snm:
            out = out * (of.norm() / out.norm().clamp_min(1e-12))
        return out.to(o.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        self._k += 1
        if self._k == 1 and self.whiten is not None:
            # First step only. The hooks have fired at least once by now, so
            # any managed parameter without a captured covariance means the
            # id(weight) keying has missed and `inv_power` will return None
            # forever -- which does not raise, it silently runs plain Muon and
            # reports a flat exponent curve. Checked at p=0 too: white:0 is the
            # wiring control, and a control that cannot fail is not one.
            for grp in self.param_groups:
                if grp['variant'] in ('white', 'wtr'):
                    self.whiten.assert_covers(
                        [q for q in grp['params'] if q.grad is not None],
                        grp['p'], grp['variant'])
                elif grp.get('wp', 0.0):
                    # H125's composed path (`wh:` prefix) reaches whitening
                    # WITHOUT being one of the whitening variants, so it needs
                    # the same guard: `inv_power` returning None here would
                    # silently run the bare champion while the ledger row still
                    # said `wh:...`, i.e. it would measure the champion against
                    # itself and report the difference as a flat curve.
                    self.whiten.assert_covers(
                        [q for q in grp['params'] if q.grad is not None],
                        grp['wp'], grp['variant'])
        if self._k == 1 and self.actstat is not None:
            # Same guard, same reason, one extra failure mode: ActStats needs
            # a BACKWARD hook as well as a forward one, and a module that is
            # called but whose output never reaches the loss fires only the
            # forward. `profiles()` returns None in that case and `_equil`
            # falls back to the collapsed profile silently, i.e. the arm would
            # measure the champion and file it under `act<beta>`.
            for grp in self.param_groups:
                if grp.get('equil_act', False):
                    self.actstat.assert_covers(
                        [q for q in grp['params'] if q.grad is not None])
        for grp in self.param_groups:
            lr, beta, variant = grp['lr'], grp['momentum'], grp['variant']
            # H65's depth pool. Computed HERE, before the loop below advances a
            # single momentum buffer, so every matrix contributes from the same
            # pre-update state. None unless an `xl:` prefix asked for it, and
            # `_equil` skips the whole blend when it is None or lam is 0.
            self._xl = (self._xl_pool(grp, beta)
                        if grp.get('xl_lam', 0.0) else None)
            pending = {}                      # shape -> ([params], [momenta])
            for p_ in grp['params']:
                if p_.grad is None:
                    continue
                g = p_.grad
                st = self.state[p_]
                if 'buf' not in st:
                    st['buf'] = torch.zeros_like(g)
                    st['k0'] = self._k
                    st['L'] = None
                    st['prev_g'] = None
                    st['eta'] = lr
                buf = st['buf']
                dout, din = p_.shape
                scale = self._scale(grp, dout, din)
                eff_lr = lr

                if variant in ('preorth', 'polaronly'):
                    # Ordering ablation (cf. 2606.03899): orthogonalize the
                    # *gradient* and average afterwards. Muon does the reverse,
                    # and the claim under test is that the averaging is itself
                    # the denoiser, so doing it second wastes it.
                    og = ns_quintic(g, steps=grp['ns_steps']).to(g.dtype)
                    if variant == 'polaronly':
                        o = og
                    else:
                        buf.lerp_(og, 1 - beta)
                        o = og.lerp(buf, beta) if grp['nesterov'] else buf.clone()
                else:
                    buf.lerp_(g, 1 - beta)
                    u = g.lerp(buf, beta) if grp['nesterov'] else buf.clone()
                    if grp['reten_mode'] == 'lagctl':
                        # H35's matched control. The SAME second filter as the
                        # retention arms, at the same timescale, but applied to
                        # polar's INPUT instead of its output. Composing two
                        # EMAs makes a second-order low-pass, and if polar were
                        # linear this control would be indistinguishable from
                        # `retlag`. It is not linear -- that is the mechanism
                        # under test -- so the contrast isolates the ORDER of
                        # the nonlinearity at equal lag, which is the only way
                        # to tell a retention result from a momentum schedule.
                        if 'lc' not in st:
                            st['lc'] = torch.zeros_like(u)
                        st['lc'].lerp_(u, 1 - grp['reten_beta'])
                        u = st['lc'].clone()
                    if (grp.get('wp', 0.0) and self.whiten is not None
                            and variant not in ('white', 'wtr')):
                        # H125: activation whitening as a COMPOSABLE
                        # pre-transform rather than a variant of its own.
                        #
                        # Why this is the one preconditioner family worth
                        # composing with the champion: F56 proves a full-Gram
                        # preconditioner built from M is annihilated by the
                        # polar (L^-1/2 M R^-1/2 = U S^-1 V^T, whose polar is
                        # U V^T again). `Sd` is built from ACTIVATIONS, is not
                        # a function of M, and so survives the polar. It is
                        # also not reachable by the champion's metric, which is
                        # a row/column RMS and therefore diagonal: measured on
                        # a real trajectory (experiments/whiten_headroom.py),
                        # Sigma carries 0.95 of its mass off-diagonal and full
                        # whitening moves the update 2.67x further than the
                        # diagonal part alone.
                        #
                        # Applied to the momentum BEFORE the variant dispatch,
                        # so `equil` forms its metric from the whitened signal
                        # and the two compose instead of competing.
                        minv = self.whiten.inv_power(id(p_), grp['wp'], self._k)
                        if minv is not None:
                            u = (u.float() @ minv).to(u.dtype)
                    if variant in SPECTRAL:
                        # defer: one batched decomposition per distinct shape
                        pending.setdefault(tuple(p_.shape), ([], []))
                        pending[tuple(p_.shape)][0].append(p_)
                        pending[tuple(p_.shape)][1].append(u)
                        continue
                    if variant == 'shrink':
                        # lam set relative to the RMS singular value
                        # ||u||_F/sqrt(r), which tracks the noise-bulk edge
                        # without any extra state. Kept on-device: calling
                        # .item() here forces a sync per parameter per step and
                        # dominates the runtime.
                        r = min(u.shape)
                        lam = grp['lam_scale'] * u.float().norm() / (r ** 0.5)
                        o = polar_shrink(u, lam=lam, steps=grp['ns_steps'])
                        if grp['renorm']:
                            o = o * (r ** 0.5 / o.float().norm().clamp_min(1e-12))
                    elif variant == 'nshrink':
                        # H19: noise-anchored shrinkage through the EXACT SVD
                        # route (optim.py `shaped`). shaped applies
                        # f = S/sqrt(S^2 + lam^2) and renormalises to Frobenius
                        # sqrt(r) -- so at lam=0 it is bit-for-bit U V^T renormed
                        # (the exact polar factor), and C=0 pays exactly what C>0
                        # pays through exactly this code. That is the whole point:
                        # round 00's Gram+ridge route scored 0.81 rel error at
                        # lam=0 vs NS5's 0.25, confounding route with shrinkage.
                        #
                        # lam = C * edge_hat with edge_hat the estimated Bai-Yin
                        # edge of the blend `u` (steepest/noise.py, validated in
                        # results/round-02-edge-estimator.txt). It has units of a
                        # singular value; C is measured in noise-edges. Kept
                        # on-device (no .item()).
                        st['nstep'] = st.get('nstep', 0) + 1
                        if st['nstep'] == 1:
                            # No momentum history yet: buf_new = (1-beta)*g, so
                            # g-buf reads the whole gradient (signal included) as
                            # noise -- a ~20x over-read (edge_estimator.py: 19.55
                            # at step 0). Force exact Muon on each parameter's
                            # first update, where Muon's lr warmup makes the step
                            # smallest anyway.
                            lam = 0.0
                        else:
                            lam = grp['nshrink_c'] * noise_edge(
                                g, buf, beta, target='blend',
                                nesterov=grp['nesterov'])
                        o = shaped(u, 'shrink', lam=lam).to(u.dtype)
                    elif variant == 'nfloor':
                        # Round 03's floored p<0, with the floor supplied by
                        # H19's estimator instead of by hand. Same edge_hat and
                        # same units as nshrink; only its ROLE changes, from the
                        # scale at which the tail is suppressed to the scale
                        # below which it stops being amplified further.
                        #
                        # No step-1 special case, unlike nshrink, and for a
                        # reason that is checked in experiments/floored_tail.py
                        # rather than asserted here: at step 1 the estimator
                        # over-reads by ~20x (edge_estimator.py), and an
                        # over-read FLOOR clamps more of the spectrum, which
                        # moves the operator toward Muon. The error is in the
                        # conservative direction, where for nshrink an over-read
                        # lam meant over-shrinking and had to be suppressed.
                        st['nstep'] = st.get('nstep', 0) + 1
                        floor = grp['nshrink_c'] * noise_edge(
                            g, buf, beta, target='blend',
                            nesterov=grp['nesterov']) if grp['nshrink_c'] else 0.0
                        o = shaped(u, 'floorpow', p=grp['p'],
                                   lam=floor).to(u.dtype)
                    elif variant in ('white', 'wtr'):
                        # families A/B: whiten the momentum by Sd^-p, then
                        # orthogonalise (A) and optionally unwhiten (B). The
                        # covariance is looked up per parameter by id, and minv
                        # is None at p=0, which reduces this to muon exactly.
                        minv = (self.whiten.inv_power(id(p_), grp['p'], self._k)
                                if self.whiten is not None else None)
                        o = self._white(u, grp, minv)
                    elif variant == 'f2x2':
                        o = self._f2x2(u, g, st, grp, scale)
                    elif variant == 'ashape':
                        o = self._ashape(u, g, st, grp)
                    elif variant == 'frame':
                        o = self._frame(u, g, st, grp)
                    elif variant == 'vsplit':
                        o = self._vsplit(u, g, st, grp)
                    elif variant == 'equil':
                        o = self._equil(u, g, st, grp, p_)
                        o = self._agc(o, st, grp)
                    elif variant == 'eqblk':
                        o = self._eqblk(u, g, st, grp)
                    elif variant == 'eqwg':
                        o = self._eqwg(u, g, st, grp, p_)
                    else:
                        # H129 on the plain (non-equilibrated) route, so the
                        # split can be tuned on BOTH arms. Without this, `sp:`
                        # over `muon` was a measured silent null -- bit-identical
                        # to muon -- and the cross-arm comparison would have run
                        # a healthy control against itself.
                        _sk = (getattr(self, '_split_k', None) or {}).get(
                            id(p_), 1)
                        if _sk > 1:
                            o = torch.cat(
                                [self._orth(b, grp) for b
                                 in torch.chunk(u, _sk, dim=0)], dim=0)
                            o = o * self._split_budget(u.shape, _sk)
                        else:
                            o = self._orth(u, grp)

                    if variant == 'tr':
                        # nuclear norm of the momentum, free from the oracle
                        nuc = (u.float() * o.float()).sum().clamp_min(1e-12)
                        if self._k % grp['l_every'] == 0:
                            if st['prev_g'] is not None:
                                dg = (g.float() - st['prev_g'])
                                dpo = ns_quintic(dg, steps=grp['ns_steps']).float()
                                dnuc = (dg * dpo).sum().abs()
                                denom = st['eta'] * scale * grp['l_every']
                                Lhat = (dnuc / max(denom, 1e-12)).item()
                                st['L'] = Lhat if st['L'] is None else (
                                    grp['l_beta'] * st['L']
                                    + (1 - grp['l_beta']) * Lhat)
                            st['prev_g'] = g.float().clone()
                        if st['L'] is not None and st['L'] > 0:
                            # keep the global warmup/decay shape; the Polyak
                            # rule sets only the *relative* per-layer radius
                            sched = lr / max(grp['base_lr'], 1e-12)
                            eff_lr = grp['trust'] * (nuc.item() / st['L']) * sched
                        st['eta'] = eff_lr

                if grp['reten_mode'] in ('shape', 'lag'):
                    o = self._reten(o, st, grp)

                if grp['weight_decay']:
                    p_.mul_(1 - lr * grp['weight_decay'])
                if self.probe_updates:
                    st['upd_fro'] = float(o.float().norm())
                gamma = grp['trust_gamma']
                if gamma:
                    # H43: make the per-layer step size ADAPTIVE.
                    #
                    # Every oracle bound this program has measured is blind to
                    # this quantity, and not by accident: those oracles fit a
                    # preconditioner applied INSIDE the polar, and the polar
                    # normalises away scalars. A per-layer multiplier on the
                    # finished update is invisible to all of them, so the
                    # closure of the preconditioning axis says nothing about it.
                    #
                    # It is also where H5 put Muon's advantage over Adam in the
                    # first place: the effective per-layer step size, derived
                    # and verified as exactly 1/sqrt(fan_in). Muon's own
                    # sqrt(max(1, dout/din)) is that quantity, frozen at
                    # initialisation. This asks whether it should move.
                    #
                    # trust = ||W||_F / ||O||_F is the LARS ratio (1708.03888)
                    # at the granularity LARS actually uses -- one scalar PER
                    # LAYER. R38-N found it harmful per-neuron and inside the
                    # polar, but that arm broke Muon's uniform spectrum, which
                    # H31 showed is load bearing. A per-layer scalar leaves the
                    # spectrum exactly uniform.
                    #
                    # Geometric interpolation, so gamma = 0 is Muon EXACTLY
                    # (x**0 is 1.0 for any finite x) and gamma = 1 is pure
                    # trust. The guard keeps a degenerate layer from producing
                    # an infinite step.
                    tn = float(o.float().norm())
                    if tn > 1e-12:
                        trust = float(p_.float().norm()) / tn
                        scale = scale ** (1 - gamma) * max(trust, 1e-12) ** gamma
                p_.add_(o, alpha=-eff_lr * scale)
                self._n_upd += 1

            for (ps, us) in pending.values():
                os_ = self._orth_batched(us, grp)
                for p_, o in zip(ps, os_):
                    dout, din = p_.shape
                    scale = self._scale(grp, dout, din)
                    if grp['reten_mode'] in ('shape', 'lag'):
                        o = self._reten(o, self.state[p_], grp)
                    if grp['weight_decay']:
                        p_.mul_(1 - lr * grp['weight_decay'])
                    if self.probe_updates:
                        self.state[p_]['upd_fro'] = float(o.float().norm())
                    p_.add_(o.to(p_.dtype), alpha=-lr * scale)
                    self._n_upd += 1
        return loss

    def assert_stepped(self):
        """Raise unless every managed matrix was updated on every step.

        This exists because of a real failure, not a hypothetical one. A guard
        added for `ActStats` accidentally captured the main
        `for grp in self.param_groups:` update loop, so the entire Muon side of
        the optimizer stopped running -- for the CHAMPION as well as for the
        new arm. Training still proceeded on the AdamW side, the loss still
        fell, no exception was raised, and every arm returned the same number
        because every arm was equally disabled. The experiment reported a
        +0.62 regression and three days of mechanism could have been invented
        to explain it.

        The invariant is exact rather than a heuristic. `_n_upd` counts
        applications of the update and `st['k0']` records the step on which a
        matrix first received a gradient, so a run that touched every managed
        matrix on every step it was live satisfies

            _n_upd == sum over managed matrices of (_k - k0 + 1)

        Recording `k0` rather than assuming every matrix is live from step one
        keeps the check exact for arms whose parameters enter late, so it
        cannot raise a false alarm on an arm that is behaving correctly.

        Anything less means some matrix silently sat still, which is the
        signature of a NULL ARM WEARING A CANDIDATE'S NAME -- the failure this
        program guards against everywhere else (`assert_split_fired`,
        `WhitenState.assert_covers`, `ActStats.assert_covers`).
        """
        want = sum(self._k - self.state[p]['k0'] + 1
                   for grp in self.param_groups for p in grp['params']
                   if p in self.state and 'k0' in self.state[p])
        if self._k and want and self._n_upd != want:
            raise RuntimeError(
                f"Muon applied {self._n_upd} updates over {self._k} steps, "
                f"expected {want}. The update loop did not run for every "
                f"matrix on every step, so this arm is a silent null and its "
                f"number is not the operator's.")

    def mean_lr(self):
        v = [self.state[p]['eta'] for grp in self.param_groups
             for p in grp['params'] if 'eta' in self.state.get(p, {})]
        return sum(v) / len(v) if v else float('nan')
