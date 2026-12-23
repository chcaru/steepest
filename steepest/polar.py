"""Polar-factor kernels and spectral shaping functions.

P(M) = U V^T for M = U S V^T is the nearest semi-orthogonal matrix to M in
*every* unitarily invariant norm (Fan-Hoffman 1955), and is the linear
minimization oracle of the spectral-norm ball:  argmax_{||X||_2<=1} <M,X>
= P(M), with value ||M||_* .  Muon's update is P(momentum).
"""
import torch

# Keller Jordan's tuned quintic. Deliberately not a contraction to 1: it
# overshoots so the spectrum is pulled into roughly [0.7, 1.3] in few steps.
NS_QUINTIC = (3.4445, -4.7750, 2.0315)


def _thin(G):
    """Return (X, transposed) with X wide, so X @ X.T is the small side.
    Batch-safe: operates on the trailing two dimensions."""
    if G.size(-2) > G.size(-1):
        return G.transpose(-2, -1), True
    return G, False


def ns_quintic(G, steps=5, coeffs=NS_QUINTIC, eps=1e-7, dtype=torch.bfloat16,
               nrm=None, warm=None, wlam=0.0):
    """Baseline Muon orthogonalization (matches the reference implementation).

    `warm`/`wlam` (H116) blend a previous polar factor into the ITERATE before
    the iteration starts. The motivation is the one that has produced every win
    in this program: exploit what changes slowly.

    The Newton-Schulz iteration's cost is set by how far its input's spectrum is
    from 1 -- it needs `k` steps because `M/||M||_F` has singular values spread
    over orders of magnitude. But a previous polar factor `P` has ALL singular
    values exactly 1, and `M` moves slowly (it is a smoothed momentum), so `P`'s
    singular VECTORS are nearly aligned with the current ones. Blending

        X_0 = normalize((1 - lam) * M/||M||_F + lam * P)

    therefore pulls the spectrum toward 1 along the directions that matter, at
    the cost of one add. Fewer steps should then reach the same place -- and the
    polar is ~45% of this model's step, so a step saved here is worth far more
    than anything left on the metric.

    This is warm-starting an iteration whose fixed point moves slowly, which is
    standard numerics; what is not standard is that the object being reused is
    the previous OPTIMIZER STEP's output, which is free and already in memory.

    `wlam = 0` reproduces the original expression exactly.

    `nrm` (H90) overrides the Frobenius norm used to bring `G` into the
    iteration's basin. It exists because this normalisation is NOT a cosmetic
    rescale: F74 measured that the quintic's composed 5-step gain curve is
    LOG-PERIODIC, a deterministic comb in `log(sigma/||G||_F)` with period 2.15
    decades, swinging between 0.68 and 1.13. So the divisor decides WHERE on
    that comb every singular value lands, and a divisor that jitters step to
    step slides the whole spectrum along it, changing each direction's gain for
    reasons that have nothing to do with the gradient.

    Passing a smoothed norm holds the comb still. It cannot be emulated by
    pre-scaling the input, because the iteration is exactly scale-invariant in
    `G` when `nrm` is None -- which is the whole reason the override has to
    exist as an argument.

    `None` reproduces the original expression literally, so every row already in
    the ledger is bit-unchanged.

    `dtype` is bf16 because that is what Muon runs. It is not a free choice:
    at bf16 the iteration loses the singular *directions* at the bottom of an
    ill-conditioned spectrum. That stays hidden while those directions carry
    small gains, and becomes glaring the moment they do not -- which is why an
    exact polar factor cannot be built on top of a bf16 iterate. See
    experiments/polar_ns_check.py.
    """
    assert G.ndim >= 2
    a, b, c = coeffs
    X, transposed = _thin(G.to(dtype))
    _d = X.norm(dim=(-2, -1), keepdim=True) if nrm is None \
        else nrm.to(X.dtype).reshape(*([1] * X.ndim))
    X = X / (_d + eps)
    if wlam and warm is not None:
        # `warm` is stored in G's orientation (it is a previous return value),
        # so it must pass through the same _thin decision or the blend would
        # add a transposed matrix on non-square parameters.
        W, _ = _thin(warm.to(X.dtype))
        if W.shape == X.shape:
            X = X + wlam * W
            X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.transpose(-2, -1) if transposed else X


NS_CUBIC = (1.5, -0.5)


def ns_cubic(G, steps=5, coeffs=NS_CUBIC, eps=1e-7, dtype=torch.bfloat16,
             nrm=None):
    """H107: the DEGREE-3 Newton-Schulz iteration, `X <- aX + bX(X^T X)`.

    Jordan's quintic costs THREE matmuls per step -- `X@X^T`, then `A@A`, then
    `B@X`. The cubic costs TWO, because it has no `A@A` term. So at equal step
    count it is 2/3 the price, and the polar is ~45% of this model's step
    (experiments/equil_cost.py), which makes this the largest cost lever left
    after `ns4` and `mp`.

    The reason to expect it to survive the loss side is F79, this program's
    strongest mechanistic result: every route to a MORE accurate polar factor
    trains worse -- Polar Express k=5 and k=6, `ns8`, and the exact SVD, four
    routes, monotone in accuracy. The quintic's extra degree buys convergence
    speed toward a factor the operator does not want anyway. H95 then found the
    compute-matched optimum sits at 3-4 quintic steps rather than 5, i.e. the
    iteration is already being stopped well short of convergence on purpose.

    If accuracy is genuinely not the objective, the right question is which
    iteration delivers the useful part of the operator per matmul, and nothing
    privileges degree 5 for that.

    `(1.5, -0.5)` is the classical cubic, exact to second order at sigma = 1 and
    convergent on (0, sqrt(3)). Normalisation follows `ns_quintic` exactly,
    including the `nrm` override and the basin guarantee it protects.
    """
    assert G.ndim >= 2
    a, b = coeffs
    X, transposed = _thin(G.to(dtype))
    _d = X.norm(dim=(-2, -1), keepdim=True) if nrm is None \
        else nrm.to(X.dtype).reshape(*([1] * X.ndim))
    X = X / (_d + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        X = a * X + b * (A @ X)
    return X.transpose(-2, -1) if transposed else X


# --- Polar Express (Amsel, Persson, Musco, Gower; arXiv:2505.16932) --------
#
# Jordan's quintic is ONE polynomial applied `steps` times, and F74 measured
# what that costs: it has no fixed point at 1, its iterates land on a period-4
# orbit, and relF to the true polar factor plateaus at the orbit's RMS
# deviation 0.2136. More steps do not buy a better polar factor.
#
# Polar Express solves, at each step, the minimax problem over the CURRENT
# singular-value interval [l, 1] -- so every step gets its own (a, b, c) and
# the interval shrinks toward [1, 1]. Same quintic degree, therefore the same
# two matmuls per step and the same cost as `ns_quintic`; only the schedule
# differs. On this repo's real momenta, in bf16, at equal step count
# (scripts/polar_express_premise.py, exit 0):
#
#   regime      k   Jordan   PolarExpress   cells PE wins
#   STEADY      5   0.1899   0.0965         24/24
#   STEADY      8   0.2135   0.0230         24/24
#   TRANSIENT   5   0.4482   0.2886         12/12
#   TRANSIENT   3   0.3646*  0.5902*         0/24   (*STEADY, PE LOSES)
#   TRANSIENT   4   0.1842*  0.3836*         0/24   (*STEADY, PE LOSES)
#
# The last two rows are why `polar_express` REFUSES k < 5: the schedule is
# generated for a wide interval (l = 1e-3) and front-loads a very aggressive
# first step (+8.24, -23.16, +16.68) that only pays off once the later,
# gentler steps run. Truncating it is not "Polar Express, cheaper" -- it is a
# worse operator than the baseline it is supposed to replace.
#
# THE SCHEDULE IS FROZEN HERE RATHER THAN GENERATED AT IMPORT, and that is a
# deliberate trade. Generating it needs numpy plus an iterated 4x4 minimax
# solve (the authors' `optimal_quintic` / `optimal_composition`), which is the
# wrong thing to run on every `import steepest.polar` and would put a LAPACK
# solve on the path of every training run. The cost of freezing is drift, so
# drift is CHECKED rather than hoped for: scripts/pe_wiring.py re-derives the
# table from the authors' generator -- the transcription in
# scripts/polar_express_premise.py, which is the single place this repo keeps
# their reference implementation -- and fails if it does not match. Do not
# edit these numbers by hand; regenerate them with
#
#     optimal_composition(l=1e-3, num_iters=10, safety_factor_eps=1e-2,
#                         cushion=0.02)
#
# which is the call the premise script makes, and re-run the gate.
POLAR_EXPRESS_COEFFS = (
    (8.237312490495555, -23.157747414558198, 16.680568411445915),
    (4.082441999064836, -2.8930477353325887, 0.5252849256975651),
    (3.9263479922546556, -2.8547468034765293, 0.5318022422894989),
    (3.2982187133085143, -2.424541981026706, 0.48632008358844075),
    (2.297036943455258, -1.636625581259032, 0.40026284559536324),
    (1.8763805351440404, -1.2347896577722248, 0.3589188750166852),
    (1.856442348565999, -1.2132449881017866, 0.3568003487866222),
    (1.8564364381283935, -1.2132392427100747, 0.35680039639780314),
    (1.8564311667976592, -1.2132289078173066, 0.3567953307884767),
    (1.8749954775662068, -1.2499909551542292, 0.3749954775880226),
)

# The interval the frozen table was generated for, kept so the gate can
# regenerate it without the arguments living only in a comment.
PE_SCHEDULE_ARGS = dict(l=1e-3, num_iters=10, safety_factor_eps=1e-2,
                        cushion=0.02)

# Their normalization safety factor. NOT plumbing that could be dropped to
# make this "more like ns_quintic": the schedule above is minimax-optimal on
# [l, 1], so the iterate has to START inside that interval, and 1/1.01 is the
# margin the reference implementation uses to guarantee it after a Frobenius
# normalization. Removing it would run their coefficients outside the interval
# they were solved on, which is a different (and unbounded) operator.
PE_SAFETY = 1.01

# Below this the published schedule is measured WORSE than Jordan's fixed
# quintic on this repo's momenta. See the table above.
PE_MIN_STEPS = 5


def polar_express(G, steps=5, coeffs=POLAR_EXPRESS_COEFFS, eps=1e-7,
                  dtype=torch.bfloat16):
    """Polar Express orthogonalization (arXiv:2505.16932), drop-in for
    `ns_quintic`.

    Deliberately the SAME plumbing as `ns_quintic` -- same `_thin` transpose
    for wide-vs-tall, same cast to `dtype` BEFORE normalizing, same Frobenius
    normalization with the same `eps`, same `X <- a X + (b A + c A A) X` inner
    loop -- so that the only thing that differs between the two operators is
    the coefficient schedule. That is what makes the comparison a controlled
    one; anything else moved here would confound the polynomial with the
    plumbing. The one intentional difference is `PE_SAFETY`, which is part of
    their method rather than of the plumbing (see its comment).

    `steps` beyond the schedule's length repeats the last triple, as the
    reference implementation does -- by then the interval has essentially
    converged and the last triple is the [1, 1] limit (15/8, -10/8, 3/8).

    Raises for `steps < PE_MIN_STEPS`. This is not defensive programming: at
    k = 3 and k = 4 this operator is MEASURED worse than the baseline it
    replaces (0/24 cells won in steady state), so a truncated run would be a
    silently worse arm wearing a better name.
    """
    assert G.ndim >= 2
    if steps < PE_MIN_STEPS:
        raise ValueError(
            f"polar_express: steps={steps} is below PE_MIN_STEPS="
            f"{PE_MIN_STEPS}. The Polar Express schedule is generated for a "
            f"wide interval (l=1e-3) and front-loads an aggressive first step "
            f"({coeffs[0][0]:+.2f}, {coeffs[0][1]:+.2f}, {coeffs[0][2]:+.2f}); "
            f"it needs its later steps to pay off. MEASURED on this repo's "
            f"real momenta in bf16 (scripts/polar_express_premise.py), steady "
            f"state: at k=3 Jordan 0.3646 vs PE 0.5902 and at k=4 Jordan "
            f"0.1842 vs PE 0.3836 -- PE wins 0/24 cells at BOTH. It only wins "
            f"from k=5 (0.1899 vs 0.0965, 24/24). Use ns_quintic below k=5, "
            f"or raise steps.")
    X, transposed = _thin(G.to(dtype))
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * PE_SAFETY + eps)
    for i in range(steps):
        a, b, c = coeffs[min(i, len(coeffs) - 1)]
        A = X @ X.transpose(-2, -1)
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.transpose(-2, -1) if transposed else X


def polar_exact(M):
    """Reference polar factor via SVD, float64."""
    U, _, Vh = torch.linalg.svd(M.double(), full_matrices=False)
    return U @ Vh


def polar_error(X, M):
    """Relative Frobenius distance from X to the true polar factor of M."""
    P = polar_exact(M)
    return ((X.double() - P).norm() / P.norm()).item()


def spectral_norm(X, iters=24, eps=1e-12):
    """Largest singular value by power iteration on the small side.

    torch.linalg.matrix_norm(X, ord=2) runs a full SVD and silently dominated
    runtime at 11-14 ms/call in round 00. This is ~0.1 ms and accurate enough
    for a normalization constant.
    """
    Y, _ = _thin(X.float())            # (.., short, long)
    v = torch.randn(Y.shape[:-2] + (Y.size(-2), 1), device=X.device)
    v = v / v.norm(dim=-2, keepdim=True).clamp_min(eps)
    for _ in range(iters):
        v = Y @ (Y.transpose(-2, -1) @ v)
        v = v / v.norm(dim=-2, keepdim=True).clamp_min(eps)
    s2 = (v.transpose(-2, -1) @ (Y @ (Y.transpose(-2, -1) @ v)))
    return s2.squeeze(-1).squeeze(-1).clamp_min(0).sqrt()


def orth_perturb(P, eps):
    """Rotate a semi-orthogonal factor by a controlled amount, spectrum flat.

    The only knob in this file that does not act through the spectrum, and it
    exists because every other one does. Newton-Schulz is `X <- X p(X^T X)`, so
    every iterate is `U p(S) V^T` and every operator here differs from the exact
    polar factor along the spectral axis alone. H12 needs the other axis varied.

    Re-orthogonalisation goes through `polar_ns` rather than a bare cubic. The
    bare cubic is tempting -- `P + eps N` has singular values near 1, where it
    converges quadratically -- but it **diverges above sqrt(3)**, and `N` is
    normalised in Frobenius so its top singular value exceeds its RMS one by
    `(sqrt(m)+sqrt(n))/sqrt(r)`, about 3.3 at this model's worst shape. MEASURED
    failing: at eps=0.5 on 384x384 the output's smallest singular value came out
    at 0.09 instead of 1, and at eps=0.8 the result was ill-conditioned enough
    to break `linalg.svd` outright. `polar_ns` normalises by the Frobenius norm
    first, which bounds every singular value by 1 and makes the iteration safe
    for any input.

    Using `polar_ns` also makes `rot:0` identical to `gain:1` by construction,
    which is a free consistency check against round 01.

    `eps` is the *nominal* perturbation. The achieved directional error is a
    different number and is calibrated per shape in
    experiments/rot_calibrate.py.
    """
    if eps <= 0.0:
        return P
    N = torch.randn_like(P)
    s = eps * (P.norm(dim=(-2, -1), keepdim=True)
               / N.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
    return polar_ns(P + N * s)


def polar_ns(G, quintic=8, refine=6, eps=1e-7, dtype=torch.float32):
    """Accurate polar factor with no SVD.

    Two stages, because one polynomial cannot do both jobs. Muon's quintic has
    slope 3.44 at the origin, which is what drags the bottom of the spectrum
    (often 1e-5 of ||G||_F or less) up to order 1 in a handful of steps -- but
    it has no fixed point at 1, so it can never finish. The classical cubic
    (3X - X X^T X)/2 does have an attracting fixed point at 1 and converges
    quadratically near it, but from 1e-5 it would need ~25 steps.

    So: quintic to lift, cubic to converge. Run in float32, not bf16 -- at
    bf16 the singular values converge to 1 perfectly and the answer is still
    wrong by ~0.6 relative, because the *directions* at the bottom of the
    spectrum have already been destroyed and the flat gain hands them full
    weight. MEASURED in experiments/polar_ns_check.py.
    """
    X, tr = _thin(ns_quintic(G, steps=quintic, dtype=dtype))
    for _ in range(refine):
        A = X @ X.transpose(-2, -1)
        X = 1.5 * X - 0.5 * (A @ X)
    return X.transpose(-2, -1) if tr else X


def gain_interp_ns(G, alpha, ns_steps=5, quintic=8, refine=6, eps=1e-12,
                   dtype=torch.float32):
    """gain_interp without an SVD.

    Both endpoints share the singular vectors of G, so interpolating the
    *gains* is the same as interpolating the *matrices*:

        U[(1-a) h + a . 1] V^T  =  (1-a) NS5(G)  +  a Polar(G)

    which needs only Newton-Schulz and a converged polar -- no decomposition,
    and no spectral norm. Verified against the SVD path in
    experiments/polar_ns_check.py.

    Both endpoints are computed at `dtype`, not bf16. Mixing precisions across
    the sweep would confound the gain curve with singular-direction fidelity,
    which are separate effects and both large.
    """
    if alpha >= 1.0:
        return polar_ns(G, quintic, refine, dtype=dtype)
    ns = ns_quintic(G, steps=ns_steps, dtype=dtype).float()
    if alpha <= 0.0:
        return ns
    return (1.0 - alpha) * ns + alpha * polar_ns(G, quintic, refine, dtype=dtype)


# ---------------------------------------------------------------------------
# Spectral shaping.
#
# Muon applies f(sigma) = 1 to every singular value. That is the p -> inf
# (spectral) member of a family: the LMO of the Schatten-p ball applies
# f(sigma) = sigma^(q-1) / ||sigma||_q^(q-1) with 1/p + 1/q = 1.
#   p = inf -> f = 1              (Muon / polar)
#   p = 2   -> f = sigma          (normalized SGD, direction of M itself)
# Anything that maps small sigma toward 0 is a *shrinkage* rule and is what
# random-matrix theory prescribes when part of the spectrum is noise.
# ---------------------------------------------------------------------------

def shaped_via_svd(M, f):
    """Exact U diag(f(sigma)) V^T. Reference implementation; O(n^3)."""
    U, S, Vh = torch.linalg.svd(M.float(), full_matrices=False)
    return (U @ torch.diag(f(S)) @ Vh), S


def shape_spectrum(M, f, norm='spec', eps=1e-12, driver=None):
    """U diag(f(S)) V^T with an *explicit* magnitude convention.

    Accepts a single matrix (m, n) or a batch (b, m, n). Batching matters: the
    model has 24 matrices in only 4 distinct shapes, and one batched
    decomposition of six costs a fraction of six separate ones (MEASURED:
    129 ms/step batched with the gesvda driver vs 306 ms/step in a loop).

    The magnitude convention matters more than it looks. Changing the shape of
    the gain curve changes the update's magnitude as a side effect, so an arm
    that "only changes the shape" is silently also changing the step size
    unless something is held fixed. See AGENTS.md: Frobenius matching after a
    shape change inflates the spectral norm by up to sqrt(r).

      'spec'  spectral norm exactly 1 -- Muon's intended semantics, and the
              right control for a gain-curve sweep.
      'fro'   Frobenius norm sqrt(r). Equal energy; a confound when the shape
              varies, kept only to reproduce round-00 arms.
      'none'  whatever f produces.
    """
    X = M.float()
    tr = X.size(-2) < X.size(-1)
    if tr:                      # the batched drivers want tall-skinny
        X = X.transpose(-2, -1)
    U, S, Vh = torch.linalg.svd(X, full_matrices=False, driver=driver)
    g = f(S)
    if norm == 'spec':
        g = g / g.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    elif norm == 'fro':
        g = g * (S.size(-1) ** 0.5
                 / g.norm(dim=-1, keepdim=True).clamp_min(eps))
    elif norm != 'none':
        raise ValueError(norm)
    out = (U * g.unsqueeze(-2)) @ Vh
    return out.transpose(-2, -1) if tr else out


# --- the gain curve Newton-Schulz actually applies -------------------------
#
# ns_quintic is exactly right-multiplication by a polynomial in X^T X, so its
# action on the spectrum is a scalar map applied elementwise. Reproducing that
# map through the SVD path gives the *same operator* by construction, which is
# what makes a gain-curve ablation clean: any difference between the SVD arm
# and Muon is precision, not shape.

def ns_gain_curve(S, fro, steps=5, coeffs=NS_QUINTIC, eps=1e-7):
    """The map ns_quintic applies to each singular value.

    Note the normalization is by the *Frobenius* norm, as in the reference
    implementation -- not the spectral norm -- so the input spectrum starts
    well inside [0, 1] and the quintic's overshoot is what pulls it back up.
    """
    a, b, c = coeffs
    s = S / (fro + eps)
    for _ in range(steps):
        s2 = s * s
        s = s * (a + s2 * (b + c * s2))
    return s


def gain_ns_raw(fro, steps=5, coeffs=NS_QUINTIC):
    """Muon's own curve, unnormalized. With norm='none' this reproduces
    ns_quintic in float32, and is the bridge arm tying the SVD sweep to the
    reference implementation."""
    return lambda S: ns_gain_curve(S, fro, steps, coeffs)


def gain_interp(alpha, fro, steps=5, coeffs=NS_QUINTIC, eps=1e-12):
    """Interpolate from the curve Muon applies to the exact polar factor.

    alpha = 0 -> Muon's own curve, unrescaled: this arm *is* Muon (in float32)
    alpha = 1 -> f(sigma) = 1, the true polar factor

    Deliberately no rescaling of the endpoints. Normalizing Muon's curve to
    peak 1 would need ||NS5(G)||_2, and after Newton-Schulz the top of the
    spectrum is nearly degenerate, so power iteration converges at (s2/s1)^k
    with s2/s1 ~ 0.99 and is MEASURED at ~2e-2 relative error -- worse than
    the effect being studied. Leaving the endpoints alone costs a ~20% spread
    in update magnitude across the sweep, which the per-arm learning-rate
    search absorbs, and buys exactness plus two endpoints that are the actual
    operators of interest rather than rescaled cousins of them.
    """
    def f(S):
        g = ns_gain_curve(S, fro, steps, coeffs)
        return (1.0 - alpha) * g + alpha * torch.ones_like(S)
    return f


def gain_band(frac, invert=False):
    """Hard rank-band mask: keep the top `frac` of singular directions at gain
    1, zero the rest (or the complement, if inverted).

    This is the tail ablation the round-00 shrinkage arms were not. The soft
    filter sigma/sqrt(sigma^2+lam^2) attenuates *every* direction, so it
    confounds "remove the tail" with "shrink everything"; a mask does not.
    """
    def f(S):
        r = S.size(-1)
        k = min(r, max(1, int(round(frac * r))))
        g = torch.zeros_like(S)
        if invert:
            g[..., k:] = 1.0
            if k >= r:                      # keep the arm well defined
                g[..., -1] = 1.0
        else:
            g[..., :k] = 1.0
        return g
    return f


# --- controls for the ripple ----------------------------------------------
#
# The quintic has no attracting fixed point at 1. Its iterates land on a
# 4-cycle {0.68191932, 1.13426764, 0.75291621, 1.04690703}, and which branch a
# singular value reaches depends on how many iterations it took to get there --
# that is, on log(sigma). So Muon's gain curve is not "slightly
# under-converged", it is log-periodic: a structured +/-20% modulation across
# the spectrum. F74 measures the consequence: relF to the true polar factor
# oscillates about the orbit's RMS deviation from 1 (0.2135730466), so running
# the iteration longer does not buy a better polar factor.
#
# NOTE: this said "2-cycle near {0.68, 1.13}" until 2026-08-13. That is the
# error H7 records as corrected on 2026-08-09 -- a 4-cycle alternates low,
# high, low, high and looks like a 2-cycle unless you check that the two lows
# (0.6819, 0.7529) and the two highs (1.1343, 1.0469) are distinct.
#
# Whether that modulation does any work needs two controls that hold different
# things fixed:
#
#   gain_shuffle  the exact same multiset of gains, randomly reassigned.
#                 Kills the sigma <-> gain correspondence, keeps everything
#                 else -- including the mean shrinkage, which is substantial
#                 (after spectral normalization Muon's mean gain is ~0.77).
#   gain_jitter   random gains of matched amplitude around a flat curve.
#                 Kills both the correspondence and the specific distribution.
#
# flat < {shuffle, jitter} ~= muon  =>  the ripple works as spectral dropout
#                                       and its shape is irrelevant
# flat < {shuffle, jitter} <  muon  =>  the log-periodic structure itself does
#                                       the work
# flat >= everything                =>  the ripple is simply an error, and the
#                                       right move is a better polar iteration

def gain_shuffle(fro, steps=5, coeffs=NS_QUINTIC, eps=1e-12):
    """Muon's own gains, randomly permuted across the singular values."""
    def f(S):
        g = ns_gain_curve(S, fro, steps, coeffs)
        idx = torch.argsort(torch.rand_like(g), dim=-1)
        return torch.gather(g, -1, idx)
    return f


def gain_jitter(amp, eps=1e-12):
    """Flat gains times uniform multiplicative noise in [1-amp, 1+amp].

    At amp = 0.25 this lands on roughly the same post-normalization range and
    mean as Muon's ripple, which is what makes it a fair structureless control
    rather than merely a noisy arm.
    """
    def f(S):
        u = torch.rand_like(S) * 2.0 - 1.0
        return 1.0 + amp * u
    return f


def shrink_soft(S, lam):
    """f(sigma) = sigma / sqrt(sigma^2 + lam^2). Smoothly interpolates
    between normalized-SGD behaviour (sigma << lam) and Muon (sigma >> lam)."""
    return S / torch.sqrt(S * S + lam * lam)


def shrink_hard(S, lam):
    return (S > lam).to(S.dtype)


def schatten_p(S, p):
    """LMO of the Schatten-p ball."""
    if p == float("inf"):
        return torch.ones_like(S)
    q = p / (p - 1.0)
    w = S.pow(q - 1.0)
    return w / (w.norm() + 1e-12) * (S.numel() ** 0.5)
