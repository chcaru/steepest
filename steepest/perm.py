"""Permutations of a gain multiset matched on BOTH confounds — H41b's operator.

WHY THIS EXISTS. H41a built three arms that were exact rearrangements of one
gain multiset and argued that, because every *symmetric* functional of the gain
curve is therefore equal across arms, the only free variable was the ORDER.
The first half is true. The conclusion is not, and it cost H41a its result:

    NEITHER LOG-TILT NOR ALIGNMENT IS A SYMMETRIC FUNCTIONAL OF THE MULTISET.

Both depend on how gains are PAIRED with singular values, which is exactly what
a rearrangement varies:

    tilt   t(pi) = sum_i xc_i * log g_pi(i) / Sxx      (slope of log g on log s)
    align  A(pi) = sum_i s_i * g_pi(i)                 (<update, momentum>)

H41a's `lam = 1 / 0 / 2` arms measured out at effective exponents
`+0.238 / +0.060 / -0.200`, so its ladder moved along an axis this program had
already measured (F34's exponent sweep). Order was never isolated. See
docs/research-program.md, H41a.

WHY BOTH, AND NOT JUST TILT. An earlier version of this module held only the
tilt fixed. An independent audit measured the arms it produced and found that
alignment still moved by 10.5% of its own full range -- with the sign REVERSED
relative to H41a's ladder -- which would have left "more inversion won" with a
live alternative explanation and wasted the GPU bracket. Holding one confound
still while a second one drifts is not a control. Both are held here.

WHAT THIS MODULE PROVIDES. A pair of permutations of the SAME multiset that
hold tilt AND alignment fixed while differing sharply in inversion fraction, so
that order is genuinely the only free variable. This is possible because the
rearrangement inequality pins BOTH functionals only at the two EXTREMES of
inversion (concordant maximises each, reversing minimises each); in the
interior they are merely correlated with inversion and with each other.

HOW IT IS MADE CHEAP. Both functionals are LINEAR in the pairing, so a
transposition's effect on each is closed-form. Swapping positions i and j:

    dt(i, j) = -(xc_i - xc_j) * (y_i - y_j) / Sxx        y = log g
    dA(i, j) = -(s_i  - s_j ) * (g_i - g_j)

(For the tilt, swapping two entries of `y` leaves `mean(y)` and `Sxx`
untouched, which is what makes it exact rather than approximate.) The
consequence of all `n^2` candidate swaps is therefore two outer products, and
the best corrective swap is an argmin over their normalised maximum. Combined
with a coarse pass over the symmetric extreme pairs -- whose leverage is
maximal because it scales with BOTH the log-sigma gap and the log-gain gap --
the whole construction stays cheap against a path that already pays for an
exact SVD, and uses no RNG.

WHAT IS STILL NOT MATCHED. Two scalar functionals are held, not the whole
higher-order shape of the gain curve as a function of sigma. A summary that is
neither the global log-log slope nor the alignment sum can still differ between
the arms; the repo's top-of-spectrum local exponent is one such summary. That
is a stated limitation, not a claim.

Deterministic by construction: the arm is a function of the momentum alone.
"""
import torch

# Below this relative singular value the log-log geometry is reading the
# numerical null space rather than the operator. Same constant as optim.py's
# POWER_RATIO_FLOOR, whose comment records that the smallest ratio observed
# across 96 real layer checkpoints is 3.2e-8, so this never binds in practice.
RATIO_FLOOR = 1e-8
# Per-arm tolerances. The quantity that actually matters is the ARM-TO-ARM
# difference -- that is what could explain a win that is not about order -- and
# two arms may each sit a full tolerance from the shared target on opposite
# sides, so the arm-to-arm budget is 2x these:
#
#   tilt   arm-to-arm <= 4e-3    against the 0.438 spread that wrecked H41a
#   align  arm-to-arm <= 1e-2    against a full attainable range of 1.0, and
#                                against the 0.105 the audit measured on the
#                                tilt-only version of this constructor
DEFAULT_TILT_TOL = 2e-3
DEFAULT_ALIGN_TOL = 5e-3


class PairGeometry:
    """Closed-form bookkeeping for the two non-symmetric functionals of a
    sigma-to-gain pairing: the log-log tilt and the alignment sum."""

    def __init__(self, S):
        s = S.double()
        self.s = s.clamp_min(s.max() * RATIO_FLOOR)
        x = torch.log(self.s)
        self.xc = x - x.mean()
        self.Sxx = float((self.xc * self.xc).sum())

    def _y(self, gv):
        g = gv.double().abs()
        return torch.log(g.clamp_min(g.max() * RATIO_FLOOR))

    # -- tilt ---------------------------------------------------------------

    def tilt(self, gv):
        """The least-squares slope of log g on log s.

        Exact for the `power` family by construction: `power:p` sets
        g = (s/smax)^p, so this returns p on the nose. That is what makes the
        number comparable to the exponents the rest of this program argues in,
        and it is what h41b_construct.py calibrates against.
        """
        y = self._y(gv)
        return float((self.xc * (y - y.mean())).sum() / self.Sxx)

    def dtilt(self, gv):
        """dt for EVERY transposition (i, j), as a single outer product."""
        y = self._y(gv)
        dxc = self.xc.reshape(-1, 1) - self.xc.reshape(1, -1)
        dy = y.reshape(-1, 1) - y.reshape(1, -1)
        return -(dxc * dy) / self.Sxx

    # -- alignment ----------------------------------------------------------

    def align_range(self, gv):
        """(min, max) of the alignment sum over ALL permutations of `gv`.

        By the rearrangement inequality these are attained exactly at the
        reversing and concordant assignments, so the range is closed-form and
        needs no search.
        """
        g = gv.double().abs()
        ss = self.s.sort(descending=True).values
        gd = g.sort(descending=True).values
        return float((ss * gd.flip(0)).sum()), float((ss * gd).sum())

    def align(self, gv, rng=None):
        """Alignment as a FRACTION of its own attainable range: 0 = reversing,
        1 = concordant.

        Scale-free, so it is comparable across matrices and directly
        interpretable against the cosine-based reporting the rest of the
        program uses -- the cosine is this sum over two fixed norms.
        """
        g = gv.double().abs()
        lo, hi = rng if rng is not None else self.align_range(gv)
        if hi - lo <= 0.0:
            return 0.0
        return (float((self.s * g).sum()) - lo) / (hi - lo)

    def dalign(self, gv, rng=None):
        """Normalised dA for EVERY transposition (i, j), one outer product."""
        g = gv.double().abs()
        lo, hi = rng if rng is not None else self.align_range(gv)
        ds = self.s.reshape(-1, 1) - self.s.reshape(1, -1)
        dg = g.reshape(-1, 1) - g.reshape(1, -1)
        return -(ds * dg) / max(hi - lo, 1e-300)


def inversion_fraction(S, gv):
    """Fraction of strictly-ordered sigma pairs whose gains are NOT concordant.

    0 for the order-preserving assignment, 1 for the order-reversing one. This
    is the quantity H41 is actually about.
    """
    strict = (S.reshape(-1, 1) - S.reshape(1, -1)) > 0
    so = gv.reshape(-1, 1) - gv.reshape(1, -1)
    denom = int(strict.sum())
    if denom == 0:
        return 0.0
    return float(int((strict & (so <= 0)).sum())) / denom


def matched_perm(S, g, tilt_target=None, align_target=None, low=True,
                 tilt_tol=DEFAULT_TILT_TOL, align_tol=DEFAULT_ALIGN_TOL,
                 fine_steps=256, coarse=True):
    """A permutation of `g` matched on tilt AND alignment, biased low or high
    in inversions.

    `S` must be sorted DESCENDING (which is what `torch.linalg.svdvals`
    returns). `g` is the gain multiset in its natural order. Both targets
    default to the values of `g` as given, so the pair brackets the untouched
    operator rather than sitting off to one side of it.

    `low=True` starts from the concordant assignment (zero inversions) and
    `low=False` from the reversing one (all inverted) -- each side approaches
    the shared targets from the extreme where inversion is pinned, which is
    what buys the inversion gap.
    """
    G = PairGeometry(S)
    rng = G.align_range(g)
    if tilt_target is None:
        tilt_target = G.tilt(g)
    if align_target is None:
        align_target = G.align(g, rng)
    cur = g.double().sort(descending=bool(low)).values.clone()
    n = cur.numel()

    def viol(v):
        """Distance to the target in normalised (tilt, alignment) space.

        Euclidean, not `max`, and that choice is load-bearing. Greedy descent
        on `max(rt, ra)` STALLS at the kink where the two violations are equal:
        every single swap that reduces one raises the other, so the search
        halts with both out of band. Measured, that version landed tilt at
        3.6e-2 and alignment at 0.186 -- worse on alignment than holding tilt
        alone. The Euclidean objective has no kink and keeps descending.

        `<= 1` here does NOT imply both constraints are met, so the loops test
        the two tolerances directly instead of trusting this scalar.
        """
        rt = (G.tilt(v) - tilt_target) / tilt_tol
        ra = (G.align(v, rng) - align_target) / align_tol
        return float((rt * rt + ra * ra) ** 0.5)

    def done(v):
        return (abs(G.tilt(v) - tilt_target) <= tilt_tol
                and abs(G.align(v, rng) - align_target) <= align_tol)

    if coarse:
        # Highest-leverage swaps first: the symmetric extreme pairs, whose
        # leverage on both functionals scales with the log-sigma gap AND the
        # log-gain gap. This is a SPEED optimisation and not a correctness
        # requirement: measured with coarse=False the inversion gaps come out
        # at 0.2563/0.4642/0.2579/0.2455 against 0.2581/0.4641/0.2564/0.2456
        # with it, and both bands still land -- it buys about 40% of the
        # construction time and nothing else.
        #
        # It WAS load-bearing under an earlier max-descent version of this
        # search, and the 0.040-inversion-gap collapse that originally
        # motivated it came from RANDOM proposals, which is a different and
        # still-real failure. Recorded here because the opposite was written
        # down first and then measured to be false.
        for k in range(n // 2):
            if done(cur):
                break
            d = viol(cur)
            cand = cur.clone()
            i, j = k, n - 1 - k
            cand[i], cand[j] = cand[j].clone(), cand[i].clone()
            if viol(cand) >= d:
                break                      # overshot; leave it to the fine pass
            cur = cand

    for _ in range(fine_steps):
        if done(cur):
            break
        d = viol(cur)
        # The two functionals have DIFFERENT leverage profiles -- tilt is
        # log-log, so it is moved most by swaps deep in the tail, while
        # alignment is linear, so it is moved most by swaps at the top of the
        # spectrum. That mismatch is exactly what makes a joint solution
        # reachable: there exist swaps that move one while barely touching the
        # other.
        rt = (G.tilt(cur) + G.dtilt(cur) - tilt_target) / tilt_tol
        ra = (G.align(cur, rng) + G.dalign(cur, rng) - align_target) / align_tol
        resid = (rt * rt + ra * ra).sqrt()
        flat = int(torch.argmin(resid))
        i, j = flat // n, flat % n
        if i == j or float(resid[i, j]) >= d:
            break                          # no single swap improves it
        cur[i], cur[j] = cur[j].clone(), cur[i].clone()

    return cur.to(g.dtype)
