"""Per-layer sufficient statistics for the gradient's rank-1 second moment.

WHY THIS EXISTS
---------------
H91 established that the equilibration metric's operative cost is the rms
step-to-step jitter of `log d`, that the cost is quadratic-like in it, and that
the optimum is interior near 0.0045. H136's probe measured the champion at
0.00443 -- it sits on that optimum, and `beta2 = 0.98` is not a free window
choice but whatever value puts this estimator's shake at the optimum.

That reframes the whole metric family. `beta2` is a COMPENSATOR, and the real
resource is the estimator's VARIANCE: a lower-variance estimator of the same
profile reaches the same stillness at a SHORTER window, i.e. it is equally
still and strictly fresher. Freshness is known to be worth a lot here (R38-L:
averaging the metric cost +0.0034, and H135's slower first moment cost
+0.00255 at n=4, t=+4.84, purely for lag).

Every metric this program has run estimates the row and column profiles from
the COLLAPSED gradient or momentum matrix, which averages only `din` or `dout`
entries per profile entry. But for a linear layer those profiles have a closed
form in quantities that are measured over `batch x time` samples instead.

THE STRUCTURE THE PROGRAM DERIVED BUT NEVER USED AS AN ESTIMATOR
----------------------------------------------------------------
For `y = W x` the weight gradient is a sum of rank-1 outer products over the
token axis, `G = sum_b delta_b x_b^T`, so

    E[G_ij^2] = sum_b sum_b' E[delta_bi x_bj delta_b'i x_b'j]
              ~ sum_b E[delta_bi^2] E[x_bj^2]                 (cross terms vanish
              = BT * a_i * b_j                                 across samples)

with `a_i = mean_b delta_bi^2` and `b_j = mean_b x_bj^2`. **The gradient's
noise second moment is EXACTLY rank-1 in expectation**, which is why H27 found
the frame gain rides on the rank-1 part of `v` and why H125 could observe that
the champion's column metric "already approximates diag(Sigma)^(1/2)".

And it is essentially all of what the metric sees. The H134 probe measured the
per-row SNR at rho ~ 8e-4, so `vg` is 99.9% noise profile, and with the
Nesterov variance gain k = 0.0304 the champion's own buffer
`vm = (rho + k) sigma^2` is **97.4% noise profile** as well. The metric the
champion actually applies is, to within 3%, this rank-1 noise profile.

THE VARIANCE ARGUMENT
---------------------
Estimating the profile from the collapsed matrix averages `din` (for a row) or
`dout` (for a column) squared entries. Estimating it from the sufficient
statistics averages `B*T = 12,288`. Relative sd of a mean of squares falls as
`sqrt(2/N)`:

    row profile  from G: sqrt(2/384)   = 0.072  ->  from delta: 0.0128   5.6x
    col profile  from G: sqrt(2/1152)  = 0.042  ->  from x:     0.0128   3.3x

An EMA's jitter is proportional to the per-observation sd times
`sqrt((1-beta)/(1+beta))`, so a 5x quieter observation buys ~25x in `(1-beta)`
at fixed jitter -- a metric that responds in a couple of steps rather than in
fifty, at the champion's own stillness. That is the trade this class exists to
make available, and it is the first change in the program that attacks the
jitter constraint by lowering the NUMERATOR rather than by moving along the
window/stillness curve.

WHAT THIS IS NOT
----------------
It is not whitening. `WhitenState` estimates the full `(in, in)` covariance and
applies `Sigma^-p` as a matrix; F56 leaves that family standing but H125 found
it a SUBSTITUTE for the champion's diagonal rather than an addition, and H127
showed its content is real but not additive. This class computes only the two
DIAGONAL profiles, does no eigendecomposition, allocates `din + dout` floats
per layer instead of `din^2`, and feeds the existing equilibration metric
rather than replacing it. The claim here is about the ESTIMATOR's variance, not
about a new preconditioner.

Keyed by `id(weight)` for the same reason `WhitenState` is, and carrying the
same `assert_covers` guard: a state that silently fails to cover its parameters
degrades to plain champion with no error at all, which is the worst result this
project can produce.
"""

import torch
import torch.nn as nn


class ActStats:
    """Online EMAs of `mean_tokens(x^2)` and `mean_tokens(delta^2)` per layer.

    `beta` is deliberately a required argument with no default. The entire
    point of the class is that its estimator is quiet enough to run at a much
    shorter window than the champion's `beta2 = 0.98`, so inheriting that
    constant would throw away the effect being tested.
    """

    def __init__(self, model, params, beta):
        if not (0.0 <= beta < 1.0):
            raise ValueError(
                f"ActStats beta={beta!r} must lie in [0, 1). beta=0 is the "
                f"fully-fresh single-batch estimate (a legitimate extreme "
                f"here, unlike for the collapsed-matrix estimators, because "
                f"one batch already averages B*T samples); beta>=1 never "
                f"updates.")
        self.beta = float(beta)
        self.enabled = True

        managed = {id(p) for p in params}
        self._keys = []
        self._name = {}
        self._shape = {}                # key -> (out, in)
        self._a = {}                    # key -> (out,)  mean_b delta^2
        self._b = {}                    # key -> (in,)   mean_b x^2
        self._handles = []

        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and id(mod.weight) in managed:
                key = id(mod.weight)
                self._keys.append(key)
                self._name[key] = name
                self._shape[key] = tuple(mod.weight.shape)
                self._handles.append(
                    mod.register_forward_pre_hook(self._fwd_hook(key)))
                self._handles.append(
                    mod.register_full_backward_hook(self._bwd_hook(key)))

    # -- capture ------------------------------------------------------------

    def _fwd_hook(self, key):
        def hook(module, inp):
            self._cap_x(key, module, inp[0])
        return hook

    def _bwd_hook(self, key):
        def hook(module, grad_input, grad_output):
            self._cap_d(key, module, grad_output[0])
        return hook

    @torch.no_grad()
    def _cap_x(self, key, module, x):
        # `module.training` is load-bearing, not defensive padding: evaluation
        # runs 40+ forward batches from a DIFFERENT sampler under model.eval(),
        # and letting them into the EMA silently biases the metric toward the
        # validation distribution. WhitenState carries the same guard for the
        # same reason.
        if not (self.enabled and module.training):
            return
        # float32 because the forward runs under bf16 autocast and this feeds a
        # negative power; bf16 has ~3 decimal digits and the profile spans
        # orders of magnitude across features.
        x = x.reshape(-1, x.shape[-1]).float()
        assert x.shape[-1] == self._shape[key][1], (
            f"input dim {x.shape[-1]} != in_features {self._shape[key][1]} "
            f"for {self._name[key]}: the column profile would be built on the "
            f"wrong axis")
        self._acc('_b', key, x.pow(2).mean(0))

    @torch.no_grad()
    def _cap_d(self, key, module, go):
        if not (self.enabled and module.training):
            return
        go = go.reshape(-1, go.shape[-1]).float()
        assert go.shape[-1] == self._shape[key][0], (
            f"grad_output dim {go.shape[-1]} != out_features "
            f"{self._shape[key][0]} for {self._name[key]}: the row profile "
            f"would be built on the wrong axis")
        self._acc('_a', key, go.pow(2).mean(0))

    def _acc(self, which, key, obs):
        d = getattr(self, which)
        cur = d.get(key)
        if cur is None:
            # Seed with the first observation, never with zeros: a zero-seeded
            # EMA needs bias correction, and the consumer divides by these, so
            # an unconverged near-zero profile is an unbounded step rather than
            # a slightly-wrong one.
            d[key] = obs.clone()
        else:
            cur.lerp_(obs, 1.0 - self.beta)

    # -- read ---------------------------------------------------------------

    def profiles(self, key):
        """`(a, b)` for this weight id, or None if either side is missing.

        Returning None rather than raising lets the optimizer fall back on the
        first step, before any backward has run, without a special case at the
        call site -- but `assert_covers` guarantees that after step 1 a None is
        impossible, so the fallback cannot silently become the operating path.
        """
        a, b = self._a.get(key), self._b.get(key)
        return None if (a is None or b is None) else (a, b)

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    # -- the anti-silent-no-op guard ----------------------------------------

    def assert_covers(self, params):
        """Fail fast unless every managed matrix has BOTH profiles captured.

        Keyed on `id(weight)`, so anything that replaces a weight tensor object
        after construction -- `.to()`, `load_state_dict(assign=True)`, a
        re-init -- leaves the hooks pointing at dead ids and the arm degrades
        to the plain champion while still reporting itself as `act<beta>`.
        Missing the BACKWARD side specifically is the likelier failure: a
        module that is called but whose output does not reach the loss (or a
        fused/functional call path that bypasses nn.Linear) still fires the
        forward hook, so a one-sided check would pass on exactly the case this
        is meant to catch.
        """
        missing = []
        for p in params:
            if p.ndim != 2:
                continue
            k = id(p)
            if k not in self._a or k not in self._b:
                which = ('neither' if k not in self._a and k not in self._b
                         else ('row/backward' if k not in self._a
                               else 'col/forward'))
                missing.append(f"{tuple(p.shape)} missing {which}")
        if missing:
            raise RuntimeError(
                "ActStats is not wired to the parameters it is stepping: "
                + "; ".join(missing[:6])
                + f" ({len(missing)} of {sum(1 for p in params if p.ndim == 2)}"
                  " matrices). The metric would silently fall back to the "
                  "collapsed-matrix profile and the arm would report a "
                  "champion result under an act<beta> spec. ActStats keys on "
                  "id(weight) and hooks nn.Linear only, so a .to() after "
                  "construction, a non-Linear matmul path, or a module whose "
                  "output never reaches the loss all produce this.")
