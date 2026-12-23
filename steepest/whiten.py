"""Per-layer input-covariance estimation for the whitened-polar families.

The families under study (research-program.md H16, round 03) precondition
Muon's update by a power of the layer's input second moment before
orthogonalising:

    A(p) = polar(M Sd^-p)           A(0) = Muon,  A(1) = Newton-Muon
    B(q) = polar(M Sd^-q) Sd^-q     B(0) = Muon,  B(1/2) = H16

`Sd` is the damped, trace-normalised input covariance `Sigma = E[x x^T]` for the
layer, estimated online from the activations that flow into each managed
`nn.Linear`. This module owns that estimate and serves the cached `Sd^-p`.

Why this affords what H10 could not (research-program.md): H10 cached a function
of the *momentum*, which turns over in ~1/(1-beta) = 20 steps, so a periodic
refresh never amortised. Activation covariance is a property of the data and the
current weights; it drifts on the timescale of the run, so the same refresh cost
is spread over hundreds of steps instead of tens. That is the whole reason the
`refresh` knob exists.
"""
import time

import torch
import torch.nn as nn


def apply_family(M, minv, variant, polar_fn):
    """One whitened-polar update, shared by the optimizer and the CPU check.

        'white' (family A):  polar(M @ minv)
        'wtr'   (family B):  polar(M @ minv) @ minv

    `minv` is the cached `Sd^-p` for this parameter, or None when the exponent
    is 0 -- at p=0, Sd^-0 = I and the update is exactly `polar(M)`. `polar_fn`
    is injected so the deployed path can use Muon's bf16 quintic while the check
    can use an exact SVD polar, both exercising the *same* algebra. Keeping the
    definition in one place is what lets the check certify the operator the
    optimizer actually runs, rather than a re-implementation that can drift.
    """
    if minv is None:
        return polar_fn(M)
    D = polar_fn(M @ minv)
    if variant == 'wtr':
        D = D @ minv
    return D


def trace_normalise(Sigma):
    """Scale a covariance so mean(diag) == 1, symmetrising first.

    Batch-safe on the trailing two dims. Doing this *before* damping is what
    makes `lam` mean the same thing in every layer and at every point in
    training: without it a fixed `lam` would be a different fraction of the
    covariance depending on the activation scale, which drifts as the weights
    move.
    """
    Sigma = 0.5 * (Sigma + Sigma.transpose(-2, -1))
    md = Sigma.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-12)
    return Sigma / md.unsqueeze(-1).unsqueeze(-1)


def damp(Sigma_hat, lam):
    """`Sd = (1 - lam) * Sigma_hat + lam * I`, for a trace-normalised input.

    `Sd^-p` amplifies the input directions the data rarely visits, which is
    exactly where the covariance estimate is worst, so an undamped inverse would
    hand full weight to noise. After this, lambda_min(Sd) >= lam and cond(Sd) is
    bounded regardless of how ill-conditioned the raw covariance was. `lam` is a
    real hyperparameter (research-program.md's "the floor is not an
    implementation detail"), not a fudge factor.
    """
    d = Sigma_hat.shape[-1]
    eye = torch.eye(d, dtype=Sigma_hat.dtype, device=Sigma_hat.device)
    return (1.0 - lam) * Sigma_hat + lam * eye


def inv_power_of(Sd, p, eig_floor=1e-12):
    """`Sd^-p` for symmetric positive-definite `Sd` (single or batched).

    Via `torch.linalg.eigh` on the symmetrised matrix in float32: Sd is
    well-conditioned after damping (cond <= ~1/lam), so f32 is stable here, and
    the deployed path is f32 throughout -- an accuracy argument that needed f64
    would price a row the sweep never runs. Eigenvalues are floored before
    inversion as a numerical backstop; damping already guarantees a much larger
    floor (lam).
    """
    Sd = 0.5 * (Sd + Sd.transpose(-2, -1)).float()
    w, Q = torch.linalg.eigh(Sd)
    w = w.clamp_min(eig_floor)
    invp = (Q * w.pow(-p).unsqueeze(-2)) @ Q.transpose(-2, -1)
    return 0.5 * (invp + invp.transpose(-2, -1))


class WhitenState:
    """Online per-layer input covariance, plus a cached `Sd^-p` with periodic
    refresh.

    Keyed by `id(weight)` so the optimizer can look up the right `Sigma` for
    each parameter it steps -- the managed params ARE these modules' weights, so
    `id(p_) == id(module.weight)`. That identity is a *runtime* assumption, not
    an invariant: anything that replaces a weight tensor object after this state
    is built (`model.to(...)`, `load_state_dict(assign=True)`, a re-init, a
    reparametrisation) leaves the hooks keyed to dead ids, `inv_power` returns
    None for every parameter, and the arm degrades to plain Muon with no error
    at all. `assert_covers` is the guard that turns that silent no-op into a
    crash; the optimizer calls it on the first step.

    `Sigma` is the covariance of the layer *input*, hence `(in, in)`. For a
    PyTorch `nn.Linear(in, out)` the weight is stored `(out, in)`, so
    `in = weight.shape[1]`: 384x384 for qkv/proj/up and 1024x1024 for down.
    Getting this transposed is the single most likely bug in the whole family,
    so the capture path asserts the orientation on every batch.
    """

    def __init__(self, model, params, beta_sigma=0.95, lam=0.01, refresh=32,
                 eig_floor=1e-12, rand_basis=False):
        """`params` is the optimizer's matrix list (model.param_groups()[0]);
        hooks are attached only to the Linear modules whose weight is in it, so
        emb and head -- which Muon does not manage -- are never captured.

        `rand_basis` is H127's registered control, not an operating mode. It
        keeps the measured covariance's EIGENVALUES and replaces its
        EIGENVECTORS with a fixed random orthogonal basis, drawn once per layer.
        The result has the identical spectrum, identical conditioning, identical
        damping behaviour and identical cost as the real thing, and carries zero
        curvature information about the data.

        It exists because H125 found that full activation whitening and the
        champion's diagonal metric are substitutes despite being geometrically
        near-disjoint, which admits two readings: either both carry the same
        curvature content, or the content is not what either is being paid for
        and a still spectrum-reshaping map is. This control separates them. If
        the random basis reproduces whitening's gain over Muon, the mechanism is
        the reshaping; if it does not, the content is real.
        """
        # `lam` must sit strictly inside (0, 1). Both ends are silent failure
        # modes, not merely bad values:
        #   lam <= 0  removes the damping floor entirely, so lambda_min(Sd) is
        #             whatever the raw covariance happens to have and Sd^-p is
        #             bounded only by `eig_floor` = 1e-12 -- an update up to
        #             1e12 x Muon's on a near-singular direction, which is a
        #             divergence, not a data point.
        #   lam >= 1  gives Sd = I exactly, so Sd^-p = I and the arm is Muon
        #             with an extra matmul while still reporting itself as
        #             white:p / wtr:q. A silent no-op arm is the worst result
        #             this project can produce (AGENTS.md: subspace_sin).
        # Fail fast instead. The default 0.01 is unaffected.
        if not (0.0 < lam < 1.0):
            raise ValueError(
                f"whitening damping lam={lam!r} must be in (0, 1). lam<=0 "
                f"removes the damping floor (Sd^-p unbounded on a "
                f"near-singular covariance); lam>=1 makes Sd = I, which turns "
                f"the arm into Muon silently. Default is 0.01.")
        self.beta_sigma = beta_sigma
        self.rand_basis = rand_basis
        self._qrand = {}                # dim -> fixed random orthogonal basis
        self.lam = lam
        self.refresh = refresh
        self.eig_floor = eig_floor
        self.enabled = True

        managed = {id(p) for p in params}
        self._keys = []                 # weight ids, capture order
        self._name = {}                 # key -> qualified module name
        self._shape = {}                # key -> weight shape (out, in)
        self._in = {}                   # key -> in_features
        self._cov = {}                  # key -> (in, in) EMA covariance
        self._by_dim = {}               # in_features -> [keys]  (batched eigh)
        self._handles = []

        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and id(mod.weight) in managed:
                key = id(mod.weight)
                din = mod.weight.shape[1]
                self._keys.append(key)
                self._name[key] = name
                self._shape[key] = tuple(mod.weight.shape)
                self._in[key] = din
                self._by_dim.setdefault(din, []).append(key)
                self._handles.append(
                    mod.register_forward_pre_hook(self._make_hook(key)))

        # cached inverse powers and the refresh bookkeeping
        self._invp = {}                 # key -> Sd^-p
        self._invp_step = None          # step at which the cache was built
        self._invp_p = None             # exponent the cache was built for
        self._last_refresh_ms = 0.0

    # -- capture ------------------------------------------------------------

    def _make_hook(self, key):
        def hook(module, inp):
            self._capture(key, module, inp[0])
        return hook

    @torch.no_grad()
    def _capture(self, key, module, x):
        # Two guards, both load-bearing. `enabled` is the explicit switch the
        # harness can flip; `module.training` keeps the estimate off the eval
        # passes, which run 40+ forward batches from a DIFFERENT sampler under
        # model.eval() and would silently bias Sigma toward the val
        # distribution. This is a real correctness trap, not defensive padding.
        if not (self.enabled and module.training):
            return
        # x is (batch, seq, in) here; flatten the token axes. float32 because
        # the forward runs under bf16 autocast, and Sd^-p amplifies exactly the
        # low-variance directions where a bf16 gram is least trustworthy.
        x = x.reshape(-1, x.shape[-1]).float()
        assert x.shape[-1] == self._in[key], (
            f"input dim {x.shape[-1]} != in_features {self._in[key]} for "
            f"{self._name[key]}: Sigma would be built on the wrong axis")
        gram = (x.t() @ x) / x.shape[0]
        cur = self._cov.get(key)
        if cur is None:
            # seed the EMA with the first observation rather than with zeros or
            # an identity, so the estimate is unbiased from step 1
            self._cov[key] = gram
        else:
            cur.lerp_(gram, 1.0 - self.beta_sigma)

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def remove(self):
        """Drop the forward hooks. Not needed by the sweep (models are thrown
        away per run) but keeps the state safe to construct in a check."""
        for h in self._handles:
            h.remove()
        self._handles = []

    # -- the anti-silent-no-op guard ----------------------------------------

    def assert_covers(self, params, p=None, variant=None):
        """Fail fast unless every parameter about to be whitened has a captured
        covariance keyed to it. Called once, on the first optimizer step.

        This exists because the failure it catches is invisible. `_cov` and the
        hooks are keyed by `id(weight)`; if a weight tensor object is replaced
        after construction, or a hook never fires, `inv_power` returns None,
        `apply_family` takes the `minv is None` branch, and `white:0.5` runs as
        plain Muon -- same loss curve, same ledger row, no exception. A whole
        sweep would measure the difference between Muon and Muon and report it
        as a flat exponent curve, which is *also* this study's stated falsifier.
        A silent null-result generator is the worst thing this repo can build
        (AGENTS.md: `subspace_sin` reported 18/24 for a full round), so this
        raises rather than warns.

        By the first `step()` the forward hooks have fired at least once for
        every managed layer, so anything missing here is a wiring fault. Shapes
        are re-checked too: `id()` is reused after garbage collection, so a
        matching key with a mismatched shape is a stale hit, not a hit.
        """
        unhooked, uncaptured, mismatched = [], [], []
        for i, q in enumerate(params):
            k = id(q)
            if k not in self._name:
                unhooked.append(f'#{i} {tuple(q.shape)}')
            elif tuple(q.shape) != self._shape[k]:
                mismatched.append(f'{self._name[k]} {self._shape[k]} vs '
                                  f'{tuple(q.shape)}')
            elif k not in self._cov:
                uncaptured.append(self._name[k])
        if not (unhooked or uncaptured or mismatched):
            return
        what = f"variant={variant} p={p}" if variant else f"p={p}"
        raise RuntimeError(
            f"whitening is not wired to the parameters it is stepping "
            f"({what}): {len(self._cov)}/{len(self._keys)} layers captured, "
            f"enabled={self.enabled}. "
            f"no hook for {len(unhooked)} param(s) {unhooked[:4]}; "
            f"no covariance for {len(uncaptured)} layer(s) {uncaptured[:4]}; "
            f"shape mismatch on {len(mismatched)} {mismatched[:4]}. "
            f"WhitenState keys on id(weight), so a .to(), a "
            f"load_state_dict(assign=True) or a re-init AFTER the state was "
            f"built replaces the tensor objects and every lookup misses. "
            f"Left alone this does not raise -- it degrades to plain Muon and "
            f"reports a flat exponent curve, which is exactly the result this "
            f"study would otherwise believe. Build WhitenState after the model "
            f"is on its final device, or rebuild it.")

    # -- damped, trace-normalised covariance --------------------------------

    def sigma_hat(self, key):
        """Trace-normalised covariance for one layer (mean(diag) == 1)."""
        return trace_normalise(self._cov[key])

    def damped_cov(self, key):
        """`Sd = (1 - lam) * Sigma_hat + lam * I` for one layer."""
        return damp(self.sigma_hat(key), self.lam)

    # -- cached inverse power -----------------------------------------------

    def inv_power(self, key, p, step):
        """Cached `Sd^-p` for this parameter at the given training step.

        Returns None when p == 0. That is not an optimisation: `Sd^-0 = I`, so
        the caller must reduce to the bare `polar(M)` path, and returning None
        forces it to rather than silently multiplying by an identity that a
        TF32 matmul would not preserve bit-for-bit.
        """
        if abs(p) < 1e-12:
            return None
        self._maybe_refresh(p, step)
        return self._invp.get(key)

    def _maybe_refresh(self, p, step):
        # The covariance drifts slowly, so recomputing Sd^-p every step is
        # wasted work; refresh on a fixed cadence instead. First call always
        # builds the cache.
        stale = (self._invp_step is None
                 or self._invp_p != p
                 or step - self._invp_step >= self.refresh)
        if not stale:
            return
        self._recompute(p)
        self._invp_step = step
        self._invp_p = p

    def _randomise_basis(self, Sd, dim):
        """H127's control: keep `Sd`'s eigenvalues, randomise its eigenvectors.

        The basis is drawn ONCE per input dimension and reused at every refresh,
        so the control is exactly as *still* as the real covariance -- otherwise
        it would confound content against stillness, which is the very thing it
        is built to separate. Drawn from a QR of a Gaussian, which is Haar on
        the orthogonal group, and generated on a private `torch.Generator` so it
        cannot perturb the training RNG stream and change the trajectory.
        """
        w = torch.linalg.eigvalsh(Sd)                      # (b, d), ascending
        Q = self._qrand.get(dim)
        if Q is None:
            g = torch.Generator(device='cpu').manual_seed(0x5EED + dim)
            A = torch.randn(dim, dim, generator=g, dtype=torch.float64)
            Q, R = torch.linalg.qr(A)
            # fix the sign convention so QR is a genuine Haar sample rather
            # than a sign-biased one
            Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
            Q = Q.to(device=Sd.device, dtype=torch.float32)
            self._qrand[dim] = Q
        out = (Q.unsqueeze(0) * w.unsqueeze(-2)) @ Q.t().unsqueeze(0)
        return 0.5 * (out + out.transpose(-2, -1))

    def _recompute(self, p):
        """Rebuild `Sd^-p` for every managed layer, one batched eigh per input
        dimension.

        There are only two distinct input dims here (384 and 1024), so the 18
        and the 6 stack into two `eigh` calls rather than 24. The damping,
        trace-normalisation and float32 eigh are the shared helpers, so this is
        exactly the operator the check certifies.
        """
        t0 = time.perf_counter()
        on_cuda = False
        for dim, keys in self._by_dim.items():
            present = [k for k in keys if k in self._cov]
            if not present:
                continue
            C = torch.stack([self._cov[k] for k in present]).float()  # (b,d,d)
            on_cuda = on_cuda or C.is_cuda
            if not torch.isfinite(C).all():
                # A non-finite covariance means the ACTIVATIONS went non-finite,
                # i.e. the run already diverged; `eigh` would then fail with an
                # opaque "failed to converge" LinAlgError several frames away
                # from the cause. This is the expected failure mode for family
                # B at family A's learning rate: `wtr:q` multiplies by `Sd^-q`
                # AFTER the polar, so ||D||_2 = lambda_min(Sd)^-q ~ lam^-q
                # (~10x at lam=0.01, q=0.5) and Muon's lr overshoots by that
                # factor. That is the un-bracketed-grid defect recorded in
                # docs/findings-round-03.md, not a bug in the algebra -- so say
                # so here rather than letting eigh report it as ill-conditioning.
                bad = [self._name[k] for i, k in enumerate(present)
                       if not torch.isfinite(C[i]).all()]
                raise FloatingPointError(
                    f"input covariance is non-finite for {bad} at dim {dim}: "
                    f"the run diverged before this refresh. For `wtr:q` note "
                    f"||D||_2 ~ lam^-q ({self.lam:g}^-q), so it needs a "
                    f"learning-rate grid that much BELOW Muon's -- a shared "
                    f"grid cannot bracket it.")
            Sd = damp(trace_normalise(C), self.lam)
            if self.rand_basis:
                Sd = self._randomise_basis(Sd, dim)
            invp = inv_power_of(Sd, p, self.eig_floor)
            for i, k in enumerate(present):
                self._invp[k] = invp[i].contiguous()
        if on_cuda:
            # honest wall time for the batched refresh: without the sync this
            # would time the launch, not the work (AGENTS.md: warm up and sync
            # before quoting any CUDA cost)
            torch.cuda.synchronize()
        self._last_refresh_ms = (time.perf_counter() - t0) * 1e3

    def refresh_cost_ms(self):
        """Wall time of the most recent batched refresh (eigh + forming Sd^-p).

        Provided so the amortised cost can be measured on the real GPU later.
        NOTE: this is the *batched* cost. AGENTS.md records that this repo's
        existing eigh timings are unbatched and that a batched, warmed,
        CUDA-synced eigh number is still owed -- so do not compare this against
        the 24x-unbatched figures in the ledger.
        """
        return self._last_refresh_ms

    # -- diagnostics --------------------------------------------------------

    def diagnostics(self, q=None):
        """Per-layer numbers the writeup will need: cond(Sigma_hat), the
        eigenvalue spread in decades, cond(Sd), and -- if `q` is given -- the
        spectral-norm bound family B pays for leaving the Stiefel manifold.
        """
        out = []
        for key in self._keys:
            if key not in self._cov:
                continue
            ws = torch.linalg.eigvalsh(self.sigma_hat(key)).clamp_min(1e-30)
            wd = torch.linalg.eigvalsh(self.damped_cov(key))
            rec = dict(
                name=self._name[key], shape=self._shape[key],
                cond_sigma=(ws[-1] / ws[0]).item(),
                spread_decades=torch.log10(ws[-1] / ws[0]).item(),
                cond_damped=(wd[-1] / wd[0]).item())
            if q is not None:
                # ||B(q)||_2 <= ||Sd^-q||_2 = lambda_min(Sd)^-q, because the
                # polar factor already has unit spectral norm. This bound is the
                # isometry family A keeps and family B spends.
                rec['b_norm_bound'] = wd[0].item() ** (-q)
            out.append(rec)
        return out
