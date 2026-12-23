"""A free, on-device estimator of the momentum noise edge.

This is the reusable core of the anchor validated in
`experiments/edge_estimator.py` (results/round-02-edge-estimator.txt): the
Marchenko-Pastur / Bai-Yin bulk edge of the noise in the momentum matrix,
estimated from the residual `g - buf` for the price of one Frobenius norm --
no SVD, no extra matmul, no extra backward. `experiments/edge_estimator.py`
validated it against a K-buffer ground truth (drift 1.07x over the stationary
regime, one-sided over-estimate, +7.5% per step); this module lifts the same
math out so the optimizer (`steepest/optim.py` variant `nshrink`) and any
experiment call ONE implementation. The offline script keeps its own copy of
the same formulas; `experiments/nshrink_pilot.py --verify` (V3) checks the two
agree numerically so they cannot silently drift apart.

Why the residual reads the noise (derived, and simulated in `--self-test`)
--------------------------------------------------------------------------
The optimizer holds the current gradient `g` and, after `buf.lerp_(g, 1-beta)`,
the post-update EMA buffer `buf_new = beta*buf_old + (1-beta)*g`. The residual
it already has in hand is

    d = g - buf_new = beta * (g - buf_old).

`buf_old` is built from g_1..g_{t-1}, all independent of g_t, so `g _|_ buf_old`
genuinely (no independence *assumption* is smuggled in). With per-entry
gradient-noise std `s_g` and the stationary EMA variance
`Var(buf_old) = (1-beta)/(1+beta) s_g^2`,

    Var(g - buf_old) = (1 + (1-beta)/(1+beta)) s_g^2 = 2/(1+beta) s_g^2
    Var(d) = beta^2 * 2/(1+beta) s_g^2  ==>  c := 2 beta^2/(1+beta)

so `s_g_hat = ||d||_F / sqrt(m n c)` recovers the per-entry gradient-noise std.
The buffer and the Nesterov blend are fixed multiples of it (below); every edge
is `s * (sqrt(m)+sqrt(n))` for the appropriate per-entry `s`, so the same
Bai-Yin factor multiplies estimate and truth alike and cancels in their ratio
(the Bai-Yin formula is checked separately on pure noise in `--self-test`).

All three closed forms (`c`, the buffer variance, the blend variance) are the
same ones `drift_null.py` and `edge_estimator.py` derived independently, and
`--self-test` recovers the injected noise to <1% at beta in {0.90, 0.95, 0.98}.

    python -m steepest.noise --self-test
"""
import math

import torch


def ema_noise_var(beta):
    """Var(buf_new)/Var(g) at stationarity, buf_t = beta buf_{t-1} + (1-beta) g_t.

    n_b = beta n_b + (1-beta) n_g with independent terms gives
    Var(n_b)(1 - beta^2) = (1-beta)^2 Var(g), i.e. Var(n_b) = (1-beta)/(1+beta).
    """
    return (1.0 - beta) / (1.0 + beta)


def blend_noise_var(beta):
    """Var(u)/Var(g) for the Nesterov blend the optimizer orthogonalizes.

    The blend is (optim.py, buf already post-update):
        u = (1-beta)*g + beta*buf_new
          = (1-beta)*g + beta*(beta*buf_old + (1-beta)*g)
          = (1-beta)*(1+beta)*g + beta^2*buf_old
          = (1-beta^2)*g + beta^2*buf_old.
    `buf_old _|_ g`, so the two noise terms are independent and their variances
    add:
        Var(u) = (1-beta^2)^2 Var(g) + beta^4 Var(buf_old)
               = [(1-beta^2)^2 + beta^4 (1-beta)/(1+beta)] s_g^2.
    At beta=0.95 this gives Var(u)/Var(g) = 0.030391 and
    s_u/s_buf = sqrt(0.030391/0.025641) = 1.0887, which edge_estimator.py
    measured independently as 1.089 and drift_null.py's closed_form_u derives
    identically. (--self-test check 4 confirms the ratio; check 1 confirms the
    absolute level.)
    """
    return (1.0 - beta ** 2) ** 2 + beta ** 4 * ema_noise_var(beta)


def residual_factor(beta):
    """c in E||g - buf_new||_F^2 = m n c s_g^2, i.e. c = 2 beta^2/(1+beta).

    Derived in the module docstring from the exact identity g - buf_new =
    beta (g - buf_old) rather than an independence assumption on (g, buf_new)
    (they are NOT independent -- buf_new contains a 1-beta share of g).
    """
    return 2.0 * beta ** 2 / (1.0 + beta)


def bai_yin_edge(s, m, n):
    """Asymptotic upper bulk edge of an m x n matrix with per-entry std s."""
    return s * (math.sqrt(m) + math.sqrt(n))


def noise_edge(g, buf, beta, target='blend', nesterov=True):
    """Estimated Bai-Yin bulk edge of the noise in the momentum matrix.

    Args:
      g    : current gradient (m, n) tensor.
      buf  : the POST-update EMA buffer, i.e. buf_new after
             `buf.lerp_(g, 1-beta)` (optim.py). NOT buf_old.
      beta : EMA / momentum coefficient.
      target: which noise floor to return.
        'blend'  : the floor of the quantity the optimizer actually
                   orthogonalizes. With Nesterov that is the blend
                   u = (1-beta^2) g + beta^2 buf_old (variance blend_noise_var);
                   without Nesterov it is buf_new itself (variance
                   ema_noise_var), selected by `nesterov`.
        'buffer' : the floor of the EMA buffer buf_new (variance ema_noise_var),
                   regardless of `nesterov`.
      nesterov: only consulted when target=='blend'. True -> blend variance;
                False -> the orthogonalized object is buf_new, so its floor is
                the buffer floor.

    Returns a 0-dim tensor on g's device. Kept fully on-device: the only reduction
    is one Frobenius norm and no `.item()` is called, because a per-parameter
    sync every step dominates the optimizer's runtime (optim.py note, AGENTS.md:
    "`.item()` inside an optimizer step forces a GPU sync per parameter per step").

    Cost: one `||g - buf||_F`. No SVD, no matmul.

    Degenerate first step (the CALLER must guard). This is a pure function of
    (g, buf) and by design cannot see the step index. At the very first update
    buf_old = 0, so buf_new = (1-beta)*g and d = g - buf_new = beta*g: the
    residual is the entire gradient, signal included, because there is no
    history to difference the signal away. The estimate is then a ~20x
    over-read (edge_estimator.py measured ratio 19.55 at step 0), finite but
    meaningless. It cannot be detected here -- post-update buf is never zero --
    so the optimizer forces lam=0 (exact Muon) on each parameter's first update,
    where Muon's own lr warmup makes the step smallest anyway. A genuinely dead
    gradient (g == buf) yields ||d||=0 -> edge 0 -> exact Muon, which needs no
    guard and is handled here.
    """
    m, n = g.shape[-2], g.shape[-1]
    # one Frobenius norm; float() is a no-op for the float32 grads this sees,
    # but guards against a bf16 buffer squaring error in the difference.
    nd = (g - buf).float().norm()
    s_g = nd / math.sqrt(m * n * residual_factor(beta))
    if target == 'buffer' or (target == 'blend' and not nesterov):
        var = ema_noise_var(beta)
    elif target == 'blend':
        var = blend_noise_var(beta)
    else:
        raise ValueError(f"noise_edge: unknown target {target!r} "
                         "(expected 'blend' or 'buffer')")
    s = s_g * math.sqrt(var)
    return s * (math.sqrt(m) + math.sqrt(n))


# ---------------------------------------------------------------------------
# Self-test: synthetic matrices with a KNOWN injected noise level. Runs the
# exact EMA + Nesterov blend from optim.py on `signal + noise`, then checks the
# estimator recovers the injected noise. CPU-only, deterministic, seconds.
# AGENTS.md: run every instrument on the case whose answer is known by
# construction (0 on identical inputs, a computable ceiling on independent ones)
# and simulate cheap nulls rather than reasoning about them.
# ---------------------------------------------------------------------------

def _ema_run(mu_fn, s_g, beta, m, n, steps, gen, nesterov=True):
    """Run optim.py's EMA + blend on g_t = mu_fn(t) + s_g*randn, returning the
    stationary (g, buf_new, u) at the last step."""
    buf = torch.zeros(m, n)
    g = None
    for t in range(steps):
        g = mu_fn(t) + s_g * torch.randn(m, n, generator=gen)
        buf = buf.lerp(g, 1 - beta)                 # beta*buf_old + (1-beta)*g
    u = g.lerp(buf, beta) if nesterov else buf      # (1-beta)*g + beta*buf_new
    return g, buf, u


def self_test():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    t0 = __import__('time').time()
    ok = True

    def check(name, got, want, tol=0.02, rel=True):
        nonlocal ok
        got = float(got)
        if rel and want != 0:
            good = abs(got - want) / abs(want) <= tol
        else:
            good = abs(got - want) <= tol
        ok = ok and good
        print(f'  [{"PASS" if good else "FAIL"}] {name:<52} '
              f'got {got:>10.5f}  want {float(want):>10.5f}')

    print('=' * 78)
    print('1. Recover injected per-entry noise s_g from the residual (factor c)')
    print('=' * 78)
    # Pure noise, no signal: the residual g-buf_new must recover s_g via c.
    m, n, s_g = 256, 192, 0.37
    for beta in (0.90, 0.95, 0.98):
        buf = torch.zeros(m, n)
        for _ in range(2000):
            buf = buf.lerp(s_g * torch.randn(m, n, generator=gen), 1 - beta)
        acc, R = 0.0, 200
        for _ in range(R):
            g = s_g * torch.randn(m, n, generator=gen)
            buf = buf.lerp(g, 1 - beta)             # buf is now buf_new
            # invert noise_edge('buffer') back to s_g: edge_buf/(BaiYin*sqrt(ema))
            e = float(noise_edge(g, buf, beta, target='buffer'))
            s_g_hat = e / (bai_yin_edge(1.0, m, n) * math.sqrt(ema_noise_var(beta)))
            acc += s_g_hat
        check(f'beta={beta}: mean s_g_hat vs s_g', acc / R, s_g, tol=0.02)

    print('=' * 78)
    print('2. Full edge recovery on signal + noise (low-rank signal, known s_g)')
    print('=' * 78)
    # A genuine signal + noise matrix: rank-5 signal far above the edge, plus
    # known isotropic noise. The estimator must recover the BUFFER and BLEND
    # edges implied by the injected s_g -- the signal must not leak in.
    m, n, s_g, r0 = 384, 256, 0.29, 5
    U = torch.linalg.qr(torch.randn(m, r0, generator=gen))[0]
    V = torch.linalg.qr(torch.randn(n, r0, generator=gen))[0]
    sig = (U * torch.tensor([30., 24., 18., 12., 8.])) @ V.T   # constant signal
    for beta in (0.90, 0.95, 0.98):
        # Average many stationary samples so the finite-matrix scatter averages
        # out and the check is on the estimator, not on one noisy draw.
        buf = torch.zeros(m, n)
        for _ in range(1500):
            buf = buf.lerp(sig + s_g * torch.randn(m, n, generator=gen), 1 - beta)
        ab, au, R = 0.0, 0.0, 120
        for _ in range(R):
            g = sig + s_g * torch.randn(m, n, generator=gen)
            buf = buf.lerp(g, 1 - beta)
            ab += float(noise_edge(g, buf, beta, target='buffer'))
            au += float(noise_edge(g, buf, beta, target='blend'))
        s_buf = s_g * math.sqrt(ema_noise_var(beta))
        s_u = s_g * math.sqrt(blend_noise_var(beta))
        check(f'beta={beta}: buffer edge vs true', ab / R,
              bai_yin_edge(s_buf, m, n), tol=0.03)
        check(f'beta={beta}: blend  edge vs true', au / R,
              bai_yin_edge(s_u, m, n), tol=0.03)

    print('=' * 78)
    print('3. Known-by-construction controls')
    print('=' * 78)
    beta = 0.95
    x = torch.randn(200, 150, generator=gen)
    check('identical g,buf -> edge = 0', noise_edge(x, x, beta), 0.0,
          tol=1e-9, rel=False)
    # Independent pure noise each std s: ||g-buf||^2/(mn) -> 2 s^2, so the
    # recovered s_g_hat -> s*sqrt(2/c). Deliberately the "wrong" answer for
    # independent inputs; we assert exactly that computable ceiling.
    s = 0.5
    a = s * torch.randn(2048, 1536, generator=gen)
    b = s * torch.randn(2048, 1536, generator=gen)
    e = float(noise_edge(a, b, beta, target='buffer'))
    s_g_hat = e / (bai_yin_edge(1.0, 2048, 1536) * math.sqrt(ema_noise_var(beta)))
    check('independent noise -> s*sqrt(2/c) ceiling', s_g_hat,
          s * math.sqrt(2.0 / residual_factor(beta)), tol=0.02)

    print('=' * 78)
    print('4. blend vs buffer ratio, and nesterov=False -> buffer target')
    print('=' * 78)
    for beta in (0.90, 0.95, 0.98):
        g = torch.randn(256, 192, generator=gen)
        buf = 0.3 * torch.randn(256, 192, generator=gen)
        eb = float(noise_edge(g, buf, beta, target='buffer'))
        eu = float(noise_edge(g, buf, beta, target='blend'))
        eu0 = float(noise_edge(g, buf, beta, target='blend', nesterov=False))
        check(f'beta={beta}: blend/buffer ratio vs closed form', eu / eb,
              math.sqrt(blend_noise_var(beta) / ema_noise_var(beta)), tol=1e-4)
        check(f'beta={beta}: nesterov=False blend == buffer', eu0, eb,
              tol=1e-9, rel=False)

    print()
    print(f'wall clock {__import__("time").time() - t0:.2f}s (CPU)')
    print('SELF-TEST: ' + ('all checks passed' if ok else 'FAILURES ABOVE'))
    return 0 if ok else 1


def _main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test', action='store_true',
                    help='synthetic known-noise validation, CPU, exits 0/1')
    a = ap.parse_args()
    if a.self_test:
        raise SystemExit(self_test())
    ap.print_help()


if __name__ == '__main__':
    _main()
