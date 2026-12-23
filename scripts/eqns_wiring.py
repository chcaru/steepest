"""H34 wiring control: `eqns:` must be the same operator, without the SVD.

Every `equil:`/`eqa:`/`eqm:` row in the ledger reaches its polar factor
through `shaped()`, which calls `torch.linalg.svd`. Measured on this harness
(results/ledger.jsonl, study round21-ashape): those arms cost a median 400 s
per run against `muon`'s 25 s. A 16x tax.

That was a deliberate scientific choice, not an oversight. `_equil`'s docstring
turns on it: MuonEq (2603.28254) attributes its gain to the CONDITIONING of a
finite-step Newton-Schulz, and an exact polar factor has no finite-step error
to improve, so measuring `equil:m:inst` through an exact SVD is what excludes
their mechanism and isolates the frame.

The cost of that choice is that F39-F42's gain has only ever been measured on
a route nobody would deploy. `eqns:` is the deployable route: identical
row/column rescale, then Muon's own quintic. F31 established p = 0 is the one
exponent a polynomial computes natively, and F42's arm is p = 0, so this arm
should exist.

WHY THIS IS A REAL EXPERIMENT AND NOT A FORMALITY. On the probe below, the
distance between the NS route and the SVD route at alpha=1/2 is the SAME ORDER
as the whole effect being measured (1.6e-03 vs 1.99e-03). Newton-Schulz is not
a transparent stand-in for an exact polar here. The gain can plausibly die on
this route -- in which case F42 has no deployable form and that must be said --
or grow, if MuonEq's conditioning mechanism is real and additive, since F41
measured alpha=1/2 cutting the condition number from 184187 to 114290.

Run:  python scripts/eqns_wiring.py
"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from steepest.model import GPT  # noqa: E402
from steepest.optim import Muon  # noqa: E402
from steepest.train import build_opt  # noqa: E402

FAILED = []


def check(cond, label, detail=''):
    check.n += 1
    print(f'[{"PASS" if cond else "FAIL"}] {label}')
    if not cond:
        if detail:
            print(f'       {detail}')
        FAILED.append(label)


check.n = 0


SHAPES = [(48, 32), (32, 32), (64, 16)]


def run(spec_kw, steps=6, seed=0, gscale=1.0):
    """Same harness as scripts/eqa_wiring.py."""
    g = torch.Generator().manual_seed(seed)
    ps = [torch.nn.Parameter(torch.randn(*s, generator=g, dtype=torch.float32))
          for s in SHAPES]
    opt = Muon(ps, lr=0.01, **spec_kw)
    gg = torch.Generator().manual_seed(seed + 1000)
    for _ in range(steps):
        for p in ps:
            p.grad = torch.randn(*p.shape, generator=gg,
                                 dtype=torch.float32) * gscale
        opt.step()
        opt.zero_grad()
    return [p.detach().clone() for p in ps]


def direction(t):
    return t / t.norm()


def dist(a, b):
    return max((direction(x) - direction(y)).norm().item()
               for x, y in zip(a, b))


NS = dict(variant='equil', equil_src='m', equil_mem='inst', equil_polar='ns',
          mode='power', p=0.0, lam_scale=0.0)
SVD = dict(variant='equil', equil_src='m', equil_mem='inst',
           mode='power', p=0.0, lam_scale=0.0)


def main():
    muon = run(dict(variant='muon'))
    ns0 = run(dict(NS, equil_alpha=0.0))
    ns5 = run(dict(NS, equil_alpha=0.5))
    svd5 = run(dict(SVD, equil_alpha=0.5))

    d_ns0 = dist(ns0, muon)
    d_ns5 = dist(ns5, muon)
    d_route = dist(ns5, svd5)
    d_eff = dist(svd5, muon)

    print('=== 1. alpha = 0 reduces to muon (direction, not bitwise) ===')
    # NOT bitwise, and the reason is Muon's kernel rather than this spec:
    # ns_quintic casts to bf16 BEFORE it normalises, so multiplying its input
    # by the bias-correction scalar changes the rounding of the input itself.
    check(d_ns0 < 1e-3,
          f'eqns:m:inst:0 has muon\'s direction (dist {d_ns0:.3e})',
          'the alpha=0 rescale is not the identity')

    print('\n=== 2. that control has RESOLUTION ===')
    # A tolerance loose enough to swallow the effect is not a control. The
    # alpha=0 residual must be well below the alpha=1/2 signal, or check 1
    # would pass even if the rescale were silently disabled.
    check(d_ns5 > 4 * d_ns0,
          f'alpha=1/2 signal ({d_ns5:.3e}) clears the alpha=0 floor '
          f'({d_ns0:.3e}) by {d_ns5 / max(d_ns0, 1e-30):.1f}x',
          'the bf16 floor is the same size as the effect; this gate cannot '
          'tell a working rescale from a disabled one')

    print('\n=== 3. it is the SAME OPERATOR the SVD route runs ===')
    # Up to NS's own polar error -- which is NOT small here, and that is the
    # finding this gate exists to make visible rather than hide.
    check(d_route < 3 * d_eff,
          f'eqns tracks equil(SVD) at alpha=1/2 (route gap {d_route:.3e} vs '
          f'effect size {d_eff:.3e})',
          'the NS route is not approximating the SVD route at all')
    print(f'       NOTE: route gap is {d_route / d_eff:.2f}x the effect size. '
          f'NS is not a transparent stand-in; H34 is a real question.')

    print('\n=== 4. the SVD is genuinely GONE (this is the whole point) ===')
    # Counting the calls is the only check that actually proves the cost
    # claim. Everything else could pass while shaped() still ran underneath.
    real_svd = torch.linalg.svd
    calls = {'n': 0}

    def counting_svd(*a, **k):
        calls['n'] += 1
        return real_svd(*a, **k)

    torch.linalg.svd = counting_svd
    try:
        calls['n'] = 0
        run(dict(NS, equil_alpha=0.5))
        ns_calls = calls['n']
        calls['n'] = 0
        run(dict(SVD, equil_alpha=0.5))
        svd_calls = calls['n']
    finally:
        torch.linalg.svd = real_svd

    check(ns_calls == 0,
          f'eqns route calls torch.linalg.svd {ns_calls} times (want 0)',
          'the fast path is still taking an SVD, so it is not fast')
    check(svd_calls > 0,
          f'equil route calls torch.linalg.svd {svd_calls} times (want > 0)',
          'the counter is not wired to anything; check 4 is vacuous')

    print('\n=== 5. no existing equil:/eqa: row moves ===')
    # equil_polar defaults to 'svd', so every arm already in the ledger must
    # be bit-identical to what it was before the parameter existed.
    a = run(dict(SVD, equil_alpha=0.5))
    b = run(dict(SVD, equil_alpha=0.5, equil_polar='svd'))
    worst = max((x - y).abs().max().item() for x, y in zip(a, b))
    check(worst == 0.0,
          f'equil_polar defaults to svd, bit-exactly (max|dW| = {worst:.1e})')

    print('\n=== 6. the spec parses, and REFUSES what it cannot honour ===')
    # A real model, because build_opt splits on model.param_groups() and a
    # stub that happens to satisfy it today can drift from the real one.
    def model():
        return GPT(vocab=32, d=64, nl=1, nh=1, T=16)

    ok = True
    try:
        build_opt('eqns:m:inst:0.5', model(), 1e-2, 1e-3)
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f'       {type(e).__name__}: {e}')
    check(ok, 'eqns:m:inst:0.5 parses')

    for bad in ('eqns:x:inst:0.5', 'eqns:m:forever:0.5', 'eqns:m:inst',
                'eqns:m:inst:0.5:power:-0.1:0'):
        # ValueError SPECIFICALLY. The first draft of this check accepted any
        # exception and passed while build_opt was dying on an AttributeError
        # from a bad test harness -- it was green without ever reaching the
        # validation it claimed to test.
        why = None
        try:
            build_opt(bad, model(), 1e-2, 1e-3)
        except ValueError:
            why = 'ValueError'
        except Exception as e:  # noqa: BLE001
            why = f'WRONG: {type(e).__name__}: {e}'
        check(why == 'ValueError', f'{bad!r} is rejected with ValueError',
              f'got {why}; a malformed spec that runs anyway is how F8 '
              f'happened, and so is a gate that passes on the wrong error')

    print()
    if FAILED:
        print(f'{len(FAILED)} CHECK(S) FAILED:')
        for f in FAILED:
            print(f'  - {f}')
        return 1
    print(f'all {check.n} eqns wiring checks passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
