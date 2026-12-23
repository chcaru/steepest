"""Round 21 (H24) -- shape ADAM'S update by the spectral exponent, not the momentum.

THE HYPOTHESIS

Two facts this program has already measured pull in opposite directions:

  * The `shape:power:p:lam` family = U diag((sigma/sigma_max)^p) V^T applied to
    the momentum `m` has its optimum INTERIOR at p ~ -0.1 (val 1.1526 vs Muon's
    1.1600); p=+0.9 is catastrophic (1.2942). So there is a good spectral
    exponent, and Muon (p=0) is close to it but not on it.
  * AdamW scores 1.2060 and its MEASURED effective spectral exponent is +0.93 --
    a terrible exponent -- yet it carries elementwise adaptivity that no spectral
    function of `m` can express, worth >= 0.087.

So Adam sits at a bad exponent with something valuable to carry; Muon sits at a
good exponent with nothing to carry. This operator takes both: it shapes Adam's
RMS-normalised update by the spectral exponent instead of shaping the momentum.

    a = m_hat / (sqrt(v_hat) + eps)          # Adam's raw update, shared state
    o = shaped(a, mode, p, lam)              # = U_a diag((sigma_a/sigma_a,max)^p) V_a^T

`shaped` (steepest/optim.py) renormalises its output to Frobenius norm sqrt(r),
r = min(shape), so `p` is a PURE shape knob with magnitude pinned. It is reused
UNCHANGED -- the only difference between this and `shape:mode:p:lam` is which
matrix is decomposed. That is exactly what makes the wiring control below
possible.

THE WIRING CONTROL IS LOAD-BEARING (round 00's defect 2, restated)

`ashape` takes a source flag. src='a' shapes Adam's update (the hypothesis);
src='m' shapes the Nesterov blend itself. Because everything downstream of the
source choice is the SAME `shaped` call, ashape:m:<mode>:<p>:<lam> MUST reproduce
shape:<mode>:<p>:<lam> BIT FOR BIT. If it does not, the two arms differ in the
plumbing rather than in the operator, and every ashape:a number would be
uninterpretable. The self-test asserts torch.equal (not allclose) on the trained
parameters, at p in {-0.1, 0.0, 0.9}, both matrix orientations. A control that
cannot fail is not a control, so it is checked that src='a' and src='m' actually
DIFFER (check 3) as well as that src='m' matches `shape` (check 1).

Usage:
    python experiments/round_21_ashape.py --self-test    # CPU, seconds
    python experiments/round_21_ashape.py --plan         # the GPU spec ladder

NO GPU IS TOUCHED. CUDA is disabled before torch is imported and --self-test
asserts no context was ever created -- the harness owns the GPU. The self-test
builds the real Muon on tiny CPU tensors and reads the shipped code path.
"""

# HARD RULE for this machine: training runs own the GPU. Everything here is
# small-matrix CPU numerics, so CUDA is disabled BEFORE torch is imported and
# --self-test asserts no context was ever created.
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))

import torch  # noqa: E402

from steepest.optim import F2X2_BETA2, F2X2_EPS, Muon  # noqa: E402
import steepest.train as _train  # noqa: E402

torch.set_num_threads(min(8, os.cpu_count() or 4))

SEED = 20240115

# The GPU ladder this round exists to launch. Printed by --plan; NOT run here.
# ashape:a is the hypothesis; ashape:m is the wiring control (== shape). The
# exponent grid brackets the interior optimum the momentum-shaped family found
# (p ~ -0.1) with the flat (Muon, p=0) and catastrophic (p=+0.9) endpoints.
PLAN_EXPONENTS = (-0.25, -0.1, 0.0, 0.9)


# --------------------------------------------------------------------------- #
# Helpers -- all drive the SHIPPED Muon code path on tiny CPU tensors.
# --------------------------------------------------------------------------- #

class _FakeModel:
    """A param_groups() carrier for the build_opt checks -- avoids standing up a
    real GPT (and any CUDA) just to inspect what build_opt constructs."""

    def __init__(self, mats, others):
        self._m, self._o = mats, others

    def param_groups(self):
        return self._m, self._o


def _drive_ashape(dout, din, src, p, mode='power', lam=0.0, steps=4, seed=0,
                  lr=0.1):
    """Drive the shipped Muon._ashape over `steps`, evolving the momentum blend
    exactly as Muon.step() does, and return the last-step artefacts. The buf
    update (`buf.lerp_(g, 1-beta); u = g.lerp(buf, beta)`) is copied from
    step() so the momentum fed to _ashape is the real one."""
    gen = torch.Generator().manual_seed(seed)
    dummy = torch.nn.Parameter(torch.zeros(dout, din))
    opt = Muon([dummy], lr=lr, momentum=0.95, nesterov=True, variant='ashape',
               ashape_src=src, mode=mode, p=p, lam_scale=lam)
    grp = opt.param_groups[0]
    beta = grp['momentum']
    buf = torch.zeros(dout, din)
    st = {}
    o = u = g = None
    for _ in range(steps):
        g = torch.randn(dout, din, generator=gen) * 0.05
        buf.lerp_(g, 1 - beta)
        u = g.lerp(buf, beta)
        o = opt._ashape(u, g, st, grp)
    return dict(o=o, u=u, g=g, st=st, beta=beta)


def _wiring_pair(dout, din, p, mode='power', lam=0.0, steps=5, lr=0.3, seed=0):
    """Two Muons on the SAME cloned param and gradient stream: variant='shape'
    vs variant='ashape', ashape_src='m'. Returns the two trained params so the
    caller can assert torch.equal. This is the load-bearing control."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(dout, din, generator=gen) * 0.02
    p1 = torch.nn.Parameter(base.clone())        # shape
    p2 = torch.nn.Parameter(base.clone())        # ashape src=m
    o1 = Muon([p1], lr=lr, momentum=0.95, nesterov=True, variant='shape',
              mode=mode, p=p, lam_scale=lam)
    o2 = Muon([p2], lr=lr, momentum=0.95, nesterov=True, variant='ashape',
              ashape_src='m', mode=mode, p=p, lam_scale=lam)
    for _ in range(steps):
        gg = torch.randn(dout, din, generator=gen) * 0.01
        p1.grad, p2.grad = gg.clone(), gg.clone()
        o1.step()
        o2.step()
    return p1, p2


def _mk_twin_models(shapes, other, seed):
    """Two _FakeModels with bitwise-identical (independently cloned) parameters,
    so build_opt can be exercised end to end without the two optimizers writing
    to the same tensors."""
    gen = torch.Generator().manual_seed(seed)
    base_mats = [torch.randn(o, i, generator=gen) * 0.02 for (o, i) in shapes]
    base_other = torch.randn(other, generator=gen) * 0.02

    def mk():
        return _FakeModel([torch.nn.Parameter(b.clone()) for b in base_mats],
                          [torch.nn.Parameter(base_other.clone())])
    return mk(), mk(), gen


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #

def self_test():
    checks = []

    def ok(name, cond, detail=''):
        checks.append((name, bool(cond), detail))

    torch.manual_seed(SEED)

    # 1. THE WIRING CONTROL -- and it is load-bearing. ashape:m:<mode>:<p>:<lam>
    #    must reproduce shape:<mode>:<p>:<lam> BIT FOR BIT (torch.equal, not
    #    allclose) on the trained parameters, both orientations, across the
    #    exponent grid the round cares about. If this fails the two arms differ
    #    in plumbing, not operator, and every ashape:a number is uninterpretable.
    for p in (-0.1, 0.0, 0.9):
        for (dout, din) in ((12, 8), (8, 12)):
            p1, p2 = _wiring_pair(dout, din, p, seed=100 + dout)
            eq = torch.equal(p1.detach(), p2.detach())
            md = float((p1.detach() - p2.detach()).abs().max())
            ok(f'WIRING CONTROL: ashape:m == shape bit-for-bit '
               f'(power p={p:+.2f}, {dout}x{din})', eq, f'max|dp|={md:.1e}')
    #    ...also through a mode whose lam has singular-value units (the branch in
    #    _ashape that rescales lam against x, mirroring _orth): shrink at lam=0.5.
    for (dout, din) in ((12, 8), (8, 12)):
        p1, p2 = _wiring_pair(dout, din, 0.0, mode='shrink', lam=0.5,
                              seed=200 + dout)
        ok(f'WIRING CONTROL: ashape:m == shape bit-for-bit '
           f'(shrink lam=0.5, {dout}x{din}, LAM_IN_SIGMA_UNITS branch)',
           torch.equal(p1.detach(), p2.detach()))

    # 2. ashape:a:power:1:0 == a * sqrt(r)/||a||_F. Because U Sigma^1 V^T = a
    #    exactly, shaping Adam's update at p=1 is just renormalising it -- so
    #    this proves the `a` path really carries Adam's update
    #    m_hat/(sqrt(v_hat)+eps), not some other matrix. `a` is rebuilt here from
    #    the shipped SHARED state (u, v, t2), independent of _adam_update, and
    #    compared to the operator's output. Small shapes keep the float32 SVD
    #    round-trip (shaped floats its input) comfortably under 1e-6.
    for (dout, din) in ((12, 8), (8, 12)):
        r = _drive_ashape(dout, din, 'a', 1.0, steps=4, seed=SEED)
        st, u, beta = r['st'], r['u'], r['beta']
        t, v, m = st['t2'], st['v'], r['u'].float()
        a = (m / (1 - beta ** t)) / ((v.float() / (1 - F2X2_BETA2 ** t)).sqrt()
                                     + F2X2_EPS)
        rr = min(m.shape)
        expected = a * (rr ** 0.5 / a.norm())
        rel = float((r['o'].float() - expected).norm() / expected.norm())
        ok(f'ashape:a:power:1:0 == a*sqrt(r)/||a||_F at {dout}x{din} '
           f'(a IS Adam\'s update)', rel < 1e-6, f'rel={rel:.2e}')

    # 3. NULL CONTROL: src='a' and src='m' produce DIFFERENT outputs at p=-0.1.
    #    Same seed => identical momentum, identical shared-state evolution, so
    #    the ONLY thing that can move the output is the source flag. If it were
    #    ignored, check 1 would still pass (m==m) and check 2 would still pass
    #    (a==a) -- this is the assertion that the flag is actually read.
    for (dout, din) in ((12, 8), (8, 12)):
        ra = _drive_ashape(dout, din, 'a', -0.1, steps=4, seed=300 + dout)
        rm = _drive_ashape(dout, din, 'm', -0.1, steps=4, seed=300 + dout)
        diff = float((ra['o'].float() - rm['o'].float()).norm()
                     / rm['o'].float().norm())
        ok(f'ashape src=a and src=m DIFFER at p=-0.1, {dout}x{din} '
           f'(source flag is not ignored)', diff > 1e-2, f'rel diff={diff:.3f}')

    # 4. MAGNITUDE IS PINNED: ||o||_F == sqrt(r) for every p, both sources -- so
    #    `p` is a pure SHAPE knob, exactly as it is for the momentum-shaped
    #    family. (This is inherited from `shaped`, but it is the property the
    #    whole comparison rests on, so it is asserted on the real output.)
    for src in ('a', 'm'):
        for p in (-0.1, 0.0, 0.9):
            for (dout, din) in ((12, 8), (8, 12)):
                r = _drive_ashape(dout, din, src, p, steps=3, seed=400)
                rr = min(dout, din)
                fro = float(r['o'].float().norm())
                ok(f'||ashape:{src}:power:{p:+.2f}:0||_F == sqrt(r) at '
                   f'{dout}x{din}', abs(fro - rr ** 0.5) < 1e-4,
                   f'{fro:.5f} vs {rr ** 0.5:.5f}')

    # 5. _advance_v runs EXACTLY once per parameter per step in the ashape path,
    #    for BOTH sources (it is called unconditionally). After N real
    #    Muon.step() calls the shared step counter t2 must equal N -- a second-
    #    moment buffer advanced twice (or not at all for src='m') would
    #    desynchronise the two sources and silently corrupt the control.
    N = 6
    for src in ('a', 'm'):
        gen = torch.Generator().manual_seed(500)
        p_ = torch.nn.Parameter(torch.randn(12, 8, generator=gen) * 0.02)
        opt = Muon([p_], lr=0.05, momentum=0.95, nesterov=True,
                   variant='ashape', ashape_src=src, mode='power', p=-0.1)
        for _ in range(N):
            p_.grad = torch.randn(12, 8, generator=gen) * 0.01
            opt.step()
        ok(f'_advance_v runs once/step in ashape src={src} (t2 == {N})',
           opt.state[p_]['t2'] == N, f"t2={opt.state[p_]['t2']}")

    # 6. ROUND 17 REGRESSION -- the _f2x2 refactor (extracting _advance_v and
    #    _adam_update) is behaviour-preserving.
    #    (a) all four f2x2 cells still run and stay finite;
    #    (b) the shared m/v buffers stay bitwise-identical across the four cells
    #        on an identical gradient stream (exactly what _advance_v must
    #        guarantee);
    #    (c) f2x2:muon:muon still reproduces shape:power:0:0's APPLIED update to
    #        ~1e-5 -- the algebraic identity the f2x2 docstring claims.
    cells = (('adam', 'adam'), ('adam', 'muon'), ('muon', 'adam'),
             ('muon', 'muon'))
    gen = torch.Generator().manual_seed(17)
    dout, din = 16, 8
    base = torch.randn(dout, din, generator=gen) * 0.02
    ps = {c: torch.nn.Parameter(base.clone()) for c in cells}
    os_ = {c: Muon([ps[c]], lr=0.01, momentum=0.95, nesterov=True,
                   variant='f2x2', f2x2_dir=c[0], f2x2_mag=c[1]) for c in cells}
    buf_id = v_id = finite = True
    for _ in range(4):
        gg = torch.randn(dout, din, generator=gen) * 0.01
        for c in cells:
            ps[c].grad = gg.clone()
        for c in cells:
            os_[c].step()
        bufs = [os_[c].state[ps[c]]['buf'] for c in cells]
        vs = [os_[c].state[ps[c]]['v'] for c in cells]
        buf_id &= all(torch.equal(bufs[0], b) for b in bufs[1:])
        v_id &= all(torch.equal(vs[0], b) for b in vs[1:])
    finite = all(bool(torch.isfinite(ps[c]).all()) for c in cells)
    ok('f2x2: all four cells run and stay finite after the refactor', finite)
    ok('f2x2: m and v buffers bitwise-identical across all 4 cells '
       '(_advance_v shared)', buf_id and v_id)
    for (dout, din) in ((16, 8), (8, 16)):
        base = torch.randn(dout, din, generator=gen) * 0.02
        p1, p2 = torch.nn.Parameter(base.clone()), torch.nn.Parameter(base.clone())
        o1 = Muon([p1], lr=1.0, momentum=0.95, nesterov=True, variant='f2x2',
                  f2x2_dir='muon', f2x2_mag='muon')
        o2 = Muon([p2], lr=1.0, momentum=0.95, nesterov=True, variant='shape',
                  mode='power', p=0.0, lam_scale=0.0)
        worst = 0.0
        for _ in range(5):
            gg = torch.randn(dout, din, generator=gen) * 0.01
            b1, b2 = p1.detach().clone(), p2.detach().clone()
            p1.grad, p2.grad = gg.clone(), gg.clone()
            o1.step()
            o2.step()
            d1, d2 = b1 - p1.detach(), b2 - p2.detach()
            worst = max(worst, float((d1 - d2).norm()
                                     / d2.norm().clamp_min(1e-30)))
        ok(f'f2x2:muon:muon == shape:power:0:0 applied update at {dout}x{din} '
           f'(<=1e-5)', worst < 1e-5, f'worst rel {worst:.2e}')

    # 7. build_opt PARSING -- a bad src must raise (a spec that silently parses
    #    into the wrong operator has burned this program twice), the two good
    #    ones must build variant='ashape' with the right ashape_src, and the
    #    parse path itself must preserve the wiring control end to end.
    mats = [torch.nn.Parameter(torch.randn(8, 8)),
            torch.nn.Parameter(torch.randn(16, 8))]
    others = [torch.nn.Parameter(torch.randn(8))]
    fm = _FakeModel(mats, others)
    for src in ('a', 'm'):
        main, aux = _train.build_opt(f'ashape:{src}:power:-0.1:0', fm, 1e-2, 3e-3)
        grp = main.param_groups[0]
        ok(f'build_opt accepts ashape:{src}:power:-0.1:0 (variant, src, mode, p)',
           isinstance(main, Muon) and grp['variant'] == 'ashape'
           and grp['ashape_src'] == src and grp['mode'] == 'power'
           and abs(grp['p'] + 0.1) < 1e-12
           and isinstance(aux, torch.optim.AdamW) and len(grp['params']) == 2)
    for bad in ('ashape:x:power:-0.1:0', 'ashape:A:power:0:0',
                'ashape::power:0:0'):
        try:
            _train.build_opt(bad, fm, 1e-2, 3e-3)
            ok(f'build_opt rejects bad ashape src spec {bad!r}', False)
        except ValueError:
            ok(f'build_opt rejects bad ashape src spec {bad!r}', True)
    #    ...and the parse path preserves the wiring control: shape vs ashape:m
    #    built THROUGH build_opt, trained on identical params/grads, agree
    #    bit-for-bit (torch.equal).
    shapes = ((12, 8), (8, 12))
    m1, m2, gen = _mk_twin_models(shapes, 8, seed=600)
    main1, _ = _train.build_opt('shape:power:-0.1:0', m1, 0.3, 3e-3)
    main2, _ = _train.build_opt('ashape:m:power:-0.1:0', m2, 0.3, 3e-3)
    mats1, mats2 = m1.param_groups()[0], m2.param_groups()[0]
    for _ in range(5):
        gs = [torch.randn(o, i, generator=gen) * 0.01 for (o, i) in shapes]
        for w, gg in zip(mats1, gs):
            w.grad = gg.clone()
        for w, gg in zip(mats2, gs):
            w.grad = gg.clone()
        main1.step()
        main2.step()
    ok('build_opt wiring: shape:power:-0.1:0 == ashape:m:power:-0.1:0 '
       'bit-for-bit through the parser',
       all(torch.equal(a.detach(), b.detach()) for a, b in zip(mats1, mats2)))

    # 8. NO CUDA context was created by any of the above. The instrument is
    #    CPU-only under test and must leave the GPU untouched for the harness.
    ok('CUDA_VISIBLE_DEVICES is empty', os.environ.get('CUDA_VISIBLE_DEVICES') == '')
    ok('no CUDA context was initialised during --self-test',
       not torch.cuda.is_initialized())

    bad = [c for c in checks if not c[1]]
    for name, good, detail in checks:
        print(f"  [{'ok' if good else 'FAIL'}] {name}"
              + (f'  ({detail})' if detail else ''))
    print(f'\n  {len(checks) - len(bad)}/{len(checks)} checks passed')
    return not bad


def plan():
    """Print the GPU spec ladder this round exists to launch. Runs NOTHING --
    there are no measured numbers here, only the specs to sweep."""
    print('######## round 21 (H24) --plan (nothing executed) ########')
    print('  operator: o = shaped(a, mode, p, lam), a = m_hat/(sqrt(v_hat)+eps)')
    print('            src=a shapes Adam\'s update (hypothesis)')
    print('            src=m shapes the Nesterov blend  (== shape, wiring control)')
    print()
    print('  spec strings (sweep lr per arm; ashape:m must tie shape exactly):')
    for pexp in PLAN_EXPONENTS:
        pstr = f'{pexp:g}'
        print(f'    ashape:a:power:{pstr}:0        # hypothesis at p={pexp:g}')
    print('    ashape:m:power:-0.1:0        # WIRING CONTROL (== shape:power:-0.1:0)')
    print('    shape:power:-0.1:0           # reference (momentum-shaped optimum)')
    print('    muon                         # reference (Muon polar factor)')
    print('    adamw                        # reference (elementwise adaptivity)')
    print()
    print('  sweep the lr PER ARM (AGENTS.md); ashape:m must tie shape exactly,')
    print('  and every arm needs its own bracketed grid + >=3 seeds. Run one arm:')
    print('    python experiments/train.py --spec ashape:a:power:-0.1:0 --lr 0.01')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--plan', action='store_true',
                    help='print the GPU spec ladder (runs nothing)')
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if a.plan:
        plan()
        return
    ap.print_help()


if __name__ == '__main__':
    main()
