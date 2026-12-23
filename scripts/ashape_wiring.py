"""Wiring control for H24's `ashape:<src>:<mode>:<p>:<lam>` operator.

H24 (docs/research-program.md) makes exactly one control load-bearing:

    "Wiring control (must pass before any arm is believed). The same code
     path with the input switched back to `m` must reproduce shape:power:p
     BIT FOR BIT. If it does not, every number from this round is
     meaningless."

steepest/train.py repeats it at the `ashape:` branch, and the reason is on
the record twice: the F8 dispatch bug and round 00's defect 2 both shipped a
spec string that parsed cleanly and ran the wrong operator. A spec that
parses is not evidence that the intended operator ran.

WHY THIS FILE EXISTS. `experiments/round_21_ashape.py --self-test` asserts
the control, but it lives under experiments/, it compares the trained
PARAMETERS only, and it covers p in {-0.1, 0, 0.9} at two non-square shapes
and one `shrink` cell. This is the scripts/-side regression test and it
tightens the artefact under comparison:

  * It compares the UPDATE TENSORS -- every `shaped()` return, in order, one
    per parameter per step -- as well as the parameters they are added to.
    The update is the thing the claim is about; the parameter is one `add_`
    downstream of it.
  * It compares BIT PATTERNS, not `torch.equal`. Two reasons, both measured:
    `torch.equal` returns False for a NaN against its own bit-identical
    copy (so a degenerate cell would report a fake wiring failure), and
    `torch.allclose` returns True one ulp apart (so allclose cannot
    discharge a bit-for-bit claim at all). Both are pinned in teeth().
  * It covers `power` at p in {-0.1, 0, 1}, `nsgain` at all three orderings,
    the two LAM_IN_SIGMA_UNITS modes where the lam rescale is replicated in
    _ashape rather than shared with _orth, `flat`, and `nshump` (which is
    the only mode that touches the optimizer's shared hump tally); three
    shapes (tall, wide, square); and three dtypes.
  * It drives both the kwargs path (Muon directly) and the SPEC-STRING path
    (train.build_opt), because the dispatch is what has failed here before.
  * It carries its own falsifiers: a mutation case that nudges the ashape
    output by one ulp and requires this suite to report FAIL, and a
    src='a' != src='m' guard so the control cannot pass by the flag being
    ignored.

CPU ONLY. CUDA is disabled before torch is imported and the last check
asserts no context was ever created -- training runs own the GPU here.

results/ledger.jsonl IS NEVER OPENED. Note the deliberate absence of a
"ledger unchanged" guard of the h50_grade_tests.py kind: the ledger is
appended to by whatever run is in flight, so its size and mtime move for
reasons that are not this script, and asserting on them would produce a
fake failure.

Run:  python scripts/ashape_wiring.py     (2.2 s MEASURED, CPU)
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import steepest.optim as optim  # noqa: E402
import steepest.train as train  # noqa: E402
from steepest.optim import Muon  # noqa: E402

# Tall, wide and square. `shaped` renormalises by sqrt(min(shape)) and the
# apply path scales by sqrt(max(1, dout/din)), so a transpose bug is a real
# failure mode and one orientation alone cannot see it.
SHAPES = ((24, 16), (16, 24), (20, 20))
NSTEPS = 6
LR = 0.3
MOM = 0.95

# (mode, p, lam). The first three are H24's own grid; the rest widen it to
# every branch of `shaped` whose parameters reach it through the two paths
# under comparison.
FULL_MODES = (
    ('power', -0.1, 0.0),      # H24's interior optimum
    ('power', 0.0, 0.0),       # exact polar / Muon's target
    ('power', 1.0, 0.0),       # the raw end of the family
    ('nsgain', 5.0, 0.0),      # NS5's own gain order
    ('nsgain', 5.0, 1.0),      # order-preserving rearrangement
    ('nsgain', 5.0, 2.0),      # order-reversing rearrangement
    ('shrink', 0.0, 0.5),      # LAM_IN_SIGMA_UNITS: lam rescaled by ||x||_F
    ('floorpow', -0.25, 0.5),  # LAM_IN_SIGMA_UNITS, negative exponent
    ('flat', 1.0, 0.0),
    ('nshump', -1.0, 0.0),     # touches the shared HumpTally
)
# float64 and bfloat16 exist to probe the one asymmetry in the source: _orth
# hands `shaped` the raw `u`, _ashape hands it `u.float()`. `shaped` floats
# its input as its first statement, so the decomposed matrix is the same --
# but that is an argument, and this is the measurement of it.
ALT_MODES = FULL_MODES[:4] + (FULL_MODES[6],)

FAILS = []
NCHECKS = [0]
REC = []
NUDGE = [False]
_REAL_SHAPED = optim.shaped


def check(label, ok, detail=''):
    NCHECKS[0] += 1
    print(f'[{"PASS" if ok else "FAIL"}] {label}'
          + (f'  ({detail})' if detail else ''))
    if not ok:
        FAILS.append(label)


def bits(t):
    """The raw bytes of a tensor.

    Bit-for-bit is the claim, so bits are what get compared. `torch.equal`
    is elementwise `==`, which is False for a NaN against a bit-identical
    copy of itself -- see the zero-momentum case, where both paths agree
    exactly and both produce NaN.
    """
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def bit_equal(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(bits(a), bits(b)))


def first_diff(a, b):
    """(index, value_a, value_b, |a-b|) for the first differing element."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return f'dtype/shape {a.dtype}{tuple(a.shape)} vs ' \
               f'{b.dtype}{tuple(b.shape)}'
    d = (bits(a) != bits(b)).reshape(-1)
    if not bool(d.any()):
        return 'no differing element'
    k = int(d.nonzero()[0]) // (bits(a).numel() // max(a.numel(), 1))
    fa = float(a.reshape(-1)[k].double())
    fb = float(b.reshape(-1)[k].double())
    return f'first diff at flat[{k}]: {fa!r} vs {fb!r}, |d|={abs(fa - fb):.3e}'


def same_arg(x, y):
    if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
        return (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
                and bit_equal(x, y))
    return type(x) is type(y) and x == y


def _nudge(t):
    """One ulp on the largest-magnitude element -- the smallest possible real
    difference, and one that `torch.allclose` cannot see."""
    out = t.clone()
    f = out.reshape(-1)
    i = int(f.abs().argmax())
    f[i] = torch.nextafter(f[i], torch.tensor(float('inf'), dtype=f.dtype))
    return out


def _tap(*args, **kw):
    """`optim.shaped` with a tap on it: same call, same result, recorded.

    Both arms run through this identical wrapper, so it cannot introduce an
    asymmetry; it only makes the operator's input, its scalar arguments and
    its output available for comparison instead of the parameter three
    operations downstream.
    """
    out = _REAL_SHAPED(*args, **kw)
    if NUDGE[0]:
        out = _nudge(out)
    REC.append(dict(x=args[0].detach().clone(), rest=args[1:],
                    out=out.detach().clone()))
    return out


optim.shaped = _tap


class FakeModel:
    """A param_groups() carrier, so build_opt can be exercised without
    standing up a real GPT (and without a CUDA context)."""

    def __init__(self, mats, others):
        self._m, self._o = mats, others

    def param_groups(self):
        return self._m, self._o


def grad_stream(seed=4321, n=NSTEPS):
    """A fixed, ill-conditioned gradient stream in float64.

    Anisotropic along BOTH axes so the spectrum is spread and the gain curve
    has something to act on; an isotropic stream would make several modes
    near-no-ops and the comparison would pass vacuously.
    """
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        step = []
        for s in SHAPES:
            x = torch.randn(s, generator=g, dtype=torch.float64)
            x *= torch.logspace(0, -2, s[0], dtype=torch.float64)[:, None]
            x *= torch.logspace(0, -1.5, s[1], dtype=torch.float64)[None, :]
            step.append(x)
        out.append(step)
    return out


def run_kw(kw, grads, dtype=torch.float32, seed=11):
    """Run one arm over `grads` through the shipped Muon.step()."""
    global REC
    REC = []
    g0 = torch.Generator().manual_seed(seed)
    ps = []
    for s in SHAPES:
        w = torch.randn(s, generator=g0, dtype=torch.float64) * 0.02
        ps.append(torch.nn.Parameter(w.to(dtype)))
    opt = Muon(ps, lr=LR, momentum=MOM, nesterov=True, weight_decay=0.0,
               **kw)
    for step in grads:
        for p, g in zip(ps, step):
            p.grad = g.clone().to(dtype)
        opt.step()
    return dict(w=[p.detach().clone() for p in ps], rec=list(REC),
                hump=opt.hump_stats())


def run_spec(spec, grads, dtype=torch.float32, seed=11):
    """Same, but built by train.build_opt from the SPEC STRING -- the path
    where a dispatch bug lives."""
    global REC
    REC = []
    g0 = torch.Generator().manual_seed(seed)
    mats = []
    for s in SHAPES:
        w = torch.randn(s, generator=g0, dtype=torch.float64) * 0.02
        mats.append(torch.nn.Parameter(w.to(dtype)))
    other = [torch.nn.Parameter(torch.randn(8, generator=g0).to(dtype))]
    main, aux = train.build_opt(spec, FakeModel(mats, other), LR, 3e-3)
    for step in grads:
        for p, g in zip(mats, step):
            p.grad = g.clone().to(dtype)
        main.step()
    return dict(w=[p.detach().clone() for p in mats], rec=list(REC),
                opt=main, aux=aux)


def compare(tag, ref, got, want_x=True, nsteps=NSTEPS):
    """Assert two arms agree bit for bit on every update, and on the
    parameters. `want_x` also asserts the matrix handed to `shaped` matches
    after its own `.float()` -- which is the matrix actually decomposed."""
    r1, r2 = ref['rec'], got['rec']
    n = len(SHAPES) * nsteps
    if len(r1) != n or len(r2) != n:
        check(f'{tag}: shaped() called once per matrix per step', False,
              f'{len(r1)} and {len(r2)}, expected {n} each')
        return
    bad_out = bad_arg = bad_x = None
    for k, (a, b) in enumerate(zip(r1, r2)):
        if bad_out is None and not bit_equal(a['out'], b['out']):
            bad_out = f'call {k}/{n}: ' + first_diff(a['out'], b['out'])
        if bad_arg is None and not all(same_arg(u, v) for u, v
                                       in zip(a['rest'], b['rest'])):
            bad_arg = f'call {k}/{n}: {a["rest"]!r} vs {b["rest"]!r}'
        if (want_x and bad_x is None
                and not bit_equal(a['x'].float(), b['x'].float())):
            bad_x = f'call {k}/{n}: ' + first_diff(a['x'].float(),
                                                   b['x'].float())
    check(f'{tag}: every update tensor bit-identical ({n} updates)',
          bad_out is None, bad_out or '')
    check(f'{tag}: mode/p/lam reaching shaped() identical',
          bad_arg is None, bad_arg or '')
    if want_x:
        check(f'{tag}: decomposed matrix identical', bad_x is None,
              bad_x or '')
    bad_w = None
    for a, b in zip(ref['w'], got['w']):
        if bad_w is None and not bit_equal(a, b):
            bad_w = first_diff(a, b)
    check(f'{tag}: final parameters bit-identical', bad_w is None,
          bad_w or '')


def teeth(grads):
    """A control that cannot fail is not a control."""
    a = torch.tensor([1.0])
    b = torch.nextafter(a, torch.tensor(float('inf')))
    check('teeth: a 1-ulp pair IS torch.allclose', bool(torch.allclose(a, b)),
          f'{float(a[0])!r} vs {float(b[0])!r}')
    check('teeth: a 1-ulp pair is NOT bit_equal, so allclose-but-not-equal '
          'grades as FAILURE', not bit_equal(a, b))
    nan = torch.tensor([float('nan')])
    check('teeth: torch.equal(NaN, NaN) is False -- why bits are compared',
          not torch.equal(nan, nan.clone()))
    check('teeth: bit_equal(NaN, NaN) is True', bit_equal(nan, nan.clone()))

    base = dict(mode='power', p=-0.1, lam_scale=0.0)
    ref = run_kw(dict(variant='shape', **base), grads)
    NUDGE[0] = True
    try:
        mut = run_kw(dict(variant='ashape', ashape_src='m', **base), grads)
    finally:
        NUDGE[0] = False
    seen = [(x, y) for x, y in zip(ref['rec'], mut['rec'])
            if not bit_equal(x['out'], y['out'])]
    close = all(torch.allclose(x['out'], y['out'])
                for x, y in zip(ref['rec'], mut['rec']))
    check('teeth: a 1-ulp mutation of the ashape update is DETECTED',
          bool(seen), f'{len(seen)} of {len(ref["rec"])} updates differ')
    check('teeth: that same mutation passes torch.allclose -- allclose '
          'cannot discharge this claim', close)
    pw = [1 for x, y in zip(ref['w'], mut['w']) if not bit_equal(x, y)]
    check('teeth: the mutation also reaches the parameters',
          bool(pw), f'{len(pw)} of {len(ref["w"])} parameters differ')


def main():
    grads = grad_stream()
    print('=== 0. the control can fail ===')
    teeth(grads)

    print('\n=== 1. WIRING CONTROL: ashape:m == shape, float32 ===')
    for mode, p, lam in FULL_MODES:
        base = dict(mode=mode, p=p, lam_scale=lam)
        ref = run_kw(dict(variant='shape', **base), grads)
        got = run_kw(dict(variant='ashape', ashape_src='m', **base), grads)
        compare(f'{mode}:{p:g}:{lam:g}', ref, got)
        if ref['hump'] is not None or got['hump'] is not None:
            check(f'{mode}:{p:g}:{lam:g}: hump tally identical',
                  ref['hump'] == got['hump'],
                  f'{ref["hump"]} vs {got["hump"]}')

    print('\n=== 2. the same, at float64 and bfloat16 ===')
    for dt in (torch.float64, torch.bfloat16):
        for mode, p, lam in ALT_MODES:
            base = dict(mode=mode, p=p, lam_scale=lam)
            ref = run_kw(dict(variant='shape', **base), grads, dtype=dt)
            got = run_kw(dict(variant='ashape', ashape_src='m', **base),
                         grads, dtype=dt)
            compare(f'{str(dt).split(".")[-1]} {mode}:{p:g}:{lam:g}',
                    ref, got)

    print('\n=== 3. through the SPEC STRING (train.build_opt) ===')
    for mode, p, lam in FULL_MODES[:8]:
        a = f'shape:{mode}:{p:g}:{lam:g}'
        b = f'ashape:m:{mode}:{p:g}:{lam:g}'
        ref, got = run_spec(a, grads), run_spec(b, grads)
        g1 = ref['opt'].param_groups[0]
        g2 = got['opt'].param_groups[0]
        check(f'{a} / {b}: build_opt dispatches shape and ashape',
              g1['variant'] == 'shape' and g2['variant'] == 'ashape'
              and g2['ashape_src'] == 'm'
              and g1['mode'] == g2['mode'] == mode
              and g1['p'] == g2['p'] == p
              and g1['lam_scale'] == g2['lam_scale'] == lam,
              f"{g1['variant']}/{g2['variant']}")
        compare(f'{b}', ref, got)

    print('\n=== 4. the control is not vacuous ===')
    base = dict(mode='power', p=-0.1, lam_scale=0.0)
    am = run_kw(dict(variant='ashape', ashape_src='a', **base), grads)
    mm = run_kw(dict(variant='ashape', ashape_src='m', **base), grads)
    d = max(float((x['out'].double() - y['out'].double()).norm()
                  / y['out'].double().norm())
            for x, y in zip(am['rec'], mm['rec']))
    check('src=a and src=m produce DIFFERENT updates (the flag is read)',
          d > 1e-2, f'worst relative difference {d:.4f}')
    p0 = run_kw(dict(variant='shape', mode='power', p=0.0, lam_scale=0.0),
                grads)
    d2 = max(float((x['out'].double() - y['out'].double()).norm()
                   / y['out'].double().norm())
             for x, y in zip(mm['rec'], p0['rec']))
    check('p is live: power:-0.1 differs from power:0', d2 > 1e-3,
          f'relative difference {d2:.4f}')
    rep_a = run_kw(dict(variant='shape', **base), grads)
    rep_b = run_kw(dict(variant='shape', **base), grads)
    check('replicate control: the SAME arm run twice is bit-identical, so a '
          'pass here is not nondeterminism agreeing with itself',
          all(bit_equal(x['out'], y['out'])
              for x, y in zip(rep_a['rec'], rep_b['rec'])))

    print('\n=== 5. an illegal src must RAISE, not run ===')
    fm = FakeModel([torch.nn.Parameter(torch.randn(8, 8))],
                   [torch.nn.Parameter(torch.randn(8))])
    for bad in ('ashape:x:power:-0.1:0', 'ashape:A:power:0:0',
                'ashape:M:power:0:0', 'ashape::power:0:0',
                'ashape:am:power:0:0', 'ashape: m:power:0:0',
                'ashape:1:power:0:0', 'ashape:a:power:0',
                'ashape:a:power:0:0:0'):
        try:
            train.build_opt(bad, fm, 1e-2, 3e-3)
            check(f'build_opt rejects {bad!r}', False, 'no exception')
        except ValueError as exc:
            check(f'build_opt rejects {bad!r}', True,
                  str(exc).split('.')[0][:56])
    for good in ('ashape:a:power:-0.1:0', 'ashape:m:power:-0.1:0'):
        g = train.build_opt(good, fm, 1e-2, 3e-3)[0].param_groups[0]
        check(f'build_opt accepts {good!r}',
              g['variant'] == 'ashape'
              and g['ashape_src'] == good.split(':')[1])
    # The Muon constructor itself does NOT validate ashape_src -- _ashape
    # branches `if src == 'a' ... else`, so anything else takes the 'm' leg.
    # That is only safe if the fallback IS the 'm' leg; a typo that landed on
    # the HYPOTHESIS arm would be the F8 failure mode with the sign reversed.
    # This passes either way: reject, or fall back bit-exactly onto 'm'.
    try:
        odd = run_kw(dict(variant='ashape', ashape_src='ZZZ', **base), grads)
        same_m = all(bit_equal(x['out'], y['out'])
                     for x, y in zip(odd['rec'], mm['rec']))
        same_a = all(bit_equal(x['out'], y['out'])
                     for x, y in zip(odd['rec'], am['rec']))
        check('an unknown ashape_src at the LIBRARY layer is either '
              'rejected or falls back onto src=m, never onto src=a',
              same_m and not same_a,
              'not rejected; falls back to m' if same_m else 'RAN src=a')
    except (ValueError, KeyError) as exc:
        check('an unknown ashape_src at the LIBRARY layer is either '
              'rejected or falls back onto src=m, never onto src=a', True,
              f'rejected: {type(exc).__name__}')

    print('\n=== 6. degenerate input: both paths must still agree ===')
    zero = [[torch.zeros(s, dtype=torch.float64) for s in SHAPES]
            for _ in range(3)]
    for mode, p, lam in (('power', -0.1, 0.0), ('power', 0.0, 0.0)):
        base_z = dict(mode=mode, p=p, lam_scale=lam)
        ref = run_kw(dict(variant='shape', **base_z), zero)
        got = run_kw(dict(variant='ashape', ashape_src='m', **base_z), zero)
        compare(f'zero momentum {mode}:{p:g}', ref, got, nsteps=3)
        nan = sum(int(torch.isnan(r['out']).any()) for r in ref['rec'])
        if nan:
            print(f'       NOTE: shape:{mode}:{p:g}:{lam:g} emits an '
                  f'all-NaN update on a zero momentum ({nan}/'
                  f'{len(ref["rec"])} updates). Both paths do it '
                  f'identically, so it is not a wiring fault -- it is '
                  f'`ratio = S/S.max()` = 0/0 in shaped(), which '
                  f'POWER_RATIO_FLOOR cannot clamp because NaN survives '
                  f'clamp_min. Out of scope for H24; recorded, not fixed.')

    print('\n=== 7. the GPU was never touched ===')
    check('CUDA_VISIBLE_DEVICES is empty',
          os.environ.get('CUDA_VISIBLE_DEVICES') == '')
    check('no CUDA context was initialised', not torch.cuda.is_initialized())

    print()
    if FAILS:
        print(f'ASHAPE WIRING CONTROL FAILED: {len(FAILS)} of {NCHECKS[0]} '
              f'checks')
        for f in FAILS:
            print('  -', f)
        raise SystemExit(1)
    print(f'{NCHECKS[0]}/{NCHECKS[0]} checks passed. ashape:m:<mode>:<p>:<lam>'
          f' reproduces shape:<mode>:<p>:<lam> bit for bit -- every update '
          f'tensor,\nnot merely the parameters -- across '
          f'{len(FULL_MODES)} modes, {len(SHAPES)} shapes, 3 dtypes, both '
          f'the kwargs and the spec-string paths.')


if __name__ == '__main__':
    main()
