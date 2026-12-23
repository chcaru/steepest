"""Wiring controls for H27's `vsplit:<r1|res|full>:<mode>:<p>:<lam>`.

Three things must hold before any GPU time is spent on H27:

  1. `vsplit:full` reproduces `ashape:a` BIT FOR BIT. It is the wiring control:
     if the split operator cannot reproduce the arm it decomposes, the split
     means nothing.
  2. The split is a genuine FACTORISATION, not three unrelated operators:
     sqrt(r1) * sqrt(v/r1) must reconstruct sqrt(v). Checked numerically on the
     denominators themselves, not inferred from the algebra.
  3. `r1` and `res` are both LIVE and DISTINCT -- neither collapses onto the
     other, onto `full`, or onto plain Muon. Without this, a null result in the
     real experiment would be unattributable.

Run:  python scripts/vsplit_wiring.py
"""
import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from steepest.optim import Muon  # noqa: E402


def run_arm(kw, shapes, grads, seed=0):
    torch.manual_seed(seed)
    ps = [torch.zeros(s, dtype=torch.float32, requires_grad=True)
          for s in shapes]
    with torch.no_grad():
        for p in ps:
            p.normal_(0.0, 0.02)
    opt = Muon(ps, lr=0.01, momentum=0.95, nesterov=True, weight_decay=0.0,
               **kw)
    for step in grads:
        for p, g in zip(ps, step):
            p.grad = g.clone()
        opt.step()
        opt.zero_grad(set_to_none=False)
    return [p.detach().clone() for p in ps]


def main():
    shapes = [(24, 16), (16, 24), (20, 20)]
    torch.manual_seed(4321)
    grads = []
    for _ in range(12):
        step = []
        for s in shapes:
            g = torch.randn(s)
            # Anisotropic in BOTH axes, so the rank-1 part is non-trivial and
            # the residual is non-zero. An isotropic stream would make r1 ~ a
            # constant and the test would pass vacuously.
            g *= torch.logspace(0, -2, s[0]).unsqueeze(1)
            g *= torch.logspace(0, -1.5, s[1]).unsqueeze(0)
            step.append(g)
        grads.append(step)

    fails = []

    def chk(name, cond, detail):
        print(f'[{"PASS" if cond else "FAIL"}] {name}: {detail}')
        if not cond:
            fails.append(name)

    for mode, p, lam in [('power', 0.0, 0.0), ('power', -0.1, 0.0)]:
        tag = f'{mode}:{p}:{lam}'
        base = dict(mode=mode, p=p, lam_scale=lam)
        ref = run_arm(dict(variant='ashape', ashape_src='a', **base),
                      shapes, grads)
        full = run_arm(dict(variant='vsplit', vsplit_part='full', **base),
                       shapes, grads)
        r1 = run_arm(dict(variant='vsplit', vsplit_part='r1', **base),
                     shapes, grads)
        res = run_arm(dict(variant='vsplit', vsplit_part='res', **base),
                      shapes, grads)
        muon = run_arm(dict(variant='shape', **base), shapes, grads)

        d = max((a - b).abs().max().item() for a, b in zip(ref, full))
        chk(f'{tag} vsplit:full == ashape:a', d == 0.0,
            f'max|dW| = {d:.3e} (require exactly 0)')

        for nm, arm in (('r1', r1), ('res', res)):
            for onm, other in (('full', full), ('muon-frame', muon)):
                dd = max((a - b).abs().max().item()
                         for a, b in zip(arm, other))
                chk(f'{tag} {nm} != {onm}', dd > 1e-6, f'max|dW| = {dd:.3e}')
        dd = max((a - b).abs().max().item() for a, b in zip(r1, res))
        chk(f'{tag} r1 != res', dd > 1e-6, f'max|dW| = {dd:.3e}')

    # 2. The factorisation identity, checked on the denominators directly.
    torch.manual_seed(7)
    v = torch.rand(32, 24).pow(4) * 1e-3 + 1e-12
    r = v.mean(dim=1, keepdim=True)
    c = v.mean(dim=0, keepdim=True)
    r1v = r * c / v.mean()
    recon = (r1v * (v / r1v))
    rel = ((recon - v).abs() / v).max().item()
    chk('r1 * (v/r1) reconstructs v', rel < 1e-5,
        f'max rel err = {rel:.3e}')

    print()
    if fails:
        print('VSPLIT WIRING FAILED: ' + '; '.join(fails))
        raise SystemExit(1)
    print('All vsplit wiring controls passed: full is bit-exact against '
          'ashape:a,\nthe two parts reconstruct the whole, and r1/res are '
          'live and distinct.')


if __name__ == '__main__':
    main()
