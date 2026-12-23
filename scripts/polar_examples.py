"""CPU controls for the polar-factor proposition and the worked example.

Run with the repository's PyTorch dependency. No training or corpus is used.
"""
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from steepest.optim import Muon


def polar(x):
    u, _, vt = torch.linalg.svd(x, full_matrices=False)
    return u @ vt


def first_update(g, factored):
    """Apply the actual FP32 update, then undo its rate and shape multiplier."""
    w = torch.zeros_like(g, dtype=torch.float32, requires_grad=True)
    kw = dict(variant="vsplit", vsplit_part="r1") if factored else dict(variant="shape")
    opt = Muon([w], lr=0.012, momentum=0.95, nesterov=True, weight_decay=0.0,
               mode="power", p=0.0, lam_scale=0.0, **kw)
    w.grad = g.float().clone()
    opt.step()
    return -w.detach().double() / (0.012 * math.sqrt(max(1, g.size(0)/g.size(1))))


def check_case(g, l, r, expected):
    """Check independently the subspace condition, symmetry, and polar equality."""
    q = polar(g)
    y = torch.diag(g.new_tensor(l)) @ g @ torch.diag(g.new_tensor(r))
    k = q.T @ y
    actual = (torch.linalg.norm(y - q @ k) < 1e-10,
              torch.linalg.norm(k - k.T) < 1e-10,
              torch.linalg.norm(polar(y) - q) < 1e-10)
    if tuple(map(bool, actual)) != expected:
        raise ValueError(f"unexpected invariance test {actual} for {g}")


def main():
    torch.set_num_threads(1)
    g = torch.tensor([[1., 1.], [0., 1.]], dtype=torch.float64)
    v = g.square()
    d = (v.mean(dim=1, keepdim=True)*v.mean(dim=0, keepdim=True)/v.mean()).sqrt()
    f = g/d
    a = 2*math.sqrt(2)
    p = g.new_tensor([[2., 1.], [-1., 2.]])/math.sqrt(5)
    q = g.new_tensor([[a, 1.], [-1., a]])/3
    for x, y in [(polar(g), p), (polar(f), q)]:
        torch.testing.assert_close(x, y, rtol=0, atol=1e-12)
    for use_factor, x in [(False, g), (True, g/(d+1e-8))]:
        torch.testing.assert_close(first_update(g, use_factor), polar(x), rtol=0, atol=2e-6)
    # Positive diagonal scaling can preserve the full polar factor, change it
    # within a fixed space, or change the range while keeping Q^T Y symmetric.
    sym = g.new_tensor([[2., 1.], [1., 2.]])
    check_case(sym, [2, 1], [2, 1], (True, True, True))
    check_case(sym, [2, 1], [1, 1], (True, False, False))
    tall = g.new_tensor([[1., 0.], [0., 1.], [1., 0.]])
    check_case(tall, [2, 3, 1], [1, 1], (False, True, False))
    check_case(tall, [2, 3, 2], [1, 1], (True, True, True))
    # A connected projector graph for which the row scaling is nonconstant.
    tall = g.new_tensor([[1., 0.], [0., 2.], [1., 2.]])
    proj = polar(tall) @ polar(tall).T
    if not torch.all(proj.abs() > 1e-10):
        raise ValueError("graph control lost an edge")
    check_case(tall, [2, 1, 3], [1, 1], (False, False, False))
    print("VERIFIED analytic example, FP32 optimizer steps and polar invariance controls on CPU.")


if __name__ == "__main__":
    main()
