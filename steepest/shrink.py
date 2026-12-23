"""Shrinkage-regularized polar factor without an SVD.

    P_lam(M) = M (M^T M + lam^2 I)^{-1/2}   <->   f(sigma) = sigma/sqrt(sigma^2+lam^2)

lam = 0 gives the exact polar factor (Muon's target); lam > 0 damps singular
directions at or below the noise floor.

Computed on the Gram matrix rather than on M. Normally that is a bad idea in
bf16 because it squares the condition number -- but the lam ridge bounds
cond(A) <= (smax^2+lam^2)/lam^2, so the shrinkage is exactly what makes the
cheap route stable. One big matmul in, one medium matmul out, with the
iteration confined to the small r x r factor.

The __main__ benchmark that used to live here now lives in
experiments/polar_bench.py.
"""
import torch


def invsqrt_coupled(A, steps=8):
    """Newton-Schulz coupled iteration: Z -> A^{-1/2}.

    Y_{k+1} = Y_k (3I - Z_k Y_k)/2 ,  Z_{k+1} = (3I - Z_k Y_k)/2 Z_k
    with Y_0 = A, Z_0 = I. Converges when the spectrum of A lies in (0,2);
    rate is set by cond(A).

    Scaling uses the Frobenius norm, which upper-bounds the spectral norm and
    costs O(r^2). (Using ord=2 here would run an SVD and dominate the cost.)
    """
    r = A.size(0)
    eye = torch.eye(r, device=A.device, dtype=A.dtype)
    nrm = A.norm() + 1e-20
    Y = A / nrm
    Z = eye.clone()
    for _ in range(steps):
        T = 0.5 * (3.0 * eye - Z @ Y)
        Y = Y @ T
        Z = T @ Z
    return Z / nrm.sqrt()


def polar_shrink(M, lam=0.0, steps=8):
    G, tr = (M.T, True) if M.size(0) > M.size(1) else (M, False)
    Gb = G.bfloat16()
    A = (Gb @ Gb.T).float()
    r = A.size(0)
    if lam is not None and (not torch.is_tensor(lam) or lam.numel() == 1):
        if torch.is_tensor(lam) or lam > 0:
            A = A + (lam * lam) * torch.eye(r, device=A.device, dtype=A.dtype)
    Y = invsqrt_coupled(A, steps).bfloat16()
    X = Y @ Gb
    return (X.T if tr else X).to(M.dtype)


def polar_shrink_ref(M, lam=0.0):
    U, S, Vh = torch.linalg.svd(M.float(), full_matrices=False)
    f = S / torch.sqrt(S * S + lam * lam) if lam > 0 else torch.ones_like(S)
    return (U * f) @ Vh
