"""steepest: an experimental testbed for the Muon optimizer.

Muon orthogonalizes momentum -- its update is the polar factor U V^T of the
momentum matrix, computed by a Newton-Schulz iteration. This package collects
the small shared layer the round-00 experiments already duplicated; it is not a
training framework.

Modules:
    polar   polar-factor kernels and spectral shaping helpers
    shrink  Gram-route regularized polar factor (coupled inverse-sqrt iteration)
    optim   the faithful Muon optimizer plus experimental variants
    model   small pre-norm / RMSNorm / RoPE / SwiGLU GPT
    data    text8 char-level corpus resolution, download, cache, and batching
    train   training driver and optimizer-spec parser
"""
