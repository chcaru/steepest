# Where this work fits

This is a focused source review for [the research note](manuscript.md), checked December 23, 2026. The arXiv links below identify the versions consulted. Titles and authors were checked against their abstract pages. The relevant passages were read in the papers themselves. The comparisons in the note use this repository’s training runs throughout.

## The polar target can change

[MuonEq v2](https://arxiv.org/abs/2603.28254v2) explicitly distinguishes the two effects that motivated our SVD control. [Equation 5 and the discussion in §3.3](https://arxiv.org/html/2603.28254v2) say the bound “separates finite-step orthogonalization error from preprocessing bias.” Its second term measures how far the two exact polar factors move apart. That term can persist when the approximation is exact. A norm bound alone cannot predict whether the resulting update will improve validation loss.

[Muon² v3](https://arxiv.org/abs/2604.09967v3) puts adaptive gradient second moments before orthogonalization. [Sections 3.5–3.6 and Algorithm 2](https://arxiv.org/html/2604.09967v3) discuss “richer historical information” and give a factorized version of the preconditioner. The short SVD study controls the solver while changing the second-moment representation. The longer memory comparison uses squared momentum, so it is an adjacent experiment with a different statistic.

[SWAN v3](https://arxiv.org/abs/2412.13148v3) provides an earlier example of composing normalization and whitening. Its [method](https://arxiv.org/html/2412.13148v3) “applies a row-wise normalization on the gradient matrix” in the first operation. It uses the current gradient directly. The training comparisons in this note use a Nesterov blend.

## Approximation quality and dynamics

[Keller Jordan’s Muon article](https://kellerjordan.github.io/posts/muon/) gives the quintic coefficients and plots the iterated map in Figure 4. [Polar Express v5](https://arxiv.org/abs/2505.16932v5) studies polynomial design and [discusses nonconvergence of Jordan’s scheme](https://arxiv.org/html/2505.16932v5). The [muonspectral repository](https://github.com/v-code01/muonspectral) also describes a “period-4 attractor” for these coefficients. Our appendix supplies a checkable rational enclosure. There is no priority claim for the phenomenon.

[Huang](https://arxiv.org/abs/2606.00371v1) already compares polynomial methods with an explicit SVD in training. The [Figure 3 caption](https://arxiv.org/html/2606.00371v1) reports that “the explicit FP32 SVD polar factor does not improve over the strongest approximate Newton–Schulz updates.” Its scale and tuning differ from ours. Our primary contrast instead uses an SVD on both sides.

The [text8 description and published checksum](https://www.mattmahoney.net/dc/textdata.html) document the corpus. Only measurements are included here. The corpus must be provided separately.

## Scope of the search

This review used full-text literature retrieval and web search. Retrieval snippets were used for discovery. The interpretation above is tied to the linked primary sources. It does not establish that a particular ablation is unprecedented. Examples of the search queries are preserved below.

```text
"Muon" "exact polar" preconditioning second moment equilibration whitening before orthogonalization SVD
Muon preconditioning conditioning NS exact SVD polar factor effect MuonEq Muon² second moment momentum memory
Muon quintic period four Newton Schulz 4-cycle
Muon optimizer "4-cycle" quintic iteration polar period attractor orbit Jordan
Muon "preconditioning" "exact polar" factor MuonEq Adam preconditioner SVD exact loss optimizer
```
