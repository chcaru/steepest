# steepest

**When Preconditioning Changes Muon’s Polar Factor**

Chris Caruso · December 23, 2026 · [alphaXiv preprint](https://www.alphaxiv.org/abs/2612.preconditioning-muon-polar-factor) · [DOI 10.83249/nspf-zr43](https://doi.org/10.83249/nspf-zr43)

[Preprint (PDF)](output/pdf/steepest-preprint.pdf) · [LaTeX source](paper/latex) · [Standalone LaTeX ZIP](https://github.com/chcaru/steepest/releases/download/v1.1.0/steepest-latex.zip) · [Findings](paper/findings.md)

Muon turns a momentum matrix into an approximately orthogonal update. Scaling the rows and columns first can help the approximation. It can also change the direction of the update even when the solver is exact. This repository tests the second possibility in a small language model.

**MEASURED on text8, VERIFIED from saved runs.** With the same SVD solver and learning rate on both sides, row and column preconditioning lowered validation loss in all five seed pairs. The mean change was **−0.022466 nats per character** (paired SD 0.005394, 95% Student interval [−0.029162, −0.015770]). The model has 10.6M parameters. Each run used 1,200 steps, 48 sequences of 256 characters per step and an RTX 5090.

![Validation loss differences for the solver, factored input and full input comparisons](paper/figures/polar.svg)

Orange points are individual seeds. Diamonds and bars show the mean and 95% interval. The middle row holds the solver and rate fixed. The first row also changes learning rate and precision. The last row includes five additional seeds.

The [preprint](output/pdf/steepest-preprint.pdf) gives a criterion for when two-sided scaling preserves the polar factor. It also compares the three SVD configurations on the same five seeds. On each seed, moving from plain to factored scaling had a larger absolute effect on loss than moving from factored to full scaling. Appendix A lists all the observations.

**Scope.** This is a retrospective analysis of historical experiments. At five pairs the smallest two-sided sign-flip p is 0.0625. The registered equal-time test stopped before training began. Whether the practical variant saves time remains open.

The [original research note](paper/manuscript.md) and its [PDF](output/pdf/steepest.pdf) use the same training data and remain available in [v1.0.0](https://github.com/chcaru/steepest/releases/tag/v1.0.0).

## Other findings

- [Averaging changes sign across the learning-rate grid](paper/findings.md#when-memory-helps). Four seeds tell the same story at each of four rates.
- [A local proof of a four-cycle](paper/findings.md#the-quintic-has-a-four-cycle). Exact rational intervals explain what repeated applications of Muon’s quintic can converge to.
- [Why the compute comparison is open](paper/findings.md#what-the-clock-changes). The note distinguishes the cost of SVD, an earlier AdamW comparison and an unconfirmed practical variant.

## Verify in a clean checkout

Run from the repository root with Python 3.12. These checks use the standard library, the saved measurements and the polynomial in this repository. They need no GPU, corpus download or package installation.

```sh
python -B scripts/publication_audit.py --check
python -B scripts/cycle_certificate.py
python -B paper/tables.py
python -B paper/preprint.py
```

The [machine-readable audit](results/publication-audit.json) includes source hashes, row numbers, seed-level losses and uncertainty. The [LaTeX guide](paper/latex/README.md) explains how to typeset the preprint, regenerate the figures and run the [polar decomposition checks](scripts/polar_examples.py). The [reproduction guide](paper/reproduce.md) gives the exact optimizer specifications and limits of the training record for the original note. The [source review](paper/sources.md) explains how the observations relate to prior work.

## About this release

The public edition contains the paper, relevant experiments, shared PyTorch implementation, source ledgers and validation scripts. Historical comments in the code describe intermediate hypotheses. Use the paper and audit for conclusions. Data files for training and model checkpoints are excluded.

Chris Caruso. *When Preconditioning Changes Muon’s Polar Factor*. alphaXiv, 2026. [BibTeX](paper/latex/citation.bib) · [Citation metadata](CITATION.cff) · [MIT license](LICENSE)

The research question and approach were developed collaboratively with AI. Codex and Claude Code worked on the original experiments. AI tools handled literature review, experiment code and analysis. Codex drafted and typeset the preprint and checked the saved measurements.
