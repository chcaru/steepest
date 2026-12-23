# steepest

**What does preconditioning change if Muon already computes the polar factor by SVD?**

[Read the paper (PDF)](output/pdf/steepest.pdf) · [Web version](paper/manuscript.md) · [Findings](paper/findings.md) · [Reproduce the analysis](paper/reproduce.md)

Muon turns a momentum matrix into an approximately orthogonal update. Scaling the rows and columns first can help the approximation. It can also change the direction of the update even when the solver is exact. This repository tests the second possibility in a small language model.

**MEASURED on text8, VERIFIED from saved runs.** With the same SVD solver and learning rate on both sides, row and column preconditioning lowered validation loss in all five seed pairs. The mean change was **−0.022466 nats per character** (paired SD 0.005394, 95% Student interval [−0.029162, −0.015770]). The model has 10.6M parameters. Each run used 1,200 steps, 48 sequences of 256 characters per step and an RTX 5090.

![Validation loss differences for the solver, factored input and full input comparisons](paper/figures/polar.svg)

Orange points are individual seeds. Diamonds and bars show the mean and 95% interval. The middle row holds the solver and rate fixed. The first row also changes learning rate and precision. The last row includes five additional seeds.

**Scope.** This is an exploratory research note based on historical experiments. At five pairs the smallest two-sided sign-flip p is 0.0625. The work establishes neither a new optimizer family nor a time saving. The registered equal-time test stopped before training began.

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
```

The [machine-readable audit](results/publication-audit.json) includes source hashes, row numbers, seed-level losses and uncertainty. The [reproduction guide](paper/reproduce.md) gives the exact optimizer specifications, CPU controls, optional PDF build and limits of the training record. The [source review](paper/sources.md) explains how the observations relate to prior work.

## About this release

The public edition contains the paper, relevant experiments, shared PyTorch implementation, source ledgers and validation scripts. Historical comments in the code describe intermediate hypotheses. Use the paper and audit for conclusions. Data files for training and model checkpoints are excluded.

Chris Caruso. *Preconditioning Muon at the SVD limit*. Research note, 2026. [Citation metadata](CITATION.cff) · [MIT license](LICENSE)

Codex assisted with implementation, analysis, reference checking and manuscript preparation.
