# When Preconditioning Changes Muon's Polar Factor

Chris Caruso · December 23, 2026 · [alphaXiv](https://www.alphaxiv.org/abs/2612.preconditioning-muon-polar-factor) · [DOI 10.83249/nspf-zr43](https://doi.org/10.83249/nspf-zr43)

Use [citation.bib](citation.bib) to cite this paper in another LaTeX project.

## Build the paper

Run these commands in the folder containing `main.tex`, or open that file as the main document in a LaTeX editor and choose pdfLaTeX.

```sh
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The second pass resolves the cross-references. The output is `main.pdf`. The references are in the manuscript. The three figures are vector PDFs. The six tables come from `data.tex`. These files suffice to compile the paper with a standard TeX installation including Latin Modern, AMS math and theorem packages, geometry, booktabs, graphicx, xcolor, microtype and hyperref.

## Reproduce the analysis

The [public repository](https://github.com/chcaru/steepest) contains the experiment code and measurement records. Use the [v1.1.0 release](https://github.com/chcaru/steepest/releases/tag/v1.1.0) for the matching source snapshot. The preprint reanalyzes the measurements in the [original research note](https://github.com/chcaru/steepest/releases/tag/v1.0.0). It adds the polar invariance criterion, first-step example and three-way comparison on the common seeds. It reports no new training runs.

From the root of the repository, use Python 3.12 for the following checks.

```sh
python -B scripts/publication_audit.py --check
python -B scripts/cycle_certificate.py
python -B paper/preprint.py
```

The last command verifies the generated table rows using the standard library. In Table 1 the direct full-minus-plain and five-pair full-minus-factored rows use just the shared seeds 0–4. The script verifies that the factored measurements are identical across both source comparisons before joining them. The ten-pair row includes the extra five seeds. Tables 4 and 5 expose the pairings. All differences are computed before rounding.

With the repository's PyTorch dependencies installed, `python -B scripts/polar_examples.py` checks Proposition 1 on small matrices and the two first-step updates against the actual optimizer on CPU. The rational certificate verifies Proposition 2. See the [reproduction guide](https://github.com/chcaru/steepest/blob/v1.1.0/paper/reproduce.md) for the original studies and the limits of the record.

With the optional packages in `paper/requirements.txt`, run `python -B paper/preprint.py --figures` to compare the vector files using the pinned renderer. Binary output can vary across environments. To rebuild the generated files deliberately, use `python -B paper/preprint.py --figures --write` and review the resulting changes before compiling.

The [source review](https://github.com/chcaru/steepest/blob/v1.1.0/paper/sources.md) documents the literature checks. The additional Adafactor and AdamW references in the preprint link to the [ICML paper](https://proceedings.mlr.press/v80/shazeer18a.html) and the [ICLR paper](https://openreview.net/pdf?id=Bkg6RiCqY7). Adafactor describes estimating second moments using “the per-row and per-column sums of these moving averages.” The preprint uses the same reconstruction while keeping the full state.

Codex drafted the manuscript and prepared the analysis and figures. Both Codex and Claude Code contributed to the historical experiments. The alphaXiv publication includes the stage-by-stage AI disclosure. See the repository's [MIT license](https://github.com/chcaru/steepest/blob/v1.1.0/LICENSE).
