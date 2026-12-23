# Reproducing the research note

The quickest reproduction starts with the recorded validation losses. No training command is part of the default check. Use the [versioned release](https://github.com/chcaru/steepest/releases/tag/v1.0.0) to recover the original inputs if you have appended new runs to your checkout.

## Check the published numbers

Run these commands at the repository root with Python 3.12. They require only the standard library.

```sh
python -B scripts/publication_audit.py --check
python -B scripts/cycle_certificate.py
python -B paper/tables.py
python -B experiments/publication_campaign.py --plan
```

The [audit](../scripts/publication_audit.py) selects the runs, collapses repeated measurements within seed, computes paired differences and checks both saved outputs. It hashes the full UTF-8 sources with line endings normalized to LF, including the final newline where present. Changing a value, reordering rows or appending an unrelated run changes the hash. A successful check reproduces the summary from these files. It cannot authenticate the software or the GPU that produced a historical row.

The [certificate](../scripts/cycle_certificate.py) reads the actual quintic coefficients from the Python syntax tree, bounds its derivative with rational arithmetic and verifies contraction and least period four. The [table check](tables.py) rebuilds all four manuscript tables in memory. The PDF build consumes the same checked data.

The last command previews the historical follow-up design. It reads no training data. Only an explicit preflight or training attempt needs a sealed Git checkout, a corpus and its cache.

## Trace a result to its seeds

The [JSON audit](../results/publication-audit.json) records one-based line numbers under `selected_lines`, the exact specs, repeat counts and which metadata fields were present. Arrays of values and differences follow increasing seed order. A negative difference means the second configuration recorded lower validation loss. The [text report](../results/publication-audit.txt) gives the small-sample intervals and sign-flip checks.

| Paper | Input and selector | Seeds | Peak matrix rates |
| --- | --- | --- | --- |
| Table 1, NS5 and plain SVD | [Main ledger](../results/ledger.jsonl), `round21-ashape`, `muon` and `shape:power:0:0` | 0–4 | 0.010 and 0.012 |
| Table 1, plain and factored SVD | Same study, `shape:power:0:0` and `vsplit:r1:power:0:0` | 0–4 | Both 0.012 |
| Table 1, factored and full SVD | Same study, `vsplit:r1:power:0:0` and `ashape:a:power:0:0` | 0–9 | Both 0.012 |
| Table 2, instantaneous and averaged | [Second ledger](../results/ledger_h70.jsonl), `round39-h70`, `eqns:m:inst:0.75` and `eqns:m:ema:0.75` | 2500–2503 | Both 0.003, 0.0045, 0.006 and 0.012 |
| Table 3, deadbands | Same study, `b2:0.98:eqns:m:ema:0.75` with and without `db:0.01:`, `db:0.03:` or `db:0.1:` prefix | 4300–4302 | All 0.006 |
| Table 3, practical comparison | [Muon search](../results/clean_bracket_muon.json), [candidate search](../results/clean_bracket_champ.json) and [extra seeds](../results/clean_headline_seeds.json) | 5300–5302 | 0.009 and 0.006 |
| Table 4 | [Scalar polynomial](../steepest/polar.py), decimal coefficients interpreted exactly | Deterministic | No training |

For example, the plain SVD rows in Table 1 are lines 638–642 and the matching factored rows are 632 and 664–667. Subtract the first set from the second set in seed order. The matched-step runs in the two ledgers require the tag `fixed20240115x120`. The separate practical comparison lacks row-level evaluation tags. Its settings are reconstructed from [the driver](../experiments/clean_bracket.py) and the experimental record.

### Selection and provenance

- **Table 1** used 1,200 steps. The shared 0.012 rate is a fixed intervention. Seed 0 was used for exploration. Plain SVD has neighboring 0.006 and 0.024 observations only on that seed. Factored SVD has five seeds at 0.006 and only seed 0 at 0.003 and 0.024. Full SVD has only seed 0 away from 0.012. The study has no second rate for the NS5 control. None of this establishes a comparison of fully optimized arms.
- **Table 2** used 4,800 steps. All 32 cells are present. Each arm has its own observed minimum at the same interior rate. The four-seed interaction in the paper subtracts each seed’s EMA difference at 0.003 from its difference at 0.006. These rates were selected retrospectively. The saved rows contain no device, batch, schedule, auxiliary rate or architecture fields. The [driver](../experiments/round_39_h70.py) and training defaults supply context. The deadband follow-up uses the same record format.
- **Table 3** combines two distinct studies for presentation. The practical variant at 9,600 steps is `wd:0.05:mp:32:b2:0.98:eqns:m:ema:0.75:ns4` against `wd:0.05:muon`. The tuning seed used deterministic math attention and linear decay. Additional rows contain only arm, seed, rate and loss. Missing fields remain unknown. Treat the three-seed estimate as exploratory.
- **Time-budget context** in [Findings](findings.md) is separate from the matched-step paper tables. In `cheap`, the six selected seeds lack an explicit auxiliary rate. In `compute`, the note keeps only seeds 2–5 with explicit auxiliary rates in both arms. This differs intentionally from pooling those rows with older rows by seed. Never combine live-generator and fixed-draw validation results.

## Optional checks against the implementation

Install the repository’s [training dependencies](../requirements.txt) in an isolated environment. The checks below run on CPU. Run them outside any time-budgeted experiment.

```sh
python -m pip install -r requirements.txt
python -B scripts/publication_tests.py
python -B scripts/ashape_wiring.py
python -B scripts/vsplit_wiring.py
python -B scripts/eqns_wiring.py
python -B experiments/round_21_ashape.py --self-test
python -B scripts/prereg.py --check prereg/h138.json prereg/h139.json
python -B scripts/prereg.py --grader h138 results/h138_grade.txt
python -B scripts/prereg.py --grader h139 results/h139_grade.txt
```

The tests exercise optimizer dispatch, nonzero updates, statistical failure cases and observer controls. The [original probe](../experiments/h134_snr_probe.py) is withdrawn. Its replacement is [here](../experiments/h138_probe.py). The [observation](../prereg/h138.json) and [equal-time](../prereg/h139.json) records describe an expired experiment window. The device failed the idle check before training. Grader correspondence verifies that every registered prediction remains accounted for, including ungraded ones. Neither file is a completed GPU result.

## Optional training

The [model](../steepest/model.py), [optimizer](../steepest/optim.py) and [training loop](../steepest/train.py) are included. The historical hardware was an RTX 5090. The original baseline environment used PyTorch 2.11.0+cu128. Individual runs do not all record library versions or code revisions. Expect numerical differences on a new installation.

The corpus is distributed separately by [Matt Mahoney](https://www.mattmahoney.net/dc/textdata.html). The uncompressed text8 file checked for this release has SHA-256 `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7`. Put it in `data/text8`, pass `--corpus`, set `STEEPEST_CORPUS` or explicitly request the download. The first command below provisions data only. The second runs a single example on CUDA and writes to a separate ledger.

```sh
python experiments/train.py --corpus data/text8 --download --steps 0
python experiments/train.py --corpus data/text8 --spec vsplit:r1:power:0:0 --lr 0.012 --lr-aux 0.003 --steps 1200 --seed 0 --ledger runs/example.jsonl
```

A single run is a wiring check. To design a new comparison, pre-register the statistic, threshold, direction and seeds, verify the record with `scripts/prereg.py`, interleave runs with [sweep_order.py](../experiments/sweep_order.py), bracket each arm’s rates separately and isolate any timed training. The original experiment scripts preserve historical procedures, including drivers that can start training immediately.

## Rebuild the paper

The only additional packages are for typesetting and fonts. Build from a clean copy of the release.

```sh
python -m pip install -r paper/requirements.txt
python -B paper/build.py
```

This writes [the PDF](../output/pdf/steepest.pdf) and three vector figures. The Markdown manuscript is the source. When deliberately revising the data, review changes to the source rows before using `python -B scripts/publication_audit.py --write` and `python -B paper/tables.py --write`. Then check the prose, which is edited separately.
