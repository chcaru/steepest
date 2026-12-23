# Reading the saved results

Start with the [paper](../paper/manuscript.md), [text audit](publication-audit.txt)
and [reproduction guide](../paper/reproduce.md). The public release includes
the full source files used in the audit, including rows outside the paper.
Only the named cohorts were reanalyzed. The ledgers have different schemas
and the code evolved during the research.

| File | Role |
| --- | --- |
| [publication-audit.json](publication-audit.json) | Recomputed results, seed-level values, source hashes, selections and sensitivity checks |
| [ledger.jsonl](ledger.jsonl) | Main ledger, including round 21 and the earlier budgeted comparisons |
| [ledger_h70.jsonl](ledger_h70.jsonl) | Later studies, including metric memory and deadbands |
| [clean_bracket_muon.json](clean_bracket_muon.json), [clean_bracket_champ.json](clean_bracket_champ.json) | Deterministic single-seed rate searches for the two practical configurations |
| [clean_headline_seeds.json](clean_headline_seeds.json) | Two additional pairs with limited metadata |
| [h138_grade.txt](h138_grade.txt), [h139_grade.txt](h139_grade.txt) | No completed GPU measurements in the registered follow-up |

Use one-based source line numbers from the audit. Differences in evaluation
draw, budget, model, batch or missing metadata can invalidate pooling.
The historical notes below concern the initial round only.

## Schema

One JSON object per line. Round-00 rows carry:

| field | meaning |
|---|---|
| `round` | which round the run belongs to |
| `harness` | model/corpus/batch shorthand, e.g. `gpt-6L-384d-6h-text8-char-seq256-bs48` |
| `device` | GPU the run was measured on; wall-clock numbers are not comparable across devices |
| `spec` | optimizer spec string as passed to `--opt` (e.g. `muon`, `adamw`, `shrink:0.5:0`, `tr:1.5`) |
| `lr` | peak learning rate |
| `seed` | RNG seed |
| `steps` | training steps |
| `val` | final validation loss (nats/char) |
| `wall` | seconds, or `null` if not recorded |
| `source` | present only on backfilled rows; absent means the row came from the harness directly |

New fields may be added; readers should tolerate heterogeneity.

## Initial round only

- The original round-00 ledger had 49 rows. The sweep harness wrote 44 and
  five were backfilled as described below. Later studies appended to it.

## Backfilled rows (provenance)

Five round-00 runs were executed outside the sweep harness and reported in the write-up without
ever reaching the ledger. They were recovered from the session log `final.log` and appended with
`source: "final.log-backfill"` so the discrepancy stays visible rather than being quietly
tidied away:

| spec | lr | seed | val |
|---|---|---|---|
| muon | 0.01 | 1 | 1.1597 |
| muon | 0.01 | 2 | 1.1564 |
| adamw | 0.001 | 1 | 1.2146 |
| adamw | 0.001 | 2 | 1.2161 |
| tr:3.0 | 0.02 | 0 | 2.6525 |

These rounded single-run losses are historical provenance only. They predate
the fixed validation draw used in the paper.

## Known gaps in the round-00 record

- Every `shrink:*` arm with `lambda > 0` has its best value at the **lowest lr tested**, so its
  optimum is unbracketed. These arms are untuned.
- Every `tr:*` arm is a single run at a single lr with no sweep, and the ledger does not record
  which of them were taken after the schedule bug was fixed.
- `wall` is `null` on backfilled rows.
