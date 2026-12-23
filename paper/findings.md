# What changed my reading of Muon

[Paper](manuscript.md) · [PDF](../output/pdf/steepest.pdf) · [Reproduction guide](reproduce.md) · [Audit](../results/publication-audit.txt)

The project began with a broad question about why Muon sometimes outperforms AdamW. The most useful result came from making that question smaller. If preconditioning helps because it makes a short numerical approximation easier, **how much of the effect should we still see after replacing that approximation with an SVD?**

## What survives the SVD

Imagine giving the same matrix to two solvers. One approximates its polar factor in five iterations. The other computes it with a singular value decomposition. Now keep the second solver and change the input by scaling rows and columns. These are different interventions. In the second, the polar factor itself can rotate. The [paper](manuscript.md) works through an example with a two-by-two matrix.

**MEASURED historically and VERIFIED by reanalysis.** Unless a row specifies otherwise, the setting below is a 10,642,560-parameter character Transformer on text8, six layers, width 384, six heads, batch 48 and sequence length 256. Loss is validation cross-entropy in nats per character. Each change subtracts the original loss from the new loss. SD means sample standard deviation across seed differences.

| Change at 1,200 steps | Mean | SD | Pairs | What the data support |
| --- | ---: | ---: | ---: | --- |
| Five-step Muon to plain SVD | +0.000893 | 0.002406 | 5 | Unresolved. Precision and rate also changed. |
| Plain SVD to factored input, same SVD | −0.022466 | 0.005394 | 5 | All five pairs had lower loss with scaling. |
| Factored to full second moment, same SVD | −0.003223 | 0.003325 | 10 | Seven pairs had lower loss with the full matrix. |

The **middle row** is the cleanest comparison. Both configurations use the same learning rate of 0.012, update normalization and SVD implementation. There is no five-step approximation to repair. The input changes, and so does training. A finite-iteration explanation alone cannot account for this observation. The experiment leaves open why the new direction helps and whether the same effect would survive at much larger scale.

The small third row matters too. Row and column averages discard information. A ten-seed comparison detects a residual under both the paired t interval and the descriptive sign-flip check (p = 0.0195). The later five seeds in isolation give a 95% interval of [−0.008059, +0.002043]. Historical selection and seed reuse make independent confirmation worthwhile.

## When memory helps

Here “memory” means averaging the statistic used to scale the momentum. Both configurations already use momentum. This experiment uses five polynomial iterations, squared momentum statistics and a scaling exponent of 0.75. It asks a separate question from the SVD experiment.

![The four-rate comparison of current and averaged metrics](figures/memory.svg)

At 4,800 steps and rate 0.003, all four seed differences went against averaging (mean +0.001388, SD 0.001302). At 0.006, both configurations reached their best measured mean and the differences all went the other way (mean −0.002674, SD 0.000326). The other two rates also favored averaging in all four pairs. These are the same four seeds throughout. Counting them as sixteen independent tests would inflate the evidence.

The mechanism remains open. An experiment designed to suppress small fluctuations in the scaling factors produced three intervals containing zero. Another diagnostic changed the optimizer to collect the quantity it wanted to observe. The [CPU control](../scripts/publication_tests.py) catches that mistake. The replacement observer still awaits a valid GPU comparison.

## The quintic has a four-cycle

![Five-step scalar transform alongside the attracting four-cycle](figures/quintic.svg)

**VERIFIED for the real polynomial.** The scalar iteration in this implementation can settle into the repeating sequence 0.681919 → 1.134268 → 0.752916 → 1.046907 → back to the start. Alternating low and high values can look like a two-cycle. The two low values differ, as do the two high values.

The [certificate](../scripts/cycle_certificate.py) encloses all four images using rational arithmetic. It proves that the fourth iterate contracts a small interval into its interior and that the four successive intervals are disjoint. This gives a local result. A five-step training update can stop far from this orbit, particularly on small singular values. [Other work](sources.md) reports the cycle too.

## What the clock changes

A question about the direction of a step can be studied at fixed steps. A claim about how fast one reaches a given loss requires a time or compute budget. The difference is visible even in the early Muon and AdamW comparisons.

**MEASURED and VERIFIED descriptive rows.** These use the same model, sequence length, corpus and fixed validation draw on an RTX 5090. The batch and nominal training budget vary. Values are loss mean ± SD across seeds for the named configurations, with actual recorded time ranges in parentheses.

| Batch and budget | Seeds per arm | AdamW at 0.001 | Five-step Muon |
| --- | ---: | --- | --- |
| 48, 32 seconds | 6 | 1.115862 ± 0.008252 (31.91–32.05 s) | 1.152657 ± 0.003461 at 0.010 (31.55–32.40 s) |
| 384, 120 seconds | 4 | 1.090914 ± 0.006095 (120.83–125.94 s) | 1.021335 ± 0.003645 at 0.020 (120.33–125.63 s) |

The ordering reverses. Batch size, budget, number of training examples and rate selection all changed. The smaller setting has only one rate per arm on this evaluation draw. In the larger one, only seeds 2–5 explicitly record the auxiliary rate for both arms. This table uses those four and excludes earlier rows with missing metadata. Time was calibrated and actual durations differ. These observations do not isolate a batch-size effect or establish an optimizer ranking.

**UNVERIFIED at equal time.** The later practical candidate recorded a mean difference of −0.004239 (SD 0.001837) against Muon at 9,600 steps on three seeds. Its 95% interval includes zero. One seed was used to tune both configurations and the candidate took longer on that seed. The proposed [equal-time test](../prereg/h139.json) stopped before the first training job. The [grade file](../results/h139_grade.txt) records all four predictions as ungraded.

## What would change the conclusion

A clean next experiment would cross two inputs (plain and factored) with two solvers (SVD and five-step Muon), keep explicit controls for update scale and rate, and reserve fresh seeds for the interaction. That would estimate how the effect of scaling depends on the solver. A separate comparison at equal training time would answer whether the practical implementation is useful. Those are distinct questions, and neither can be settled by a more precise estimate of the same five pairs.
