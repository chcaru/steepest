# Preconditioning Muon at the SVD limit

**Chris Caruso** · December 23, 2026 · Research note

## Abstract

Does scaling the input to Muon still matter when the optimizer computes the polar factor by singular value decomposition (SVD)? In a retrospective study of a 10.6M-parameter character model on text8, scaling by row and column statistics lowered validation loss in all five paired runs at 1,200 steps. The mean change was **−0.022466 nats per character** (paired SD 0.005394). Both sides used the same SVD routine and learning rate. A benefit in this comparison cannot require fixing a truncated Newton-Schulz iteration. In a separate 4,800-step experiment, the sign of the difference between instantaneous and averaged statistics depended on the learning rate. These exploratory results concern fixed training horizons. Whether the practical variant saves training time remains open.

![Three paired contrasts with seed differences and 95% intervals](figures/polar.svg)

*Figure 1. Validation loss after the change minus loss before it. Points represent paired seeds, slightly offset vertically. Diamonds and bars give means and 95% Student intervals. Negative values favor the second configuration. All three comparisons use 1,200 steps.*

## 1. Two ways to change an update

For a full-rank matrix M with thin SVD UΣVᵀ, write P(M) = UVᵀ. Muon [1] uses a short polynomial iteration to approximate this map. Scaling M first can make the iteration more accurate. It can also change which matrix the iteration is trying to reach [2]. The second effect has a simple illustration.

Take the symmetric matrix with rows (2, 1) and (1, 2). It is positive definite, so its polar factor is the identity. Double the first row. The polar factor now has rows (6, 1) and (−1, 6), divided by √37. Multiplying the scaled matrix on the left by the transpose of this factor gives a symmetric positive definite matrix, verifying the decomposition. Both factors are orthogonal. They send the same input in different directions.

The experiment asks whether a change of this kind is visible in validation loss when both optimizers use an SVD. The most informative comparison in Figure 1 is the middle row.

<!-- page -->

## 2. Holding the polar computation fixed

### Training setup

The model has 10,642,560 parameters, six pre-norm Transformer blocks, width 384, six heads, rotary position encoding, RMSNorm and SwiGLU. It predicts the next character on text8 [3]. Random length-256 windows come from the first 90 million characters, with 48 sequences per batch. Validation averages cross-entropy over 120 batches from positions [90M, 95M) with draw seed 20240115. Lower is better. Repeated use of this draw makes it a model-selection set.

The matrix optimizer acts on 24 hidden weight matrices. AdamW updates the remaining parameters at peak rate 0.003. The short runs used 5% warmup and cosine decay. For gradient G, the buffer update is B ← 0.95 B + 0.05 G, starting at zero. The polar operand is the Nesterov blend M = 0.05 G + 0.95 B using the updated buffer. Each matrix step carries the factor √max(1, output width / input width).

### Three inputs to the SVD

**Plain** uses M. **Full** divides M elementwise by √V + 10⁻⁸, where V is the bias-corrected exponential moving average (EMA) of squared gradients with decay 0.95. **Factored** replaces each V entry with its row mean times its column mean divided by the grand mean. Both scaled variants also divide M by the scalar (1 − 0.95ᵗ) at step t. Positive scalar multiplication leaves the mathematical polar factor unchanged. The implementation forms the full state before factoring, so this comparison measures information discarded by factorization.

All three use a float32 thin SVD, unit singular gains and a common Frobenius normalization at rate 0.012. “Exact” means SVD-based here. Finite precision and the choice of completion at rank deficiency still matter. The contextual NS5 baseline uses five bfloat16 quintic steps at 0.010. Its comparison changes rate, scale behavior and arithmetic along with the solver.

<!-- table polar -->
| Change | n | Mean | SD | 95% interval | Flip p |
| --- | ---: | ---: | ---: | ---: | ---: |
| NS5 to SVD | 5 | +0.000893 | 0.002406 | [-0.002094, +0.003880] | 0.5000 |
| SVD to factored | 5 | -0.022466 | 0.005394 | [-0.029162, -0.015770] | 0.0625 |
| Factored to full | 10 | -0.003223 | 0.003325 | [-0.005601, -0.000845] | 0.0195 |
<!-- end polar -->

*Table 1. MEASURED on an RTX 5090, VERIFIED by reanalysis. Each row reports the mean and sample SD of seed differences in nats per character. Flip p enumerates all two-sided sign flips of those differences.*

At 1,200 steps, mean loss was 1.160619 for plain SVD and 1.138154 for factored SVD. Even the smallest paired reduction was 0.013098. The contextual NS5 contrast spans zero and provides little evidence about the benefit of changing the solver alone.

The first two rows use seeds 0–4. Five NS5 repeats at seed 0 contribute one average. Removing seed 0 from the factored comparison gives −0.022332 (SD 0.006218, n = 4). The full metric lowers loss in seven of ten pairs on seeds 0–9. For the later five pairs alone the change is −0.003008 (SD 0.004068), with an interval spanning zero. The rows overlap and cannot be added as independent estimates.

<!-- page -->

## 3. Averaging can change the sign

A different experiment asks how much history a preconditioner should use. Here the solver is NS5, the statistic comes from **squared Nesterov momentum**, and the factored matrix is raised elementwise to power 0.75 before division. These choices differ from Table 1. The instantaneous arm uses the current square. The EMA arm uses its bias-corrected exponential average with decay 0.95. Both maintain the same first-moment buffer.

![Four seed trajectories for the effect of metric memory across the rate grid](figures/memory.svg)

*Figure 2. Each thin line follows one seed across the four measured rates. The heavier line connects paired means. The horizontal axis is logarithmic. Connecting segments only show which observations belong together.*

<!-- table memory -->
| Rate | Instant | EMA | Mean change | SD | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.003 | 1.012611 | 1.013999 | +0.001388 | 0.001302 | [-0.000683, +0.003460] |
| 0.0045 | 1.004849 | 1.003701 | -0.001149 | 0.000640 | [-0.002167, -0.000130] |
| 0.006 | 1.002853 | 1.000178 | -0.002674 | 0.000326 | [-0.003193, -0.002156] |
| 0.012 | 1.007074 | 1.006111 | -0.000963 | 0.000603 | [-0.001923, -0.000003] |
<!-- end memory -->

*Table 2. MEASURED at 4,800 steps, VERIFIED from all 32 runs in this grid. Instant and EMA are mean losses. The other columns summarize EMA minus instant on the same four seeds (2500–2503) at each rate.*

At 0.003 the EMA arm had higher loss in four of four pairs. At each higher rate it had lower loss in four of four pairs. Both arms reached their lowest observed mean at the same interior grid point, 0.006. Reporting only that point would hide the sign change. The four rates reuse the same seeds, so these are four trajectories through the grid.

We can measure the interaction directly. For each seed, subtract the EMA effect at 0.003 from its effect at 0.006. All four differences are negative, with mean −0.004063 and SD 0.001077. These rates were chosen after inspecting the grid and give the largest observed change. This is a descriptive contrast.

The narrow interval at 0.006 measures agreement across these seeds. With four pairs, even complete sign agreement gives a two-sided sign-flip p of 0.125. The ordering invites a test of the interaction on fresh seeds. It cannot distinguish reduced estimation noise from lag or a change in effective update scale.

<!-- page -->

## 4. What remains unresolved

### Suppressing small fluctuations

A proposed explanation for the memory result was that rapid fluctuations in the divisor harm optimization. A follow-up held a divisor entry at its last accepted value until the absolute log change exceeded a threshold. All thresholds used the same EMA control with decay 0.98, rate 0.006 and 4,800 steps. Three seeds (4300–4302) gave the first three rows below. Every interval includes zero. The proposed distinction between jitter and total variation remains unresolved.

<!-- table checks -->
| Change | Mean | SD | 95% interval |
| --- | ---: | ---: | ---: |
| Deadband 0.01 | +0.000272 | 0.000403 | [-0.000729, +0.001272] |
| Deadband 0.03 | +0.000439 | 0.000262 | [-0.000213, +0.001091] |
| Deadband 0.1 | +0.000274 | 0.000167 | [-0.000140, +0.000688] |
| Candidate vs. Muon | -0.004239 | 0.001837 | [-0.008802, +0.000324] |
<!-- end checks -->

*Table 3. VERIFIED reanalysis of historical measurements, three paired seeds per row. Deadband changes are relative to the same control. The last row is a separate 9,600-step comparison with different settings and seeds.*

### The longer run and the cost of the update

The 9,600-step candidate combines momentum-square averaging at decay 0.98, a factored divisor with exponent 0.75 refreshed every 32 steps, and four quintic iterations. The comparator is five-step Muon. Both use matrix weight decay 0.05 and linear decay after warmup. Peak matrix and auxiliary rates are (0.006, 0.006) for the candidate and (0.009, 0.012) for Muon. This is a comparison of two configurations with several simultaneous changes.

The mean change across seeds 5300–5302 is −0.004239. With two degrees of freedom, the two-sided t test gives p = 0.05725. Seed 5300 helped choose the rates. Dropping it leaves two differences, −0.002397 and −0.006070. On the tuning seed, recorded training took 665.091 seconds for the candidate and 598.148 for Muon. The other two records lack timings and complete configuration fields. No time saving can be calculated from this comparison.

### An observer that changed the optimizer

A diagnostic enabled the option `snr0.25` to collect a gradient-square buffer. The same option changes the divisor. A CPU control reproduces the trajectory change and checks that a replacement observer preserves model, optimizer and random-generator state on a small synthetic example. The original probe cannot characterize the unmodified candidate.

Two registered GPU stages would check the observer and compare warmed training at 240 seconds per configuration on eight fresh seed pairs after separate tuning. The device failed the idle check before the first worker started. **UNVERIFIED.** Neither stage produced measurements. The proposed budget describes the design only.

<!-- page -->

## 5. Interpretation and prior work

Jordan [1] introduced the practical quintic used here. SWAN [4] applies row normalization and whitening to raw gradients. MuonEq [2, Eq. 5] explicitly “separates finite-step orthogonalization error from preprocessing bias.” Muon² [5, §§3.5–3.6] studies full and factored gradient second moments and discusses “richer historical information” as a possible source of benefit. Polar Express [6] optimizes the polynomial approximation itself. Huang [7, Fig. 3] compares polynomial updates with an explicit SVD during GPT-2 Small training. These precedents motivate a narrower question about changing the input while holding the solver fixed.

The same-rate SVD comparison shows a difference in the absence of a truncated iteration. It leaves room for conditioning to help a polynomial implementation. There is no full factorial comparison here that would quantify how much of a practical optimizer’s gain comes from each route. Likewise, an interval containing zero for the NS5 comparison does not establish equivalence.

### Inference and reproduction

Each interval is the paired mean plus or minus the two-sided 95% Student critical value for n − 1 degrees of freedom times SD / √n, using tabulated critical values rounded to three decimals. This assumes approximately normal independent seed differences. Enumerating signs assumes symmetry under the null. Its smallest possible two-sided p with five pairs is 0.0625. Neither procedure accounts for selection across many experiments and rates. The short SVD comparisons use selected fixed rates with much thinner coverage away from them.

The [companion repository](https://github.com/chcaru/steepest) includes the training code, source rows, a row-level audit and the scalar proof. The 4,800-step ledger has sparse configuration metadata. Its setup and parts of the longer comparison rely on driver defaults and contemporary records. The reported checks recompute saved results. Fresh training, independent data, larger models and a time-matched test are still needed for broader conclusions.

### References

[1] K. Jordan. [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/). 2024, Fig. 4.

[2] D. Chang et al. [MuonEq: Balancing Before Orthogonalization with Lightweight Equilibration](https://arxiv.org/abs/2603.28254v2). 2026.

[3] M. Mahoney. [Text compression benchmark and text8 corpus](https://www.mattmahoney.net/dc/textdata.html). Dataset description.

[4] C. Ma et al. [SWAN: SGD with Normalization and Whitening Enables Stateless LLM Training](https://arxiv.org/abs/2412.13148v3). 2025 revision.

[5] Z. Liu et al. [Muon²: Boosting Muon via Adaptive Second-Moment Preconditioning](https://arxiv.org/abs/2604.09967v3). 2026.

[6] N. Amsel et al. [The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932v5). 2026 revision.

[7] H. Huang. [How Much Orthogonalization Does Muon Need?](https://arxiv.org/abs/2606.00371v1) 2026.

[8] v-code01. [muonspectral](https://github.com/v-code01/muonspectral). Public code and analysis of the quintic’s four-cycle.

<!-- page -->

## Appendix. A certificate for the four-cycle

For Jordan’s coefficients [1], one iteration acts on a normalized singular value s by the scalar map below in real arithmetic. Since p(1) = 0.701, the iteration cannot converge to 1. Nonconvergence is discussed in Polar Express [6]. The four-cycle is also reported by muonspectral [8]. Here is a short, reproducible proof of local attraction and least period.

> p(s) = 3.4445 s − 4.7750 s³ + 2.0315 s⁵

![The five-step scalar map and four distinct successive values on the limiting orbit](figures/quintic.svg)

*Figure 3. Left, the actual fivefold composition over positive inputs down to 0.0001. Right, four successive points on the attracting orbit, repeated for clarity. Five iterations need not reach the orbit, particularly for small inputs.*

### A return map that contracts

Use the exact decimal coefficients a, b, c above. On a positive interval [l, u], the derivative has lower bound a + 3b u² + 5c l⁴ and upper bound a + 3b l² + 5c u⁴. Each pair of bounds excludes zero on the first four intervals below. Monotonicity therefore lets us propagate endpoints, rounding the images outwards to a grid of 10⁻¹⁴ with integer arithmetic.

<!-- table cycle -->
| Iterations | Lower endpoint | Upper endpoint |
| --- | ---: | ---: |
| 0 | 0.68191931000000 | 0.68191933000000 |
| 1 | 1.13426763100130 | 1.13426765140906 |
| 2 | 0.75291619658748 | 0.75291623388533 |
| 3 | 1.04690700562221 | 1.04690705828386 |
| 4 | 0.68191931949330 | 0.68191932234940 |
<!-- end cycle -->

*Table 4. VERIFIED rational enclosures of successive images of the initial interval. Each row encloses the image of the entire preceding row.*

The fourth image lies strictly inside the starting interval. The product of the four absolute derivative bounds is below 0.143, so the fourth iterate is a contraction there. It has a unique attracting fixed point in that interval. The first four intervals are pairwise disjoint, forcing least period four under p. The same calculation certifies entry from 1/2 after 35 iterations. This local result makes no assertion about every starting value, bfloat16 dynamics, or which optimizer minimizes loss.
