"""H70: RC's own exponent was tuned at the horizon that lies.

THE ARGUMENT. This session established, across three independent stages, that a
1,200-step measurement and a 4,800-step measurement are not the same quantity:

    stage  intervention          1,200      4,800
    H64    momentum beta=0.9   -0.01028   -0.00176
    H66    exponent p=-0.5     -0.00286   -0.00178
    H69    proj x3             -0.00474   +0.00158

Every static per-layer rescaling that looked good at 1,200 steps shrank or
reversed by 4,800, because a static rescaling is a reparameterisation of the
learning-rate schedule and the cosine decay absorbs it.

**RC's exponent alpha was chosen at 1,200 steps.** R38-J swept
`eqns:m:inst:<alpha>` over six exponents at 1,200 and kept 0.75, with alpha =
0.875 the nearest challenger at -0.0011 -- inside the noise band at that
horizon, so it was declined. That decision was made with the instrument this
session has just shown to be misleading, and alpha is NOT a static rescaling: it
sets how hard the update is rotated, which is the one kind of change the schedule
demonstrably cannot absorb (RC's own gain is 1.12x at every horizon out to
19,200).

So the question is narrow and answerable: **does the optimal equilibration
exponent move with the horizon?** If it rises, RC has been mistuned for long
runs since round 28, and correcting it is a durable improvement to the
candidate at zero cost -- no new operator, no extra state, one constant.

R38-J ALSO MEASURED THE INTERACTION THAT MAKES THIS PLAUSIBLE. At lr = 0.006
larger exponents were punished (alpha = 1.0 cost +0.0103) and at lr = 0.018 they
were rewarded (alpha = 1.0 gained -0.0048): "stronger equilibration buys a larger
usable step". The optimal lr FALLS as the horizon grows (0.012 at 1,200 and
2,400, 0.006 at 4,800 and 9,600). Those two facts together predict the alpha
optimum should move DOWN with horizon, not up -- which is a real prediction that
can be wrong, and is registered as such below.

DESIGN. 4 exponents x 2 lrs x 4 seeds at 4,800 steps = 32 runs. The lr grid is
{0.006, 0.012} because the horizon study measured RC's 4,800-step optimum at
0.006 with 0.012 adjacent; alpha and lr interact, so both are swept.
Seeds 2500-2503, fresh.

    python experiments/round_39_h70.py
"""
import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from steepest.train import run  # noqa: E402

LEDGER = os.path.join(REPO, "results", "ledger_h70.jsonl")

ALPHAS = [0.75, 0.875, 1.0, 0.625]     # incumbent first
LRS = [0.006, 0.012]
SEEDS = [2500, 2501, 2502, 2503]
STEPS = 4800

ap = argparse.ArgumentParser()
ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
ap.add_argument("--specs", nargs="+", default=None,
                help="explicit specs, overriding --alphas. Used by H71 to "
                     "re-test the statistic's MEMORY at a horizon where a "
                     "slow-to-adapt estimator is not automatically penalised.")
ap.add_argument("--lrs", type=float, nargs="+", default=LRS)
ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
ap.add_argument("--steps", type=int, default=STEPS)
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

specs = args.specs if args.specs else [f"eqns:m:inst:{a:g}" for a in args.alphas]
plan = [(lr, seed, s)
        for lr in args.lrs for seed in args.seeds for s in specs]

t0 = time.time()
print(f"H70 alpha at {args.steps} steps: {len(plan)} runs", flush=True)
if args.dry_run:
    for lr, seed, spec in plan:
        print(f"  {spec:<24} lr={lr:<8} seed={seed}")
    raise SystemExit(0)

for i, (lr, seed, spec) in enumerate(plan, 1):
    rec = run(spec, lr, lr_a=3e-3, steps=args.steps, seed=seed,
              log=LEDGER, quiet=True, extra={"study": "round39-h70"})
    print(f"[{i:3d}/{len(plan)}] {spec:<24} lr={lr:<8} seed={seed} "
          f"val={rec['val']:.4f} wall={rec.get('wall', 0):.1f}s "
          f"elapsed={time.time() - t0:.0f}s", flush=True)
print(f"done {len(plan)} runs in {time.time() - t0:.0f}s", flush=True)
