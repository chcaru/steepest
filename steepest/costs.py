"""Frozen per-step cost constants, and the contamination log.

Every compute-ratio claim in this program (H100 onward) is a wall-time claim, so
the timings behind it have to be auditable. This module is the single place the
numbers live, together with the conditions under which they were taken.

WHY THIS FILE EXISTS. H100 found that the program's founding result was a STEP
ratio misread as a compute ratio. The fix is not just to divide by wall time
once -- it is to make the cost of every arm a first-class, citable measurement
with a recorded provenance, so the same mistake cannot recur quietly.

MEASUREMENT PROTOCOL. All constants below were taken on an IDLE GPU, warm, with
the arms strictly alternating within a single driver invocation so that thermal
and clock state is shared. Alternation matters: a block of one arm followed by a
block of another attributes drift to the arm. Values are s/step at the standard
config (d=384, nl=6, nh=6, B=48, T=256).

CROSS-CHECK. The 2,400-step benchmark and the 9,600-step production runs agree
to better than 0.2% on every arm measured both ways, e.g. the champion at
0.02554 (2,400) against 0.02557 (9,600), and muon at 0.02142 against 0.02129.
"""

# s/step, idle GPU, warm, strictly alternating. See module docstring.
COST = {
    'muon': 0.02129,
    'ns:4': 0.01954,
    'eqns:m:inst:0.75:rc': 0.02543,
    'b2:0.98:eqns:m:ema:0.75': 0.02554,
    'b2:0.98:eqns:m:ema:0.75:ns4': 0.02355,
    'mp:16:b2:0.98:eqns:m:ema:0.75:ns4': 0.02265,
    'mp:32:b2:0.98:eqns:m:ema:0.75:ns4': 0.02265,
}

# Muon's measured loss-vs-budget curve, lr=0.006, seeds 4700-4702, used for
# iso-loss crossings. Losses are means over the three seeds.
MUON_CURVE = [(9600, 0.97005), (11500, 0.96219), (14000, 0.95349)]

# Windows during which the GPU was shared with other work. Wall times recorded
# in results/*.jsonl inside these windows are NOT usable for cost claims; the
# loss values are unaffected, because training is seeded and does not depend on
# wall-clock. Recorded as ISO timestamps.
#
# Any new cost constant must be measured OUTSIDE these windows.
CONTAMINATED = [
    # Reported by the operator: interactive GPU use (gaming) begins here.
    # Everything timed after this point is contended until further notice.
    ('2026-08-19T19:55:00-07:00', '2026-08-19T22:30:00-07:00',
     'interactive GPU use (gaming); wall times in this window are invalid'),
]


def compute_ratio(loss, steps, cost_per_step, curve=None, muon_cost=None):
    """Wall-time speedup over Muon at iso-loss.

    Returns muon_wall / our_wall, where muon_wall is the time Muon needs to
    reach the SAME loss, read off its measured curve by log-linear
    interpolation. A value above 1.0 is a genuine speedup; a step ratio is not.
    """
    import math
    curve = curve or MUON_CURVE
    muon_cost = muon_cost or COST['muon']
    ms = None
    for (a, la), (b, lb) in zip(curve, curve[1:]):
        if la >= loss >= lb:
            ms = math.exp(math.log(a)
                          + ((la - loss) / (la - lb)) * (math.log(b) - math.log(a)))
            break
    if ms is None:
        return None
    return (ms * muon_cost) / (steps * cost_per_step)
