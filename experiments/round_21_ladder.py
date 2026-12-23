"""Round 21 ladder: H24's ashape family on the GPU.

Coarse lr ladder for the DECISIVE cell first. F31 established that p = 0 is
the only exponent a polynomial iteration computes natively and cheaply, so a
win at ashape:a:power:0 is deployable at Muon cost while a win that needs
p = -0.1 is another 15x-SVD curiosity. H24 therefore says run p = 0 first.

Nothing here is seeded beyond seed 0 on purpose: F30's expensive lesson was
to RESOLVE THE LADDER FULLY before spending seeds on it.
"""
import sys, os, pathlib
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from round_01 import go, DEFAULT_LEDGER  # noqa: E402

STUDY = 'round21-ashape'
RND = '21'

# A mistyped dry-run variable is silently a REAL RUN. STEEPEST_DRYRUN=1 does not
# match STEEPEST_DRY, so `ladder()` falls through to `go()` and trains. That
# happened on 2026-08-12: it put a second job on a GPU that H43 was holding and
# contaminated one of its cells (docs/h43-contamination-note.md). The failure is
# silent, expensive and hours long, and the fix is four lines.
_DRY_NEARMISS = ('STEEPEST_DRYRUN', 'STEEPEST_DRY_RUN', 'STEEPEST_DRYRUN_ONLY',
                 'STEEPEST_PLAN', 'DRY_RUN', 'DRYRUN')
if not os.environ.get('STEEPEST_DRY'):
    _set = [k for k in _DRY_NEARMISS if os.environ.get(k)]
    if _set:
        raise SystemExit(
            f'\n*** {", ".join(_set)} is set but STEEPEST_DRY is not.\n'
            '*** That is almost certainly a typo for the dry-run flag, and\n'
            '*** every stage in this file TRAINS. Refusing to start.\n'
            '*** The flag is:  $env:STEEPEST_DRY=1\n')


def ladder(spec, lrs, seeds=(0,), study=None, **shape):
    print(f"\n==== {spec} ====", flush=True)
    if os.environ.get('STEEPEST_DRY'):
        # Verify a stage's specs and grid without spending GPU on it. Every
        # spec is built for real, so a typo or an illegal token combination
        # raises here rather than an hour into the run.
        from steepest.train import build_opt

        class _S:
            def __init__(self):
                self.w = torch.nn.Parameter(torch.zeros(8, 8))
                self.b = torch.nn.Parameter(torch.zeros(8))

            def param_groups(self):
                return [self.w], [self.b]

        for lr in lrs:
            build_opt(spec, _S(), lr, 0.001)
            print(f"  DRY {spec:<28} lr={lr:<8} seeds={list(seeds)}",
                  flush=True)
        return
    for lr in lrs:
        go(spec, lr, DEFAULT_LEDGER, study or STUDY, list(seeds), rnd=RND,
           **shape)


def _dupe_stage_guard():
    """Refuse to run if any stage name appears twice in the dispatch chain.

    This file is one long `if which == ... elif which == ...` chain, so a
    second branch with the same name is UNREACHABLE -- Python takes the first
    match and never sees it. That happened: an obsolete `alphaseeds` (the
    alpha=0.75 seeding, long since run) sat ~310 lines below the live one
    (alpha=1.0), silently shadowed. Nothing failed, no output was wrong, and
    the only symptom would have been editing the dead copy and observing no
    effect -- which is exactly the kind of defect that costs a day.

    Parsing this file's own source is the honest check: it verifies the
    property in the artifact that actually runs, rather than trusting a list
    that has to be kept in sync by hand.
    """
    import re
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    names = re.findall(r"^\s*(?:el)?if which == '([^']+)':", src, re.M)
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        print('FATAL: duplicate stage name(s) in the dispatch chain: '
              f'{dupes}', file=sys.stderr)
        print('  A repeated `elif which ==` is dead code -- the first match '
              'wins and the rest never run.', file=sys.stderr)
        print('  Delete the obsolete branch (or rename it) before running '
              'anything.', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'p0'
    _dupe_stage_guard()
    if which == 'p0':
        # shaped() renormalises to ||o||_F = sqrt(r) regardless of input, so
        # the OUTPUT magnitude matches the shape family exactly and the lr
        # scale should be comparable. Muon's own optimum is 0.010, so bracket
        # generously around it rather than assuming.
        ladder('ashape:a:power:0:0', [0.003, 0.006, 0.012, 0.024])
    elif which == 'p0wide':
        ladder('ashape:a:power:0:0', [0.0008, 0.0015, 0.048])
    elif which == 'p0seeds':
        # The ladder bracketed cleanly at 0.012 (0.003 -> 1.1655, 0.006 ->
        # 1.1356, 0.012 -> 1.1321, 0.024 -> 1.1709). Seed 0 alone cannot carry
        # a headline this large, so spend seeds ONLY now that the optimum is
        # known to be interior (F30's rule).
        ladder('ashape:a:power:0:0', [0.012], seeds=(1, 2, 3, 4))
    elif which == 'pneg':
        # The only cell in this family with a novelty claim attached: 2602.04669
        # ships p >= 0 on the Adam update (its AdamZ IS ashape:a:power:0:0,
        # verified from their source), and its grid runs upward from 0. No lr
        # may be inherited from the p=0 rung -- F30 measures the optimising lr
        # moving ~1 decade per unit p.
        ladder('ashape:a:power:-0.1:0', [0.006, 0.012, 0.024])
    elif which == 'p1':
        # H24's renormalisation control: shaping Adam's update at p=1 is just
        # renormalising it, so this prices what Frobenius-pinning costs.
        ladder('ashape:a:power:1:0', [0.0015, 0.003, 0.006])
    elif which == 'rebase':
        # F35's mandated within-study re-baseline. `muon @ 0.01` sits in the
        # ledger FOUR times from four studies spanning 1.1574-1.1600, and
        # `shape:power:-0.1:0 @ 0.012` was measured back in round 04 -- so the
        # two numbers round 21 most wants to compare against are separated from
        # it by up to 17 rounds of possible harness drift. Re-measure both HERE,
        # in this study, so the headline is a within-study comparison.
        ladder('muon', [0.01], seeds=(0, 1, 2, 3, 4))
        ladder('shape:power:-0.1:0', [0.012], seeds=(0, 1, 2, 3, 4))
    elif which == 'determinism':
        # F35's deciding experiment for WHY the same seed gives different
        # answers. Same spec, same lr, same seed, four times back-to-back in
        # ONE session. Identical -> the spread is cross-study drift, and
        # re-baselining fixes it. Different -> the harness is nondeterministic
        # and every arm needs same-seed replicates, not just multiple seeds.
        # Cheap: muon is ~28 s/run.
        for _ in range(4):
            ladder('muon', [0.01], seeds=(0,))
    elif which == 'split':
        # H27: does the rank-1 (row/column) part of v carry F36's frame gain,
        # or does the elementwise residual? scripts/rank1_vhat.py measured the
        # rank-1 fit on REAL gradients at pooled R^2 = 0.91 log-optimal /
        # 0.89 in the deployable Adafactor form, so the split is real here.
        #
        # `full` is NOT re-run: it is bit-exact against ashape:a:power:0:0,
        # proven on CPU by scripts/vsplit_wiring.py, and that arm already has
        # n=5 in this study. So only the two new arms cost GPU time.
        #
        # Each arm gets its OWN three-point bracket. F30's rule: never inherit
        # an lr across a change of operator, and an arm only counts once its
        # optimum is interior.
        ladder('vsplit:r1:power:0:0', [0.006, 0.012, 0.024])
        ladder('vsplit:res:power:0:0', [0.006, 0.012, 0.024])
    elif which == 'splitlow':
        # `split` left vsplit:r1 UNBRACKETED: 0.006 -> 1.1345, 0.012 -> 1.1363,
        # 0.024 -> 1.1731, so the best rung is the bottom EDGE of the ladder and
        # F30's rule forbids reading an optimum off an edge. One rung below
        # decides it: if 0.003 is worse than 0.006 then 0.006 is interior and
        # the arm is comparable; if it is better the ladder has to keep walking
        # down. vsplit:full at 0.003 is 1.1655 (this study), a long way worse
        # than its 0.006, so the expectation is that this brackets -- but the
        # expectation is not the measurement.
        ladder('vsplit:r1:power:0:0', [0.003])
    elif which == 'svdmuon':
        # Discharges the operator confound sitting under F36's headline.
        # F36 compares ashape:a:power:0:0 (exact SVD, via shaped() ->
        # torch.linalg.svd) against `muon` (NS5). That is two changes at once:
        # the frame AND the polar operator. shape:power:0:0 is the exact-SVD
        # arm with MUON's frame, so it isolates the frame.
        #
        # No lr ladder is run because this arm's ladder is ALREADY fully
        # resolved in the ledger: 0.0015 -> 1.2490, 0.003 -> 1.1918,
        # 0.006 -> 1.1611, 0.010 -> ~1.1601 (n=5), 0.012 -> ~1.1600 (n=5).
        # The optimum is interior and flat across 0.010-0.012. 0.012 is chosen
        # to MATCH ashape's optimising lr; 0.010 is tied within noise in the
        # history, so the choice cannot be flattering either side. What those
        # rows cannot do is settle a within-study comparison -- they are from
        # round14-baseline / replicate-tail / round05-kaon, and F35's rule bans
        # comparing across studies. Hence n=5 here, in THIS study.
        ladder('shape:power:0:0', [0.012], seeds=(0, 1, 2, 3, 4))
    elif which == 'equil':
        # H28: does the equilibration need Adam's second moment, or any
        # memory at all? Four cells, each with its OWN bracket -- no lr is
        # inherited across a change of statistic.
        #
        # equil:g:ema is NOT run here: it is bit-exact against vsplit:r1
        # (max|dW| = 0, proven by scripts/equil_wiring.py), which already has
        # a bracket in this study. Re-running it would buy nothing but a
        # second sample of the harness noise.
        #
        # equil:m:inst is MuonEq (2603.28254) mode RC up to a positive scalar,
        # verified to 1.4e-15 in float64 against an independent transcription
        # of their Algorithm 2. It is published prior art being priced on this
        # harness -- and because shaped() takes an exact SVD, their stated
        # finite-step Newton-Schulz mechanism cannot be what produces any win.
        ladder('equil:g:inst:power:0:0', [0.003, 0.006, 0.012])
        ladder('equil:m:inst:power:0:0', [0.003, 0.006, 0.012])
        ladder('equil:m:ema:power:0:0', [0.003, 0.006, 0.012])
    elif which == 'splitseeds':
        # Bracketed, so seeds are now allowed (F30's rule). Full ladders,
        # seed 0, in this study:
        #   vsplit:r1   0.003 -> 1.1661   0.006 -> 1.1345*  0.012 -> 1.1363   0.024 -> 1.1731
        #   vsplit:res  0.006 -> 1.1644   0.012 -> 1.1632*  0.024 -> 1.2020
        #   vsplit:full 0.003 -> 1.1655   0.006 -> 1.1356   0.012 -> 1.1321*  0.024 -> 1.1709
        # Both new arms are interior at the starred lr, so each is seeded at
        # ITS OWN optimum -- r1 at 0.006, res at 0.012. Note r1 optimises a
        # full factor of 2 below full; `shaped()` renormalises every arm to
        # ||.||_F = sqrt(r), so that shift is NOT a magnitude effect and is
        # recorded as an open question rather than explained away.
        #
        # res is seeded too, even though at n=1 it is already WORSE than muon.
        # A negative result is what rules out the "both parts contribute"
        # branch of H27, and that branch cannot be closed on one seed.
        ladder('vsplit:r1:power:0:0', [0.006], seeds=(1, 2, 3, 4))
        ladder('vsplit:res:power:0:0', [0.012], seeds=(1, 2, 3, 4))
    elif which == 'equil024':
        # H28 cannot be READ yet: every cell above peaked at the 0.012 TOP
        # EDGE (g:inst 1.1378, m:inst 1.1368), so none of them is bracketed,
        # while the control (vsplit:r1 == equil:g:ema, bit-exact) IS bracketed
        # and optimises at 0.006. Comparing a bracketed arm against three
        # edge-limited ones would flatter the control by construction -- the
        # exact bracketing trap F40 caught on r1 itself.
        #
        # All three cells get the same fourth rung, including any that turn
        # out interior at 0.012, so no cell can be accused of having received
        # more search than another.
        ladder('equil:g:inst:power:0:0', [0.024])
        ladder('equil:m:inst:power:0:0', [0.024])
        ladder('equil:m:ema:power:0:0', [0.024])
    elif which == 'r1at012':
        # F40 caveat 2: the "82% of the frame gain is the rank-1 factor"
        # share is an ESTIMATE, because r1 is read at its argmin (0.006) and
        # full at its own (0.012). The adversarial verifier showed that at
        # MATCHED lr the head-to-head SEPARATES (+0.0066, t = 2.83 > 2.776),
        # which inverts F40's headline -- but it got there by applying r1's
        # seed-0 delta uniformly to seeds 1-4, an extrapolation. These four
        # runs replace that extrapolation with a measurement.
        ladder('vsplit:r1:power:0:0', [0.012], seeds=(1, 2, 3, 4))
    elif which == 'minstseeds':
        # H28's headline contrast, now that all four cells are bracketed with
        # interior optima (g:ema 0.006 -> 1.1345, m:ema 0.006 -> 1.1368,
        # m:inst 0.012 -> 1.1368, g:inst 0.012 -> 1.1378).
        #
        # The contrast that matters is `equil:g:ema` -- Adam's second moment,
        # n*m of persistent state, the statistic every published method in this
        # family uses -- against `equil:m:inst`, which keeps NO persistent
        # state at all and reads its row/column scales straight off the
        # momentum matrix Muon already maintains. If those do not separate,
        # the whole frame gain is available for free.
        #
        # m:ema is NOT the cheap cell despite the name: _equil stores `vm` as a
        # full zeros_like(m) matrix, so it costs the same n*m as Adam's v. Only
        # the `inst` cells are actually stateless. That is why m:inst, not
        # m:ema, is the one being seeded.
        #
        # 0.012 is m:inst's OWN argmin, and the `r1at012` stage gives g:ema
        # n = 5 at the same 0.012, so this supports BOTH a matched-lr
        # comparison and a best-vs-best one. F40's correction was that those
        # answer different questions and both must be reported.
        ladder('equil:m:inst:power:0:0', [0.012], seeds=(1, 2, 3, 4))
    elif which == 'alpha':
        # H30: sweep the equilibration exponent, the one free scalar on the
        # whole discovered effect.
        #
        # Run on m:inst because F42 measured it TIED with the full n*m Adam
        # arm (-0.0007, t = -0.38) while beating the Muon-frame control by
        # +0.0252 at t = 17.6. It is the cheapest cell and it loses nothing,
        # so it is the one worth characterising.
        #
        # Why this axis is worth GPU time: the published methods disagree
        # about alpha by 4x and NONE of them swept it. SWAN, SinkGD, MuonEq
        # and Muon^2 all sit at 1/2 (inherited from Adam's square root);
        # MALT (2608.05088) sits at 1/8, which its own text says is "adopted
        # from the corresponding Shampoo factors". Both values are
        # INHERITED, from different ancestors. 0.125 is therefore not an
        # arbitrary grid point, it is a published competitor.
        #
        # alpha = 0 and alpha = 0.5 are NOT run here: 0 reduces to
        # shape:power:0:0 and 0.5 IS equil:m:inst, both already bracketed
        # in-study with n = 5 at 0.012. scripts/eqa_wiring.py proves both
        # reductions on CPU (alpha=0 rel dist 2.65e-08 to Muon's direction;
        # alpha=0.5 max|dW| = 0 vs equil:m:inst), so buying them again on
        # the GPU would be paying 400s a run to re-measure a control.
        #
        # Every rung gets its OWN three-point bracket. F30's lesson was that
        # the optimising lr moves with the hyperparameter, and alpha changes
        # the operand's condition number by 10^2 across this range
        # (alpha_premise: 184187 at alpha=0 -> 244070 at alpha=1), so an lr
        # inherited from the alpha=0.5 rung would confound the two.
        # A rung whose argmin lands on an ENDPOINT is not resolved and must
        # be extended before it is read.
        for a in (0.125, 0.25, 0.75, 1.0):
            ladder(f'eqa:m:inst:{a}:power:0:0', [0.006, 0.012, 0.024])
    elif which == 'alphaext':
        # H30, continued. The `alpha` stage above ran and REFUTED three of its
        # four sealed predictions: alpha=1/2 is not the optimum (P1), alpha=1
        # is not merely no-better-than-Muon but better by -0.0278 against a
        # 0.0035 floor (P2, the load-bearing one), and 0.75 does not sit
        # between 0.5 and 1.0 -- the ordering is reversed (P4). Only the
        # monotone chain 0.125 -> 0.25 -> 0.5 (P3) survived.
        #
        # That is a real result and it is NOT yet a finished ladder. Two
        # things are wrong with reading "alpha = 1 is best" off it:
        #
        #   1. alpha = 1.0 is the TOP EDGE of the swept range. F30's rule
        #      applies to hyperparameter ladders exactly as it applies to lr
        #      ladders, and the sibling h36 spec arm just proved the point by
        #      closing one rung past its own sealed bracket.
        #   2. alpha = 1.0 is n = 1 on this route, and the gap that makes it
        #      the winner over 0.75 is 0.0015 -- well inside the 0.00267 seed
        #      floor. The two published-competitor values it beats (1/8 and
        #      1/2) are outside the floor; the top of the sweep is not.
        #
        # The deployable Newton-Schulz route disagrees about the top, and it
        # disagrees at HIGHER n: eqns at lr=0.012 reads 0.5 -> 1.1347 (n=10),
        # 0.75 -> 1.1305 (n=10), 1.0 -> 1.1311 (n=5), which turns over at 0.75
        # instead of still falling at 1.0. Both routes agree the inherited 1/2
        # is beaten; they do not agree on by how much or by which alpha. So
        # extend BOTH rather than picking the one that flatters the story.
        #
        # Own three-point bracket per rung, for the reason the `alpha` stage
        # already gives: alpha moves the operand's condition number by ~10^2
        # across this range, so an inherited lr would confound the two axes.
        for a in (1.25, 1.5):
            ladder(f'eqa:m:inst:{a}:power:0:0', [0.006, 0.012, 0.024])
            ladder(f'eqns:m:inst:{a}', [0.006, 0.012, 0.024])
    elif which == 'alphaseeds':
        # Take the contested top of the alpha sweep to n = 5 on the exact-SVD
        # route. 0.5 and 0.75 already have n = 5 there; 1.0 has n = 1, and it
        # is the rung the headline would rest on.
        ladder('eqa:m:inst:1.0:power:0:0', [0.012], seeds=(1, 2, 3, 4))
    elif which == 'alphalow':
        # H39, registered after F76. Every published member of this family --
        # SWAN, SinkGD, MuonEq, Muon^2, Aurora -- sits at alpha = 1/2, and
        # every argument for that value (the dimensional one, F68's measured
        # 1.000000 imbalance, Aurora's Prop 4.1) is about the polar step's
        # INPUT. F76 measured the exponent that uniformises its OUTPUT -- the
        # leverage scores of the factor that actually reaches the weights --
        # and it lands at 0.19 (transient) to 0.44 (steady), BELOW 1/2 in all
        # 18 cells.
        #
        # The `alpha` stage swept 0, 0.125, 0.25, 0.5, 0.75, 1.0. It stepped
        # straight from 0.25 to 0.5 and never touched the interval where both
        # of this program's principled criteria actually point. So the one
        # free scalar in the whole family has never been trained at the value
        # its own theory picks out -- not here and not in the literature.
        #
        # 0.4375 is the median output-uniformity argmin, 0.375 the modal one.
        #
        # The NS route, not the SVD route, because F76's question is about the
        # deployable operator and these runs are ~45 s instead of ~790 s. The
        # controls already exist at higher n than this stage will have:
        # eqns:m:inst:0.5 -> 1.1347 (n=10) and 0.75 -> 1.1305 (n=10).
        #
        # Own three-point bracket per rung, for the reason `alpha` and
        # `alphaext` both give: alpha moves the operand's condition number by
        # ~10^2, so inheriting an lr would confound the two axes. Seeding
        # happens in `alphalowseeds`, and only at an lr whose bracket closed
        # INTERIOR (F30).
        for a in (0.375, 0.4375):
            ladder(f'eqns:m:inst:{a}', [0.006, 0.012, 0.024])
    elif which == 'alphalowseeds':
        # Seeds at the lr each rung actually won on -- passed in rather than
        # hardcoded, so a bracket that closed on an edge cannot be silently
        # seeded as though it were interior. Same guard as `kaxisseeds`.
        lr375 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
        lr4375 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.012
        ladder('eqns:m:inst:0.375', [lr375], seeds=(1, 2, 3, 4))
        ladder('eqns:m:inst:0.4375', [lr4375], seeds=(1, 2, 3, 4))
    elif which == 'pe':
        # H38: does a CONVERGING polar recover K's exact-route gain at
        # Newton-Schulz cost? Polar Express (arXiv:2505.16932) solves a
        # per-step minimax problem instead of reusing Jordan's fixed triple,
        # so unlike Jordan it actually converges -- F74 measured Jordan
        # landing on a period-4 attractor at 0.2136 relF that NO step count
        # escapes, which is what killed H37.
        #
        # THE CONTROL IS NOT OPTIONAL AND IS LISTED FIRST. `PE, K=1` asks
        # whether a converging polar changes the loss AT ALL, absent K. If
        # H38 skipped it and the K=2 arm moved, there would be no way to tell
        # K's mechanism from PE's own effect, and H38's whole claim is about
        # K reading a statistic OFF the polar output.
        #
        # WHY k=6 AND k=5, AND NOT THE k=8 H38 ORIGINALLY REGISTERED. F78:
        # PE's published k=8 accuracy is the bf16 ROUNDING FLOOR, not its
        # schedule -- the same code is 8548x more accurate in fp32, and in
        # bf16 PE bottoms out at k=6 then DEGRADES (k=12 -> 0.0247). Running
        # k=8 would pay 33% more matmuls to measure arithmetic noise.
        #   k=6 is the accuracy arm: 0.0227 relF, 8.36x better than Jordan.
        #   k=5 is the EQUAL-COST arm: same matmul count as Muon's quintic-5,
        #        but only 1.95x better than Jordan -- so if the mechanism is
        #        real but weak, k=6 is where it shows and k=5 is where it
        #        would have to hold for anyone to ship it.
        #
        # Own three-point bracket per arm, per F30: PE is a materially
        # different operator from Jordan's quintic and inherits no step size
        # from it. Seeding is a separate stage (`peseeds`) that takes the
        # winning lr per arm, so an edge-closing bracket cannot be seeded as
        # though it were interior.
        #
        # alpha=0.75 on every arm, so these differ from the existing
        # eqns:m:inst:0.75 (n=10) and eqns:m:inst:0.75:rc:2:0.5 comparators
        # in the POLYNOMIAL alone.
        for k in (6, 5):
            ladder(f'eqns:m:inst:0.75:pe{k}', [0.006, 0.012, 0.024])
            ladder(f'eqns:m:inst:0.75:rc:2:0.5:pe{k}', [0.006, 0.012, 0.024])
    elif which == 'peseeds':
        # Seeds at the lr each PE arm actually won on. Four positional args,
        # in the same order `pe` brackets them: k6/K1, k6/K2, k5/K1, k5/K2.
        lrs = [float(a) for a in sys.argv[2:6]] or [0.012] * 4
        while len(lrs) < 4:
            lrs.append(0.012)
        ladder('eqns:m:inst:0.75:pe6', [lrs[0]], seeds=(1, 2, 3, 4))
        ladder('eqns:m:inst:0.75:rc:2:0.5:pe6', [lrs[1]], seeds=(1, 2, 3, 4))
        ladder('eqns:m:inst:0.75:pe5', [lrs[2]], seeds=(1, 2, 3, 4))
        ladder('eqns:m:inst:0.75:rc:2:0.5:pe5', [lrs[3]], seeds=(1, 2, 3, 4))
    elif which == 'pek1ext':
        # F80's purest contrast, taken from n=5 to n=10.
        #
        # `eqns:m:inst:0.75` and `eqns:m:inst:0.75:pe5` run the SAME code path,
        # the SAME number of steps, at the SAME matmul cost, on the SAME
        # operand. They differ in NOTHING except the numbers in the coefficient
        # table -- Jordan's fixed (3.4445, -4.7750, 2.0315) against Polar
        # Express's per-step minimax schedule. That makes this the one contrast
        # in the program where "polar accuracy" is varied with everything else
        # held literally identical, and F80 rests on it.
        #
        # At n=5 it was -0.00136, t=-2.09: the right sign, not separated. The
        # Jordan arm already has n=10, so only the PE arms need seeds 5-9 --
        # 10 runs, ~6 minutes, to take the cleanest test of the finding to the
        # same n as its incumbent.
        ladder('eqns:m:inst:0.75:pe5', [0.012], seeds=(5, 6, 7, 8, 9))
        ladder('eqns:m:inst:0.75:pe6', [0.012], seeds=(5, 6, 7, 8, 9))
    elif which == 'svdext':
        # F80's anchor row, taken from n=5 to n=10.
        #
        # The exact-SVD arm is the relF=0 endpoint of F80's dose-response and
        # carries its strongest claim -- that the TRUE polar factor, the thing
        # Muon is described as approximating, is the WORST operator of the
        # four. It was the only row still at n=5 after `pek1ext`, and the two
        # PE rows both SHRANK by ~40% when they went 5 -> 10 seeds (PE k=6:
        # -0.00286 t=-3.75 became -0.00170 t=-2.46). Seeds 0-4 were simply the
        # favourable half. Leaving the headline row at n=5 while knowing that
        # about its neighbours would be publishing the inflated number on
        # purpose.
        #
        # ~400 s/run against the NS route's ~30 s, so this stage costs ~34 min
        # for 5 runs. That is the price of the finding's anchor and it is worth
        # paying once.
        ladder('eqa:m:inst:0.75:power:0:0', [0.012], seeds=(5, 6, 7, 8, 9))
    elif which == 'h41a':
        # H41a: is ORDER INVERSION the active ingredient in Muon's inexactness?
        #
        # Three arms that are EXACT REARRANGEMENTS of one another. All three
        # apply the identical multiset of gains -- NS5's own -- to the identical
        # singular basis, and differ ONLY in which singular direction receives
        # which gain:
        #
        #   shape:nsgain:5:0   NS5's own non-monotone order   (== Muon)
        #   shape:nsgain:5:1   largest gain -> largest sigma  (0 inversions)
        #   shape:nsgain:5:2   largest gain -> smallest sigma (all inverted)
        #
        # Because the multiset is shared bit for bit, cap, tail-energy share,
        # every moment and the output's whole singular-value distribution are
        # EQUAL across arms -- not "matched". F81's point was that those global
        # summaries cannot tell NS5 from the exact polar factor; here they
        # cannot tell the arms apart at all, so the only live variable is the
        # permutation. That is what round 13's `mono` family could never claim.
        #
        # scripts/h41_wiring.py proves the wiring before any GPU is spent:
        # nsgain:5:0 reproduces `muon`'s step direction at cos 0.99950 through
        # a completely different numerical route, the arms' multisets agree
        # bit-exactly at the source, and the three take genuinely different
        # steps (max pairwise cos 0.97902). h41_wiring_mutate.py shows those
        # checks catch 7/7 deliberate breakages BY A NAMED CHECK.
        #
        # F30's lesson: RESOLVE THE LADDER BEFORE SPENDING SEEDS. Bracket all
        # three arms at seed 0 first; the interior lr per arm is chosen from
        # this stage and only then does `h41aseed` spend seeds on it.
        #
        # ~400 s/run (shaped() takes an exact SVD), so 9 runs is ~1 h.
        for lam in (0, 1, 2):
            ladder(f'shape:nsgain:5:{lam}', [0.006, 0.012, 0.024],
                   study='round24-h41a')
    elif which == 'h41aext':
        # The `h41a` bracket came back with lam=1's minimum ON THE LEFT EDGE
        # (0.006 -> 1.1743, 0.012 -> 1.1921, 0.024 -> 1.2539), so that arm is
        # NOT bracketed and its 1.1743 is only an UPPER BOUND on its best.
        # Grading the ladder off an unresolved edge is precisely the error F30
        # was written to stop.
        #
        # It also came back with the arms' optima ORDERED BY INVERSION:
        # lam=1 <=0.006, lam=0 at 0.012, lam=2 at/right of 0.012. That ordering
        # is exactly what the REARRANGEMENT INEQUALITY predicts as an artifact,
        # with no directional effect required. All three arms apply one gain
        # multiset {g} to one singular basis {s} and differ only in the
        # assignment, so <update, momentum> = sum_i s_i g_pi(i) is MAXIMISED by
        # lam=1, MINIMISED by lam=2, and intermediate for lam=0 -- while
        # ||update||_F is equal across arms by construction. The first-order
        # descent per step goes as lr * cos(update, momentum), so more
        # inversion buys a SMALLER effective step and pushes the optimum to a
        # larger lr. Same ordering, no claim about direction.
        #
        # That gives a sharp, falsifiable split, pre-registered in H41a before
        # this stage runs (see scripts/h41_rearrange.py for the measured cosine
        # ratios and the lr each arm's optimum is predicted to land on):
        #
        #   PURE ARTIFACT  the three lr-curves are horizontal translations of
        #                  one another in log-lr and share ONE minimum value;
        #                  lam=1 resolved bottoms out at lam=2's 1.1575.
        #   REAL EFFECT    lam=1 resolved stays near its 1.1743 and the minima
        #                  genuinely differ.
        #
        # So: put every arm on the IDENTICAL 5-point grid, so that no arm can
        # win on grid luck -- lam=0 and lam=2 both happened to have a grid
        # point near their optimum and lam=1 did not.
        #
        # lam=1's 0.003 is the decisive run, so it goes first.
        ladder('shape:nsgain:5:1', [0.003], study='round24-h41a')
        for lam in (0, 1, 2):
            ladder(f'shape:nsgain:5:{lam}', [0.018], study='round24-h41a')
        for lam in (0, 2):
            ladder(f'shape:nsgain:5:{lam}', [0.003], study='round24-h41a')
    elif which == 'h41b':
        # H41a's repair. Its `nsgain` arms varied ORDER and TILT together
        # (effective exponents +0.238 / +0.060 / -0.200), so its monotone
        # ladder is what the ALREADY-KNOWN exponent axis predicts and cannot be
        # attributed to order. These two arms vary order at FIXED TILT and
        # fixed multiset:
        #
        #   shape:nsperm:5:0  pi_low   tilt-matched, inversion 0.021-0.289
        #   shape:nsperm:5:1  pi_high  tilt-matched, inversion 0.554-0.635
        #
        # `shape:nsgain:5:0` (Muon, inversion 0.376-0.481, same tilt by
        # definition) is ALREADY in this study, so the pair brackets Muon and
        # the middle rung costs nothing. Run in round24-h41a for exactly that
        # reason -- this program does not compare across studies.
        #
        # scripts/h41b_construct.py proves the arms before any GPU: 11 checks,
        # multiset agreement 2.95e-06 through the shipped `shaped()`, output
        # norms equal to 2.17e-06 (no hidden lr), |dtilt| 2.02e-03 as applied
        # against H41a's fatal 0.438, inversion gap >= 0.3160, deterministic,
        # and an out-of-range lam raises rather than coercing.
        #
        # Pre-registered prediction: NULL. See docs/research-program.md, H41b.
        GRID = [0.003, 0.006, 0.012, 0.018, 0.024]
        for lam in (0, 1):
            ladder(f'shape:nsperm:5:{lam}', GRID, study='round24-h41a')
    elif which == 'h41aref':
        # H41a's two REFERENCE arms, run in the same study so the comparison is
        # within-study rather than across it (round_21's standing rule, and the
        # reason F80's anchor was re-run rather than quoted).
        #
        #   shape:power:0:0  the exact polar factor -- all-ones multiset, no
        #                    inversion. The `1 -> 0 -> 2` ladder's zero point.
        #   muon             the deployed bf16 quintic, as a route control on
        #                    nsgain:5:0 (same map, different arithmetic).
        #
        # Both get the SAME 5-point grid the three nsgain arms get in
        # `h41aext`, for the same reason: an arm with a grid point near its
        # optimum beats an arm without one, whatever the operator does.
        GRID = [0.003, 0.006, 0.012, 0.018, 0.024]
        ladder('shape:power:0:0', GRID, study='round24-h41a')
        ladder('muon', GRID, study='round24-h41a')
    elif which == 'h43polar':
        # H43: does F80's polar-accuracy penalty exist OUTSIDE the
        # equilibrated family? Pre-registered in the doc before this branch
        # was written.
        #
        # F80 measured the penalty only at eqa:m:inst:0.75:..., i.e. WITH
        # equilibration. F83 found the opposite sign at n=1 in the plain
        # shape: family. Those are different families and must not be read
        # against each other -- so run F80's contrast in the untested family:
        #
        #   shape:power:0:0    relF = 0     the exact polar, flat gains
        #   shape:nsgain:5:0   relF ~ 0.19  NS5's own curve (= Muon's map)
        #
        # Same shaped() path, no equilibration, PAIRED seeds at the graded
        # lr=0.012 (both arms' interpolated optimum sits nearest this point,
        # so neither is handicapped by the grid -- the h41aext lesson).
        #
        # Seed 0 of both arms is already in round24-h41a from h41aext and
        # h41aref. go() does NOT dedupe -- verified by running this stage and
        # watching it re-run (power:0:0, 0.012, seed 0) to 1.16147 against the
        # banked 1.15919. That is not waste: a same-seed re-run is the only
        # direct measurement of run-to-run nondeterminism, which
        # scripts/replication_spread.py exists to track and which the paired
        # statistics inherit on every row. Keep the duplicates.
        SEEDS = (0, 1, 2, 3, 4, 5)
        for spec in ('shape:power:0:0', 'shape:nsgain:5:0'):
            ladder(spec, [0.012], seeds=SEEDS, study='round24-h41a')
    elif which == 'h44resid':
        # H44: does elementwise adaptivity beat the rank-1 frame? Re-opening
        # what F40 closed. Pre-registered in the doc before this branch was
        # written, INCLUDING the power calculation.
        #
        # F40 ruled the residual `full - r1` unresolvable at n=5: -0.0034,
        # t = -2.68 against t_crit = 2.776, missing separation by 3.5%. It
        # gave TWO reasons -- the failed t test, and the claim that the gap
        # was "exactly 1.0x the pooled same-seed sd, i.e. at the limit of
        # what this harness can reproduce at a fixed seed at all."
        #
        # F84 destroyed the second reason: that floor came from an instrument
        # that pooled 256d, 384d and 512d models into one cell. Against the
        # floor that actually applies the gap is 3.9x pooled / 2.7x paired.
        # F85 re-graded it and F40's dismissal now rests on the t test alone,
        # which only ever needed more seeds.
        #
        # The arms are NOT named in F40's table. They were identified by
        # sweeping every round21-ashape arm at lr=0.012 against
        # vsplit:r1:power:0:0 and finding the one that reproduces F40's row
        # exactly: ashape:a:power:0:0 at -0.0034 / t = -2.68. The
        # neighbouring rows check out too (r1 vs control -0.0225 / -9.31;
        # full vs control -0.0259), so the identification is pinned by
        # measurement rather than by reading the prose.
        #
        # POWER, computed before the run: observed paired sd = 0.0029 at
        # n = 5. If the effect really is -0.0034 then at n = 10
        # sem = 0.00092 and t = 3.7 against t_crit = 2.262. So this stage
        # settles the question in EITHER direction -- an unseparated result
        # at n = 10 means the effect is genuinely smaller than F40 measured,
        # and vindicates F40's verdict on its merits.
        #
        # Seeds 0-4 are banked in round21-ashape for both arms; this adds
        # 5-9. Same study, so the comparison stays tier 1 (F84).
        SEEDS = (5, 6, 7, 8, 9)
        for spec in ('vsplit:r1:power:0:0', 'ashape:a:power:0:0'):
            ladder(spec, [0.012], seeds=SEEDS, study='round21-ashape')
    elif which == 'h43ladder':
        # H43 settlement: seed the LADDER WINGS so the curvature correction
        # that overturned H43's headline can itself be measured rather than
        # interpolated through single runs.
        #
        # F87 is why this exists. At the common lr=0.012 the polar arm beat
        # NS5 by +0.00780, t = 10.88, 6/6 seeds, 6.6x the floor -- a headline
        # I did not publish, because 0.012 is past BOTH arms' interpolated
        # optima and NS5's loss curve is 1.3-1.6x more curved, so it pays
        # +0.0053 for the overshoot against the polar arm's +0.0024. The
        # penalty is curvature x offset^2, and curvature is a property of the
        # OPERATOR too -- equal argmin is not sufficient for a fair fixed-lr
        # comparison.
        #
        # Corrected, the gap is +0.0020 to +0.0043, straddling the
        # pre-registered tilt-line prediction of +0.00247. The two ends of
        # that range differ by 0.0024 = almost exactly one seed-sd, and they
        # differ for a mechanical reason: THE WINGS ARE n=1. The 0.006 and
        # 0.018 rungs were run at seed 0 only, so the parabola through them
        # inherits single-run noise at both ends, and the curvature estimate
        # inherits it doubled. A 20k-draw Monte Carlo perturbing the wings by
        # the measured seed sd (0.00239) put NS5 as the more curved arm in
        # 85.7% of draws and the corrected gap above the tilt line in 83.7%
        # -- suggestive, and short of anything this program calls settled.
        #
        # So: 5 seeds at each wing, both arms. 0.012 is already seeded (6
        # seeds, banked in round24-h41a from h43 itself). That is
        # 2 arms x 2 wings x 5 seeds = 20 runs, ~2.2 h at ~400 s/run.
        #
        # PRE-REGISTERED, before the stage runs:
        #   P1 NS5 is the more curved arm -- its fitted quadratic coefficient
        #      in log lr exceeds the polar arm's, separated at n=5. This is
        #      the claim the MC put at 85.7%; at n=5 per wing the curvature
        #      sem falls by ~sqrt(5) and it either separates or it does not.
        #   P2 With both arms read at their OWN interpolated optima, the gap
        #      is smaller than the +0.00780 fixed-lr headline. Directional,
        #      and F87 already commits to it.
        #   P3 The corrected gap is NOT separated from the tilt line's
        #      +0.00247. This is a null prediction and the honest one: F87's
        #      corrected range straddles it.
        #
        # If P1 fails, F87's correction was the right thing to do for the
        # wrong reason, and the fixed-lr headline comes back into play -- in
        # which case it must be re-graded against a curvature difference that
        # is measured to be absent rather than assumed to be present.
        SEEDS = (0, 1, 2, 3, 4)
        for spec in ('shape:power:0:0', 'shape:nsgain:5:0'):
            ladder(spec, [0.006, 0.018], seeds=SEEDS, study='round24-h41a')
    elif which == 'kaxis':
        # H29's K axis: Aurora's iterated pre-polar equilibration, implemented
        # from their RELEASED src/aurora.py rather than their published
        # Algorithm 3 (the two are different operators -- kaxis_wiring.py
        # check 5 measures the published form 1.5e-01 relF away from the
        # shipped one at K=2). K=1 is the ledger's existing arm bit for bit.
        #
        # Pre-registered in H29 BEFORE this operator existed:
        #   K1 exact-SVD route: K=2 NOT separated from K=1. Predicted null.
        #   K2 NS route: K=2 beats K=1 by more than the seed floor, and by
        #      more than it does on the SVD route.
        #   K3 the K gain is LARGER at larger alpha.
        # The route contrast is anchored at alpha=0.75 on BOTH routes so K1
        # and K3 differ in route alone -- same alpha, same lr grid, same K.
        #
        # THIS STAGE IS THE BRACKET, NOT THE RESULT. K=2 cuts the polar
        # output's row imbalance hard (kaxis_wiring.py check 4: 2.84 -> 1.44
        # at alpha=0.75), and that is a real change in the operand's
        # conditioning, which is exactly the confound `alphaext` refuses to
        # inherit an lr through. So each K=2 arm gets its own three-point
        # bracket at seed 0 and only the winner gets seeded, per F30.
        for a in (0.5, 0.75):
            ladder(f'eqns:m:inst:{a}:rc:2:0.5', [0.006, 0.012, 0.024])
        ladder('eqa:m:inst:0.75:power:0:0:rc:2:0.5', [0.006, 0.012, 0.024])
    elif which == 'kaxisseeds':
        # Seeds at the lr each K=2 arm actually won on -- pass them in rather
        # than hardcoding, so a bracket that closed on an edge cannot be
        # silently seeded as if it were interior.
        lr05 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
        lr75 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.012
        lrsvd = float(sys.argv[4]) if len(sys.argv) > 4 else 0.012
        ladder('eqns:m:inst:0.5:rc:2:0.5', [lr05], seeds=(1, 2, 3, 4))
        ladder('eqns:m:inst:0.75:rc:2:0.5', [lr75], seeds=(1, 2, 3, 4))
        ladder('eqa:m:inst:0.75:power:0:0:rc:2:0.5', [lrsvd], seeds=(1, 2, 3, 4))
    elif which == 'h31':
        # H31: the falsifier for F39-F42. Is the gain a change of FRAME, or
        # just per-row/per-column learning rates on Muon's own direction?
        #
        #   A frame   eqm:m:inst:0.5:0    polar(D^-a M D^-a)      == F42's arm
        #   B post    eqm:m:inst:0:0.5    D^-b polar(M) D^-b      the falsifier
        #   C mapback eqm:m:inst:0.5:0.5  D^-b polar(D^-a M D^-a) D^-b, MALT
        #
        # A is NOT run: it is bit-exact against equil:m:inst (proven at
        # max|dW| = 0 by scripts/eqa_wiring.py) and already has n=5 at 0.012.
        #
        # B and C are DIFFERENT OPERATORS and inherit nothing from A's ladder.
        # B especially: post-multiplying an orthogonal factor by a diagonal
        # destroys the unit-singular-value property, so its natural step size
        # has no reason to match A's and it may not be stable at ANY lr in
        # this range. The bracket is deliberately wider at the bottom for
        # that reason -- if B diverges everywhere, that must be diagnosed as
        # instability rather than read as "the frame matters".
        #
        # THE 2x2 THIS COMPLETES, all n=5 at lr=0.012, 1200 steps, text8,
        # study round21-ashape, read out of the ledger 2026-08-11:
        #
        #                      outer OFF          outer ON
        #   inner OFF      Muon   1.1606      B   <- to measure
        #   inner ON       A      1.1354      C   <- to measure
        #
        # so A's gain over Muon is 0.0252, and every quantity below is a
        # fraction of, or a comparison against, that number. The Muon corner
        # is `shape:power:0:0` rather than bare `muon` on purpose: F35's
        # within-study rebase, and it is the same shaped() family as the eqm
        # arms, so no renormalisation difference can leak into the contrast.
        #
        # PREDICTIONS, sealed before any of B or C has run. Graded by
        # scripts/frame_prediction.py, which reads these lines verbatim.
        #
        #   G1 Both B and C close INTERIOR inside [0.003, 0.024]. An edge is
        #      not a result, it is an unfinished ladder (F30), and for arm B
        #      an edge at the BOTTOM specifically is the signature of the
        #      instability this design was warned about.
        #   G2 THE FALSIFIER. Post-scaling recovers less than half of the
        #      frame gain: f_B = (L_muon - L_B) / (L_muon - L_A) < 0.5. If
        #      f_B >= 0.5, F36-F42 have been mis-narrated -- nothing needs to
        #      happen inside the orthogonalisation and the recipe collapses to
        #      "run Muon, then scale rows and columns".
        #   G3 Arm C trains WORSE than arm A: L_C > L_A. This is the
        #      derivation's own prediction and it says the weighted spectral
        #      norm is the wrong norm -- uniform advance in the ORIGINAL
        #      coordinates is what matters, and equilibration acts purely as a
        #      choice of direction. Refuting it means MALT's structure was
        #      right and this program has left a larger effect on the table.
        #   G4 Arm C still beats the Muon corner: L_C < 1.1606. The outer
        #      factor is predicted to cost, not to destroy.
        #   G5 The two knobs are NOT independent: the interaction term
        #      |(L_C - L_A) - (L_B - L_muon)| exceeds 0.010, i.e. 40% of A's
        #      gain and roughly 4x the seed sd. Two mechanisms doing genuinely
        #      different work would add; two mechanisms both spending the same
        #      rank-1 second-moment information should visibly interfere.
        ladder('eqm:m:inst:0:0.5:power:0:0', [0.003, 0.006, 0.012, 0.024])
        ladder('eqm:m:inst:0.5:0.5:power:0:0', [0.003, 0.006, 0.012, 0.024])
    elif which == 'h31seeds':
        # n-extension, run ONLY after both ladders close interior (F30). The
        # lrs are passed in rather than hardcoded so the bracket decides them,
        # and seeds 1-4 match the n=5 the Muon and A corners already carry so
        # the whole 2x2 is seed-paired.
        ladder('eqm:m:inst:0:0.5:power:0:0', [float(sys.argv[2])],
               seeds=(1, 2, 3, 4))
        ladder('eqm:m:inst:0.5:0.5:power:0:0', [float(sys.argv[3])],
               seeds=(1, 2, 3, 4))
    elif which == 'h36':
        # H36: WHICH CHANNEL carries arm B's gain?
        #
        # H31 refuted G2: the outer rescale `D^-b polar(M) D^-b` recovers 83%
        # of the frame gain, so nothing has to happen inside the polar. But
        # scripts/outer_inflation.py then measured, on the real code path,
        # that the outer rescale moves TWO things at once:
        #
        #     b       ||o||_2    ||o||_F    smax/smin
        #     0.00     1.0000     5.8284      1.00
        #     0.50     1.2960     5.8284      1.73    <- arm B
        #     1.00     1.6465     5.8284      3.15
        #
        # optim.py grafts the FROBENIUS norm, which is pinned to 3e-8 -- and
        # F62 is precisely the finding that Frobenius grafting does not
        # control ||.||_2, the norm Muon's step size is set by. So arm B is at
        # once a per-neuron RESHAPE and a per-layer, per-step MAGNITUDE
        # schedule, and H31 cannot say which one pays.
        #
        # The graft knob makes that a 2x2, writing (shape, magnitude):
        #
        #                  magnitude MUON          magnitude ARM-B
        #   shape MUON     muon    1.1606 n=5      `mag`   D^-b applied, then
        #                                                  Muon's DIRECTION
        #                                                  restored, keeping
        #                                                  only the scalar
        #   shape ARM-B    `spec`  arm B's         `fro`   arm B itself
        #                          profile at
        #                          Muon's ||.||_2
        #
        # Two corners already exist at n=5. Only `spec` and `mag` are run.
        # scripts/outer_graft_wiring.py proves at max|dW| = 0 that `fro` is
        # bit-exact against the pre-H36 code, that `mag` preserves Muon's
        # direction to 1.5e-8, that `spec` preserves arm B's singular profile
        # to 2.1e-8, and that b=0 makes the knob unreachable.
        #
        # WHY THIS IS NOT AN EFFECTIVE-LEARNING-RATE ARTEFACT, in advance: a
        # CONSTANT rescale is a reparameterisation of lr, and no
        # reparameterisation of lr can beat the best-over-lr of the thing it
        # reparameterises. Arm B was bracketed and beat Muon's ladder optimum
        # (1.1398 vs 1.1606), so its gain is not a constant step-size effect.
        # What is left on the table -- and what `mag` measures directly -- is a
        # per-layer, per-step ADAPTIVE step size, which no single lr imitates.
        #
        # PREDICTIONS, sealed before either arm has run. Graded by
        # scripts/graft_prediction.py, which reads these lines verbatim.
        #
        #   M1 Both `spec` and `mag` close INTERIOR inside [0.003, 0.024]. An
        #      edge is not a result, it is an unfinished ladder (F30).
        #   M2 The channels roughly PARTITION arm B's gain: the residual
        #      |(g_spec + g_mag) - g_B| stays under 0.40 * g_B. Far more means
        #      the two channels are substitutes double-counting one effect;
        #      far less means they cancel, and either way no single channel is
        #      a clean explanation of arm B.
        #   M3 THE FALSIFIER. The MAGNITUDE channel alone carries at least
        #      half: g_mag >= 0.5 * g_B. I expect this to hold, on F22 and
        #      F37's evidence that step magnitude is the highest-leverage axis
        #      in this program. If it holds, H31's own headline needs
        #      re-narrating a second time -- arm B is not "per-neuron learning
        #      rates", it is an adaptive per-layer step size that a rank-1
        #      second moment happens to compute. If it fails, the per-neuron
        #      reading of G2 survives a real attempt to kill it.
        #   M4 The SHAPE channel is not nothing on its own: g_spec > 0.005.
        #      F37 found the spectral exponent worth nothing once the frame is
        #      fixed, but recorded an apparent benefit on Muon's own frame,
        #      which is exactly where these arms sit.
        #   M5 Neither new arm beats arm A (1.1354). If one does, the cheapest
        #      operator in this family is also the best one, and the program
        #      should pivot onto it rather than onto the frame.
        ladder('eqm:m:inst:0:0.5:power:0:0:spec', [0.003, 0.006, 0.012, 0.024])
        ladder('eqm:m:inst:0:0.5:power:0:0:mag', [0.003, 0.006, 0.012, 0.024])
    elif which == 'h36ext':
        # The spec arm closed at the TOP EDGE of its bracket: 0.003 -> 1.3626,
        # 0.006 -> 1.2472, 0.012 -> 1.1722, 0.024 -> 1.1472, still falling.
        # F30 forbids reading an arm at its bracket edge, so the ladder is
        # extended upward until it turns over. The mag arm needs no extension
        # -- it closed interior at 0.006 (1.1701 / 1.1669 / 1.2064 / 1.2934).
        # Spec normalises the graft to unit spectral norm, which strips the
        # magnitude the other arms inherit, so it needs a larger lr to reach
        # the same step size; that is the reparameterisation F64 describes and
        # is why the original bracket was mis-centred.
        ladder('eqm:m:inst:0:0.5:power:0:0:spec', [0.048, 0.096])
    elif which == 'h36seeds':
        # n-extension, run ONLY after both ladders close interior (F30), with
        # the lrs the brackets chose passed in rather than hardcoded. Seeds
        # 1-4 match the n=5 the Muon, A and arm B corners carry, so the whole
        # 2x2 is seed-paired.
        ladder('eqm:m:inst:0:0.5:power:0:0:spec', [float(sys.argv[2])],
               seeds=(1, 2, 3, 4))
        ladder('eqm:m:inst:0:0.5:power:0:0:mag', [float(sys.argv[3])],
               seeds=(1, 2, 3, 4))
    elif which == 'h32':
        # H32: the alpha-family is two-sided, polar(D_r^-a M D_c^-a). Are the
        # two sides doing the same job? F57 says no, and says it structurally
        # rather than statistically:
        #
        #   COLUMN scale D_c is a RIGHT-preconditioner. F57's identity
        #   polar(M P) = polar(M) . polar(G^1/2 P) makes it exactly a rotation
        #   WITHIN the update's column space. Measured column-space shift:
        #   -2.2e-16. It cannot change which output directions are touched.
        #
        #   ROW scale D_r is a LEFT-preconditioner. It MOVES the column space
        #   (shift 7.1e-2) -- it changes which output directions the update
        #   touches at all -- and it does 4.4x more work (|Q-I| 0.2807 vs
        #   0.0631 on synthetic draws, 7.55x on the real optimizer path).
        #
        # These have been run together since round 11 for one reason: they
        # arrive in the same formula. The ledger has NEVER separated them --
        # `vsplit` split rank-1 from residual, which is a different axis.
        #
        #   rc  equil:m:inst:power:0:0        1.1354  n=5  ALREADY RUN
        #   r   eqa:m:inst:0.5:power:0:0:r    <- to measure
        #   c   eqa:m:inst:0.5:power:0:0:c    <- to measure
        #   --  shape:power:0:0               1.1606  n=5  ALREADY RUN (Muon)
        #
        # so the rc gain over Muon is 0.0252 and both new arms are graded as
        # a FRACTION of it. Only two arms cost GPU time. The Muon corner is
        # shape:power:0:0 not bare muon, per F35's within-study rebase.
        #
        # scripts/side_wiring.py (10 checks) is the gate and has passed:
        # side='rc' is BITWISE-identical to the pre-H32 path at every alpha,
        # eqa:m:inst:0.5:power:0:0:rc is BITWISE-identical to
        # equil:m:inst:power:0:0 (max|dW| = 0, which is what licenses grading
        # against a reference cell that is not re-run), both new arms are
        # live, all three collapse to Muon at alpha=0, and a malformed side
        # raises instead of being coerced.
        #
        # r and c are DIFFERENT OPERATORS from rc and inherit nothing from its
        # ladder (F30). Each is bracketed on its own.
        #
        # PREDICTIONS, sealed before either arm has run. Graded by
        # scripts/side_prediction.py, which reads these lines verbatim.
        # f_r = (L_muon - L_r) / (L_muon - L_rc), same for f_c.
        #
        #   N1 Both r and c close INTERIOR inside [0.003, 0.024]. An edge is
        #      not a result, it is an unfinished ladder (F30).
        #   N2 THE MAIN CLAIM. The row side carries most of the gain:
        #      f_r > 0.6. This is F57's structural prediction cashed out --
        #      only the row side can move the update's column space, and if
        #      that is what the frame gain IS, dropping it should cost most
        #      of the gain while dropping the column side should not.
        #   N3 The column side carries little: f_c < 0.4. Refuting N3 while
        #      N2 holds means both sides work and the operator is genuinely
        #      two-sided; refuting N2 while N3 holds is the interesting
        #      failure -- it would mean the gain lives in the rotation that
        #      PRESERVES the column space, i.e. in the part F57 says is a
        #      pure within-space rotation, and the "moves the column space"
        #      story is wrong.
        #   N4 The ordering survives even if the thresholds do not:
        #      f_r > f_c. This is the weakest form of the claim and the one
        #      that should be believed first.
        #   N5 The two sides ACCOUNT FOR THE WHOLE GAIN between them:
        #      f_r + f_c > 0.85. If they do not, the gain requires both
        #      simultaneously and the two-sided operator is irreducible --
        #      which would be a genuine surprise and would say the effect is
        #      an interaction rather than a sum of two mechanisms.
        ladder('eqa:m:inst:0.5:power:0:0:r', [0.003, 0.006, 0.012, 0.024])
        ladder('eqa:m:inst:0.5:power:0:0:c', [0.003, 0.006, 0.012, 0.024])
    elif which == 'h32seeds':
        # n-extension, run ONLY after both ladders close interior (F30). The
        # lrs come from the bracket rather than being hardcoded, and seeds 1-4
        # match the n=5 the rc and Muon corners already carry so the whole
        # comparison is seed-paired.
        ladder('eqa:m:inst:0.5:power:0:0:r', [float(sys.argv[2])],
               seeds=(1, 2, 3, 4))
        ladder('eqa:m:inst:0.5:power:0:0:c', [float(sys.argv[3])],
               seeds=(1, 2, 3, 4))
    elif which == 'h33':
        # H33: do the FRAME fix and the SPECTRUM fix address ONE defect or TWO?
        #
        # This completes a 2x2 whose other three cells already carry n=5 at
        # lr=0.012 in this same study:
        #
        #                    p = 0                  p = -0.1
        #   Muon frame   shape:power:0:0  1.1606   shape:power:-0.1:0  1.1508
        #   equilibrated equil:m:inst     1.1354   <-- THIS, the missing cell
        #
        # so the interaction term is directly computable and no new arm has to
        # be invented to get it. Gated on CPU first by scripts/combo_wiring.py
        # scripts/combo_wiring.py (10 checks): p really is read on the equil path, the rescale really
        # is still applied, and both arms stay magnitude-pinned at sqrt(r) so
        # this reads SPECTRUM and not step size.
        #
        # DECISION-RELEVANT IN BOTH DIRECTIONS, which is the point:
        #   sub-additive -> the cheap zero-state frame fix ALREADY BUYS the
        #                   expensive one, and p=-0.1 (an exact SVD, ~15x
        #                   Newton-Schulz per this file's own docstring and
        #                   F31) can be DROPPED. That is the deployable
        #                   outcome.
        #   additive     -> the best known optimizer genuinely needs a shaped
        #                   spectrum, and the open problem becomes finding a
        #                   POLYNOMIAL that realises p=-0.1, not whether it
        #                   is worth realising.
        #
        # Bracketed on seed 0 before any seeding, per F30. The p axis is
        # magnitude-pinned so 0.012 is the expected interior, but "expected"
        # is not "measured" and the rule binds regardless.
        ladder('equil:m:inst:power:-0.1:0', [0.006, 0.012, 0.024])
    elif which == 'h33seeds':
        # Only after h33's bracket shows an INTERIOR optimum, and only at the
        # lr it actually selected. n=5 to match the three cells it is read
        # against; anything less cannot carry an interaction term.
        lr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
        ladder('equil:m:inst:power:-0.1:0', [lr], seeds=(1, 2, 3, 4))
    elif which == 'h34':
        # H34: is the frame gain DEPLOYABLE, or only an SVD curiosity?
        #
        # Measured cost on this harness (results/ledger.jsonl, this study):
        # equil:/eqa:/shape:/ashape: all sit at a median 400 s per run, muon
        # at 25 s. Every frame finding F36-F42 was bought at 16x Muon's cost,
        # because shaped() takes an exact SVD.
        #
        # That was deliberate -- an exact polar has no finite-step error, which
        # is what lets equil:m:inst exclude MuonEq's Newton-Schulz mechanism --
        # but it means nobody has run the version anyone would ship. `eqns:`
        # is the same rescale through Muon's own quintic. Gated on CPU by
        # scripts/eqns_wiring.py (11 checks), including a call-counting check
        # that torch.linalg.svd is invoked exactly 0 times on this route.
        #
        # THE CONTROL IS eqns:m:inst:0, NOT `muon`. Both arms then share the
        # route, the study and the bracket, and differ in exactly alpha. Using
        # the historical `muon` rows instead would confound the frame question
        # with bf16-vs-float32 and with an lr ladder resolved in round 01.
        #
        # This is cheap enough to seed properly from the start: at ~25 s/run
        # the whole 2 x 3 bracket costs about 3 minutes, against 40 for one
        # rung of the SVD route.
        ladder('eqns:m:inst:0', [0.006, 0.012, 0.024])
        ladder('eqns:m:inst:0.5', [0.006, 0.012, 0.024])
    elif which == 'h34seeds':
        # Only after h34's brackets show INTERIOR optima, and only at the lr
        # each arm actually selected. Both arms get n=5 -- the control too,
        # because a paired comparison needs both sides seeded.
        lr0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
        lr5 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.012
        ladder('eqns:m:inst:0', [lr0], seeds=(1, 2, 3, 4))
        ladder('eqns:m:inst:0.5', [lr5], seeds=(1, 2, 3, 4))
    elif which == 'eqnsalpha':
        # The alpha > 1/2 question, asked on the DEPLOYABLE route, where it
        # costs 30 s/run instead of 400.
        #
        # Why this exists: H30's sweep put the loss minimum at alpha > 1/2,
        # but that rests on n=1, and the honest margin is WORSE than the raw
        # numbers suggested. alpha=1/2's n=5 mean (1.1354) is better than its
        # seed-0 draw (1.1368), so the real 0.5 -> 0.75 gap is 0.0028, which
        # is BELOW the 0.0035 single-seed floor. It is not established.
        #
        # H34 then showed the NS route reproduces the frame gain with the two
        # routes indistinguishable at both arm (0.0016, t=-1.53) and control
        # (0.0016, t=+2.05). So the cheap route is a legitimate instrument for
        # this question -- and at 30 s/run a fully seeded n=5 answer costs ~5
        # minutes against ~27 for four more seeds on the SVD route.
        #
        # It is also an INDEPENDENT REPLICATION rather than a cheaper copy:
        # different polar route, different arm family, and a comparator
        # (eqns:m:inst:0.5) that already carries n=5 at 0.012 in this study.
        #
        # PRE-REGISTERED, before any eqns alpha>1/2 row exists:
        #   Q1 alpha=0.75 beats alpha=0.5 on this route by more than the n=5
        #      floor of 0.0015. Confidence: LOW-MODERATE. The SVD-route
        #      estimate is 0.0028, i.e. under 2x the floor, and it is a
        #      single-seed estimate of a quantity this predicts at n=5.
        #   Q2 If Q1 holds, the effect size is within 2x of the SVD route's
        #      0.0028 -- i.e. the two routes agree on alpha, as H34 showed
        #      they agree on the frame gain.
        #   Q3 alpha=0.75 and alpha=1.0 remain tied (within the 0.0015 floor),
        #      as they were on the SVD route at 0.0002 apart.
        #
        # A GENUINE REASON THIS MAY NOT REPLICATE, and it is not a hedge:
        # alpha > 1/2 OVER-equilibrates, and alpha_premise.py measures
        # row/column imbalance climbing from 1.405 at alpha=0.5 to 5.005 at
        # 0.75 and 23.325 at 1.0. Newton-Schulz's finite-step error depends on
        # conditioning, and the exact SVD has no such error. So the quintic
        # may pay for over-equilibration in a way the SVD route never could.
        # If Q1 fails HERE but held there, that is informative: it means the
        # alpha optimum is route-dependent and the deployable operator has a
        # different best exponent than the idealised one.
        ladder('eqns:m:inst:0.75', [0.006, 0.012, 0.024])
        ladder('eqns:m:inst:1.0', [0.006, 0.012, 0.024])
    elif which == 'eqnsalphaseeds':
        # Only at an lr whose bracket closed INTERIOR, per F30. Both alpha
        # values get seeded, because 0.75 and 1.0 were tied on the SVD route
        # and picking one on a 0.0002 margin would be choosing noise.
        lr75 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
        lr10 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.012
        ladder('eqns:m:inst:0.75', [lr75], seeds=(1, 2, 3, 4))
        ladder('eqns:m:inst:1.0', [lr10], seeds=(1, 2, 3, 4))
    elif which == 'eqnsalphapower':
        # Raise n instead of arguing. The 0.5-vs-0.75 contrast on this route
        # came back mean -0.0037, sd 0.0017, t=-4.72, all five seeds pointing
        # the same way -- SEPARATED, but paired.py still raises F35's
        # reproducibility warning because 0.0037 is 0.7x the 0.0050
        # paired-difference sd. And the SAME contrast on the SVD route was
        # -0.0011, t=-0.72, NOT separated.
        #
        # So there are two live readings and the data cannot currently choose:
        #   (a) alpha > 1/2 helps on the quintic and not on the exact polar,
        #       i.e. the best exponent is ROUTE-DEPENDENT;
        #   (b) both routes are on the same plateau and the two estimates
        #       (0.0011 and 0.0037) differ by 0.0026, which is itself BELOW
        #       the floor -- so the apparent route-dependence is noise.
        # Claiming (a) on the current evidence would be reading a difference
        # of two sub-floor differences, which is exactly the error F43 caveat
        # 1 records against my own H34 pre-registration.
        #
        # n=10 on both arms halves the sem. This is affordable only because of
        # F43: ten more runs is ~5 minutes here and ~70 on the SVD route.
        #
        # PRE-REGISTERED, before the seeds exist:
        #   R1 the sign holds -- 0.75 still better than 0.5 at n=10.
        #   R2 |mean| stays above the n=10 floor. If the margin decays toward
        #      the SVD route's 0.0011, reading (b) wins and the plateau
        #      swallows this.
        #   R3 the per-seed sd stays near 0.0017 rather than inflating toward
        #      F35's 0.0050. If it inflates, the t=-4.72 was an artifact of an
        #      unusually tight five-seed draw.
        ladder('eqns:m:inst:0.5', [0.012], seeds=(5, 6, 7, 8, 9))
        ladder('eqns:m:inst:0.75', [0.012], seeds=(5, 6, 7, 8, 9))
    elif which == 'scale':
        # THE LARGEST EXTERNAL-VALIDITY THREAT IN THE PROGRAM.
        #
        # Every finding from F36 on comes from ONE model shape: 6L-384d-6h,
        # seq 256, batch 48, 1200 steps, one dataset. A row/column
        # equilibrator is exactly the kind of operator whose benefit could
        # shrink with width -- wider matrices have better-conditioned
        # empirical row norms, so there is less imbalance left to remove --
        # and nothing run so far would have detected that.
        #
        # This is affordable ONLY because of F43. On the SVD route the same
        # design is ~400 s/run and costs most of a day; on the quintic it is
        # ~30 s at 384d and still cheap at 512d. The deployability finding
        # bought the scale finding.
        #
        # A SEPARATE STUDY PER SHAPE, and that is not belt-and-braces. `study`
        # pins WHEN a row was measured and `harness` pins WHAT was trained;
        # they are independent, and scale rows landing in round21-ashape would
        # pool with 384d rows for the same (spec, lr, seed). scripts/
        # harness_guard.py now makes paired.py REFUSE that, but the study
        # split means the mistake cannot be made in the first place.
        #
        # BOTH ARMS RE-BRACKETED AT EACH WIDTH. The optimal lr moves with
        # width -- that is most of what muP is about -- so inheriting 0.012
        # from 384d would measure a mistuned lr and call it a scale effect.
        # F30's rule is not suspended just because the axis changed.
        #
        # PRE-REGISTERED, before any row at any other width exists:
        #   S1 The gain at 512d is still positive and clears the n=1 floor of
        #      0.0035. Confidence: moderate-high.
        #   S2 The gain does not FALL by more than half from 384d to 512d.
        #      Confidence: moderate. This is the load-bearing one: a
        #      width-shrinking gain is the signature of a small-model artifact
        #      and would force F43's headline to be restated as scale-local.
        #   S3 The optimal lr at 512d is NOT larger than at 384d. Confidence:
        #      moderate. Standard muP scaling sends lr DOWN with width for
        #      matrix-like parameters, and Muon's update is already unit-norm
        #      per step, so an lr that rises would itself be worth explaining.
        #
        # 256d is run as well as 512d, so the trend has THREE points rather
        # than two. Two points cannot distinguish "shrinking with width" from
        # "different at one other width", and the first is the claim at issue.
        d = int(sys.argv[2]) if len(sys.argv) > 2 else 512
        nh = {256: 4, 384: 6, 512: 8}[d]        # hold head_dim = 64 fixed
        st = f'round22-scale-{d}d'
        for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.5'):
            ladder(spec, [0.006, 0.012, 0.024], study=st, d=d, nh=nh)
    elif which == 'scaleseeds':
        # Only at an lr whose bracket closed INTERIOR at that width.
        d = int(sys.argv[2]) if len(sys.argv) > 2 else 512
        nh = {256: 4, 384: 6, 512: 8}[d]
        lr0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.012
        lr5 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.012
        st = f'round22-scale-{d}d'
        ladder('eqns:m:inst:0', [lr0], seeds=(1, 2, 3, 4), study=st, d=d, nh=nh)
        ladder('eqns:m:inst:0.5', [lr5], seeds=(1, 2, 3, 4), study=st, d=d,
               nh=nh)
    elif which == 'alphascale':
        # F45 ships alpha = 0.75, but every scale row so far is alpha = 0.5.
        # The shipped exponent has never been measured at any width but 384d,
        # and "the operator survives width" is not the same claim as "the
        # exponent survives width". An exponent is a tuned hyperparameter; the
        # honest default is that a tuned value is tuned TO the shape it was
        # tuned on until shown otherwise.
        #
        # There is a real mechanism by which it could move. alpha sets how
        # hard the row/column scale is flattened, and the row/column scale
        # STATISTICS depend on d: r1 = rowmean(m*m) (x) colmean(m*m) is an
        # outer product of d-dimensional averages, and its spread narrows as d
        # grows simply by averaging more terms. A flattening exponent tuned
        # against a wide spread may over-flatten a narrow one.
        #
        # alpha=0 and alpha=0.5 already exist at 256d and 512d, so this stage
        # only has to add the 0.75 arm at each width.
        #
        # PRE-REGISTERED, before any alpha=0.75 row exists at any width but
        # 384d. Committed before the stage is run; scripts/scale_prediction.py
        # style seal checking applies and will say so either way.
        #   W1 alpha=0.75 beats alpha=0 at 512d by more than the n=5 floor of
        #      0.0015. Confidence: high. alpha=0.5 already clears it by 16x,
        #      and 0.75 is not a different mechanism.
        #   W2 The 1/2 -> 3/4 INCREMENT is still positive and separates at
        #      n=5 at 512d. Confidence: moderate-LOW, and this is the one that
        #      matters. At 384d the increment is +0.0042 with sd 0.0019 over
        #      TEN seeds; that needed n=10 to separate and it is being asked
        #      to separate at n=5 here. It may well fail for lack of power
        #      rather than for lack of effect, and if it does, that is what
        #      will be reported -- NOT "the increment died at width".
        #   W3 The ratio (gain at 0.75)/(gain at 0.5) at 512d is at least
        #      1.05, versus 1.13 at 384d. Confidence: moderate. This is the
        #      prediction that decides whether the program should ship 0.75 or
        #      retreat to 0.5, and it is deliberately stated as a ratio so
        #      that a uniform width-attenuation of the whole effect cannot
        #      make it pass or fail on its own.
        #
        # DEVIATION, stated rather than hidden: `scaleseeds` runs seeds only
        # after a bracket is known interior. This stage runs both in one go,
        # because the GPU is the scarce resource and both neighbouring alphas
        # already bracketed interior at 0.012 at both widths. If the 0.75
        # bracket lands on an edge, the four seed rows are WASTE and must not
        # be used: scripts/scale_prediction.py's interior check is what
        # enforces that, and it refuses rather than warns.
        d = int(sys.argv[2]) if len(sys.argv) > 2 else 512
        nh = {256: 4, 384: 6, 512: 8}[d]
        st = f'round22-scale-{d}d'
        ladder('eqns:m:inst:0.75', [0.006, 0.012, 0.024], study=st, d=d, nh=nh)
        ladder('eqns:m:inst:0.75', [0.012], seeds=(1, 2, 3, 4), study=st, d=d,
               nh=nh)
    elif which == 'stepseeds':
        # Raise the alpha 1/2 -> 3/4 step to n=10 at 256d and 512d.
        #
        # THIS IS AN n-EXTENSION AFTER A NEAR-MISS, which is optional stopping,
        # and pretending otherwise would be the single easiest way to fake a
        # result in this program. Stated plainly, with the two things that make
        # it defensible and the one thing that does not:
        #
        #   DEFENSIBLE 1: n=10 is not a threshold invented here. R1-R3 fixed
        #   n=10 as the protocol for THIS EXACT CONTRAST at 384d, and that was
        #   committed before 256d or 512d existed. This run brings the other
        #   two widths up to a standard that already applied.
        #   DEFENSIBLE 2: the n=5 result is reported UNCHANGED in the writeup
        #   whatever this returns. The n=10 numbers are added beside it, never
        #   substituted for it.
        #   NOT DEFENSIBLE, and so ruled out in advance: stopping again at
        #   n=10 if it separates and continuing to n=15 if it does not. n=10
        #   is where this stops, in both directions.
        #
        # PRE-REGISTERED before any seed 5-9 row exists at either width:
        #   X1 At n=10 the 1/2 -> 3/4 step SEPARATES at both 256d and 512d.
        #      Confidence: moderate-high. Both are already at t=2.7-2.8 with
        #      n=5, and sqrt(10/5) = 1.41 on the t alone would carry them.
        #   X2 The effect size does not collapse: the n=10 mean stays inside
        #      [0.0020, 0.0070] at both widths. Confidence: moderate. This is
        #      the honest anti-optional-stopping check -- if five more seeds
        #      pull the mean toward zero, the n=5 estimate was a lucky draw and
        #      X1 separating would be the WRONG thing to celebrate.
        #   X3 The 0 -> 0.75 gain still exceeds the 0 -> 0.5 gain by a ratio of
        #      at least 1.05 at both widths at n=10. Confidence: high. This is
        #      the claim that actually decides which exponent ships.
        d = int(sys.argv[2]) if len(sys.argv) > 2 else 512
        nh = {256: 4, 384: 6, 512: 8}[d]
        st = f'round22-scale-{d}d'
        for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.5', 'eqns:m:inst:0.75'):
            ladder(spec, [0.012], seeds=(5, 6, 7, 8, 9), study=st, d=d, nh=nh)
    elif which == 'steps':
        # THE SHARPEST REMAINING THREAT TO EVERYTHING ABOVE F36 (F46 caveat 3).
        #
        # Every result in this program is measured at 1200 steps. That is deep
        # inside the regime where preconditioner quality matters most, and it
        # is the standard reason short-horizon optimizer results fail to
        # replicate: an advantage in how fast you leave a badly conditioned
        # initialisation is not the same as an advantage at convergence. If the
        # gain washes out by 4800 steps, F43/F45/F46 are findings about early
        # training and the writeup has to say so in the headline, not a caveat.
        #
        # 4800 x 48 x 256 = 59M tokens, under one epoch of text8, so nothing
        # here is contaminated by data repetition. The schedule is relative --
        # train_model computes wsteps = 0.05 * steps and cosines over `steps`
        # -- so a 4800-step run gets a properly scaled warmup and decay rather
        # than a 1200-step schedule stretched or truncated. Verified by reading
        # train.py:427-432 before spending the GPU time.
        #
        # Its own study AND --steps must be passed to paired.py. `harness`
        # encodes model shape and batch but NOT step budget, so a 4800-step row
        # is indistinguishable from a 1200-step row by harness alone;
        # scripts/harness_guard.py checks 6-8 are what make that safe.
        #
        # Arms are alpha=0 (the Muon frame) and alpha=0.75 (what F45 actually
        # ships), not alpha=0.5. The question is whether the SHIPPED operator
        # survives, and there is no reason to answer it about a different one.
        #
        # PRE-REGISTERED, before any 4800-step row exists:
        #   T1 alpha=0.75 still beats alpha=0 at 4800 steps by more than the
        #      n=5 floor of 0.0015. Confidence: moderate-high.
        #   T2 The gain does not FALL by more than half from 1200 steps
        #      (+0.0321) to 4800 steps, i.e. it stays above +0.0160.
        #      Confidence: moderate-LOW. This is the load-bearing prediction
        #      and the one I most expect to fail. Conditioning helps most when
        #      the iterate is far from a good region; four times the budget
        #      spends proportionally more of the run in a regime where the
        #      Muon frame is already adequate. A failure here is the single
        #      most consequential result the program could produce, and it
        #      would be reported as prominently as F45 itself.
        #   T3 The optimal lr at 4800 steps is NOT larger than at 1200.
        #      Confidence: moderate. Longer cosine schedules usually want the
        #      same or a slightly lower peak.
        #
        # NOT PREDICTED, deliberately: whether the ABSOLUTE losses improve.
        # They obviously will, and a prediction whose outcome is already known
        # is decoration.
        st = 'round23-steps-4800'
        for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.75'):
            ladder(spec, [0.006, 0.012, 0.024], study=st, steps=4800)
    elif which == 'stepsdown':
        # The bracket above closed at the LOW EDGE for BOTH arms:
        #   alpha=0     0.006 -> 1.0144   0.012 -> 1.0163   0.024 -> 1.1077
        #   alpha=0.75  0.006 -> 1.0047   0.012 -> 1.0068   0.024 -> 1.0426
        # Neither is interior, so neither is gradeable. Extend down.
        #
        # This extension CANNOT bias T3 ("the optimal lr at 4800 is not larger
        # than at 1200"). T3 is already satisfied by the rows above and going
        # lower can only satisfy it harder; there is no value of these six runs
        # that flips T3 to a failure. Recording that here, before running them,
        # so the direction cannot be claimed after the fact.
        #
        # It CAN move T1/T2, which are about the size of the gain, and it is
        # allowed to: a gain read off an lr-limited arm is not a gain. The gain
        # at the two lrs already measured is +0.0097 and +0.0095, single seed.
        # T2 needs +0.0160. So T2 is heading for a FAILURE unless the gain
        # widens materially at lower lr, and I do not expect it to.
        st = 'round23-steps-4800'
        for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.75'):
            ladder(spec, [0.003, 0.0015], study=st, steps=4800)
    elif which == 'stepsseeds':
        # Only at an lr whose bracket closed INTERIOR at this budget.
        #
        # Both arms closed interior at lr=0.006 after `stepsdown`:
        #   alpha=0     0.0015 -> 1.0746  0.003 -> 1.0290  0.006 -> 1.0144
        #               0.012  -> 1.0163  0.024 -> 1.1077
        #   alpha=0.75  0.0015 -> 1.0545  0.003 -> 1.0126  0.006 -> 1.0047
        #               0.012  -> 1.0068  0.024 -> 1.0426
        # so both are read at 0.006, and the seed-0 gain is +0.0097 against
        # +0.0321 at 1200 steps. T2 needs +0.0160.
        #
        # PRE-REGISTERED, before any seed 1-4 row at 4800 steps exists:
        #   U1 T2 FAILS: the gain at 4800 steps is below +0.0160.
        #      Confidence: high. It is +0.0097 at seed 0 and the seed-to-seed
        #      sd of this gain has been 0.003-0.004 everywhere it has been
        #      measured, so seed 0 would have to be unrepresentative by two
        #      sd to save it.
        #   U2 The failure SEPARATES from the threshold at n=5: |gain-0.0160|
        #      over its sem exceeds t_crit(5)=2.776. Confidence: high, and
        #      this is a power claim I am obliged to make in advance because
        #      n=5 is where I intend to stop. With sd=0.0035 the sem at n=5 is
        #      0.0016 and the margin is 0.0064, giving t=4.1. If it comes back
        #      NOT separated I will buy seeds to n=10 and say that the n=5
        #      stop was insufficient -- not report an unseparated failure.
        #   U3 T1 still HOLDS: the operator is still ahead at 4800 steps by
        #      more than the n=5 floor of 0.0015. Confidence: high. This is
        #      the difference between "attenuates" and "dies", and they are
        #      completely different findings.
        #
        # NAMED IN ADVANCE, BEFORE SEEING n=5, SO IT CANNOT BE A RESCUE:
        # a shrinking loss delta is NOT the same as a shrinking speedup. The
        # two budgets sit at different points on a steeply falling curve, and
        # the currency an optimizer is actually judged in is how much compute
        # the baseline needs to reach the same loss. If T2 fails, the correct
        # follow-up is to measure that ratio directly -- NOT to reinterpret
        # T2. T2 asked about the loss delta, the loss delta is what it will be
        # graded on, and it will be written up as a failure regardless of how
        # the speedup question later comes out. The speedup question is a NEW
        # question and gets its own pre-registration and its own runs.
        st = 'round23-steps-4800'
        lr0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
        lr75 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.012
        ladder('eqns:m:inst:0', [lr0], seeds=(1, 2, 3, 4), study=st, steps=4800)
        ladder('eqns:m:inst:0.75', [lr75], seeds=(1, 2, 3, 4), study=st,
               steps=4800)
    elif which == 'speedup':
        # T2 FAILED, decisively: the alpha=0 -> 0.75 loss delta at 384d falls
        # from +0.0321 at 1200 steps to +0.0079 at 4800 (n=5, t=-16.5 against
        # the +0.0160 threshold). That failure stands and is written up as F48.
        # NOTHING IN THIS STAGE CAN UNDO IT. T2 asked about the loss delta and
        # the loss delta is what it was graded on.
        #
        # What this stage asks is a DIFFERENT question that the failure makes
        # urgent: is the shrinking delta a shrinking ADVANTAGE, or is it what a
        # CONSTANT advantage looks like when measured in the wrong currency?
        #
        # Two budgets 4x apart sit at very different points on a steeply
        # falling loss curve, so the same horizontal shift buys a smaller
        # vertical drop at the later one. Concretely: fit L(n) = A + B n^-c to
        # the control at 1200 and 4800 and require the SAME curve to explain
        # both deltas as a pure horizontal shift L_arm(n) = L_ctl(s n). That
        # is a 3-parameter fit to 3 numbers, so it cannot be wrong on the data
        # it was fit to -- which is exactly why it is not evidence and why
        # this stage exists. It returns:
        #       c = 1.0113   A = 0.9632   B = 256.5   s = 1.192
        # c = 1.01 means the delta falls as 1/steps, which is the signature of
        # a constant speedup, and s = 1.192 is that speedup.
        #
        # The test is direct and needs no curve fitting to READ. If the
        # advantage is a constant 1.192x speedup, then the control given
        # 1.192x the budget should land exactly where alpha=0.75 lands:
        #       control @ 1430 steps  ==  alpha=0.75 @ 1200 steps  (1.1301)
        #       control @ 5722 steps  ==  alpha=0.75 @ 4800 steps  (1.0037)
        # Both targets are n=5 means already in the ledger.
        #
        # PRE-REGISTERED, before any 1430- or 5722-step row exists:
        #   V1 control @ 1430 lands within 0.0035 of 1.1301, and does not
        #      separate from it. Confidence: moderate.
        #   V2 control @ 5722 lands within 0.0035 of 1.0037, and does not
        #      separate from it. Confidence: moderate.
        #   V3 THE DISCRIMINATING ONE. If V1/V2 fail, their DIRECTIONS decide
        #      between two very different stories, and I am naming both now so
        #      neither can be adopted after the fact. Control WORSE than target
        #      at 1200 but BETTER at 4800 means the speedup SHRINKS with
        #      budget -- the operator is a head start, not a speedup, and the
        #      whole program is about early training. Control worse at both, or
        #      better at both, means the speedup is roughly constant and my
        #      single s is merely mis-estimated. Predicted: constant, i.e. the
        #      errors do NOT have opposite signs. Confidence: moderate-low.
        #   V4 The control at 1200 steps re-run in THIS study reproduces
        #      round21-ashape's 1.1622 within 0.004. Confidence: high. This is
        #      not a curiosity: V1's target comes from round21-ashape and this
        #      program bans cross-study comparison, so without this check the
        #      1200-step half of the test is inadmissible. It makes the reuse
        #      auditable instead of assumed.
        #
        # NOT PREDICTED: that a constant speedup is a GOOD result. 1.192x is a
        # modest number and saying so is part of reporting it.
        st = 'round23-speedup'
        ladder('eqns:m:inst:0', [0.012], seeds=(0, 1, 2, 3, 4), study=st,
               steps=1200)                                   # V4 drift check
        ladder('eqns:m:inst:0', [0.006, 0.012, 0.024], study=st, steps=1430)
        ladder('eqns:m:inst:0', [0.003, 0.006, 0.012], study=st, steps=5722)
    elif which == 'speedupseeds':
        # Seeds at whichever lr closed INTERIOR at each budget.
        st = 'round23-speedup'
        lr14 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
        lr57 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.006
        ladder('eqns:m:inst:0', [lr14], seeds=(1, 2, 3, 4), study=st,
               steps=1430)
        ladder('eqns:m:inst:0', [lr57], seeds=(1, 2, 3, 4), study=st,
               steps=5722)
    elif which == 'alphalong':
        # F49: the alpha=0 -> 0.75 advantage is a SHRINKING speedup, 1.304x at
        # 1200 steps and 1.117x at 4800. The natural mechanism is that alpha
        # corrects conditioning, and the problem's own conditioning improves as
        # training proceeds, so a stronger correction is worth less later.
        #
        # If that is right, the OPTIMAL alpha should FALL with budget, and the
        # right algorithm is a SCHEDULED alpha rather than a bigger one. This
        # stage buys the single cheapest decisive fact: alpha=0.5 at 4800
        # steps. At 1200 steps alpha=0.75 beat alpha=0.5 by +0.0037 (F47, the
        # 384d column: gains +0.0321 vs +0.0284).
        #
        # PRE-REGISTERED, before any alpha=0.5 row at 4800 steps exists:
        #   Y1 alpha=0.5 still beats alpha=0 at 4800 steps by more than the
        #      n=5 floor of 0.0015. Confidence: high. This is the sanity arm;
        #      if it fails, something is wrong with the run, not with alpha.
        #   Y2 THE POINT OF THE STAGE. The 0.5 -> 0.75 step SHRINKS at 4800
        #      relative to 1200. Specifically the step is below +0.0037, and
        #      graded as a direct seed-paired test of 0.5 vs 0.75 within this
        #      study -- NOT as an inequality between two separately measured
        #      gains, which is the H34/P3 error. At 1200 that same paired step
        #      is +0.0037. Confidence: moderate-high, because F48 already
        #      showed the 0 -> 0.75 gain shrinking by 4x and there is no
        #      reason the top of the ladder would be exempt.
        #   Y3 The step does not INVERT: alpha=0.75 is not WORSE than
        #      alpha=0.5 at 4800 by more than the n=5 floor. Confidence:
        #      moderate. Y2 and Y3 together bracket the interesting outcome --
        #      Y2 says the extra exponent stops paying, Y3 says it does not
        #      start actively hurting. If Y3 FAILS, a decaying alpha schedule
        #      is not merely indicated, it is REQUIRED, and that is the
        #      strongest algorithmic result the program could reach from here.
        #
        # NOT PREDICTED: the absolute losses, and whether a scheduled alpha
        # beats both endpoints. The latter needs its own run and cannot be
        # inferred from two static exponents, however tempting.
        st = 'round23-steps-4800'
        ladder('eqns:m:inst:0.5', [0.003, 0.006, 0.012], study=st, steps=4800)
    elif which == 'alphalongseeds':
        st = 'round23-steps-4800'
        lr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
        ladder('eqns:m:inst:0.5', [lr], seeds=(1, 2, 3, 4), study=st,
               steps=4800)
    elif which == 'steps7200':
        # F49 measured the speedup at exactly TWO budgets and fitted a decay
        # rate to them: 1.304x at 1200, 1.117x at 4800, falling as ~n^-0.112.
        # F49 caveat 3 says plainly that this should be read as "it falls",
        # not as an exponent. This stage buys the third point.
        #
        # 7200 steps is the CORPUS CEILING: 7200 x 48 x 256 = 88.5M tokens
        # against a 90M train split. One more doubling is impossible here
        # without repeating data, so this is the last word this dataset has on
        # the step-budget axis.
        #
        # The speedup at 7200 needs the control's local log-slope there. That
        # does NOT require a new stretched run: control rows already exist at
        # 4800 (1.0116) and 5722 (0.9991), both n=5 and both bracket-interior,
        # so adding 7200 gives three points to take a local slope from. Only
        # two new cells are needed, not four.
        #
        # PRE-REGISTERED, before any 7200-step row exists:
        #   Z1 alpha=0.75 still beats alpha=0 at 7200 steps by more than the
        #      n=5 floor of 0.0015. Confidence: high. T1 held at 4800 with
        #      +0.0079 and the decay would have to accelerate sharply to bury
        #      it in one more 1.5x.
        #   Z2 THE OUT-OF-SAMPLE TEST OF THE DECAY RATE. The loss delta at
        #      7200 lands between +0.0035 and +0.0070. The point prediction is
        #      +0.0053, from delta ~ n^-1.011 fitted to 1200 and 4800 only.
        #      Confidence: moderate. This is the same kind of extrapolation
        #      that just died in F49, and it is being made for the same reason:
        #      a fit that has not been tested out of sample is not evidence.
        #      If it misses, the decay is not a clean power law and F48's
        #      "4.06x for 4x" is a two-point coincidence.
        #   Z3 The measured speedup at 7200 is BELOW the 1.117x measured at
        #      4800 -- the decline continues rather than levelling off.
        #      Confidence: moderate-high. A levelling off would be the ONE
        #      outcome that partially rescues the operator, so it is named
        #      explicitly rather than left as an unstated alternative.
        #   Z4 The optimal lr at 7200 is not larger than the 0.006 that won at
        #      4800. Confidence: high. It fell 0.012 -> 0.006 from 1200 -> 4800
        #      and longer cosine schedules do not want hotter peaks.
        #
        # NOT PREDICTED: the absolute losses, which will obviously improve.
        st = 'round23-steps-7200'
        for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.75'):
            ladder(spec, [0.003, 0.006, 0.012], study=st, steps=7200)
    elif which == 'steps7200seeds':
        st = 'round23-steps-7200'
        lr0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
        lr75 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.006
        ladder('eqns:m:inst:0', [lr0], seeds=(1, 2, 3, 4), study=st, steps=7200)
        ladder('eqns:m:inst:0.75', [lr75], seeds=(1, 2, 3, 4), study=st,
               steps=7200)
    elif which == 'steps7200drift':
        # ADMISSIBILITY, not a prediction. Z3 needs the control's local
        # log-slope at 7200, which it takes across control rows living in
        # THREE different studies: 4800 in round23-steps-4800, 5722 in
        # round23-speedup, 7200 here. The program bans cross-study comparison
        # precisely because silent code drift would show up as signal.
        #
        # The slope is the quantity at risk. It is (L(4800) - L(7200)) / ln 1.5
        # = ~0.026 / 0.405. A drift of 0.004 -- the tolerance V4 used -- in the
        # 4800 endpoint alone would move the slope by 15%, which is three times
        # the seed noise on it. So the endpoint is re-measured HERE, in this
        # study, on seed 0, and the grader refuses to report a speedup if it
        # does not reproduce.
        #
        # This is the V4 pattern and it is the reason the 1200-step half of
        # F49 was admissible at all. One seed, ~12 min.
        ladder('eqns:m:inst:0', [0.006], seeds=(0,),
               study='round23-steps-7200', steps=4800)
    elif which == 'adam7200':
        # F51 caveat 2: "there is still no tuned-Adam baseline, and this is now
        # the single most conspicuous omission in the program." A 1.10x speedup
        # over a control nobody has benchmarked is worth an unknown amount.
        #
        # The last AdamW number in this program is F23's 1.2060 at 1200 steps.
        # Every finding since F48 says 1200 steps is not representative, so
        # that number cannot be carried forward -- and neither can its lr.
        #
        # TWO TUNING CONVENTIONS EXIST IN THIS REPO AND THEY DISAGREE:
        #   go() sets lr_a = lr for adamw, so the swept lr drives the whole
        #        model (round_01, lr_sweep). This is AdamW as a practitioner
        #        would actually run it.
        #   round_17 pins lr_a = 3e-3 and sweeps only the matrix lr, which
        #        isolates the MATRIX optimizer and matches how every Muon-like
        #        arm here is tuned.
        # Neither is obviously right, so BOTH are swept and the BETTER one is
        # the baseline. Picking one convention and reporting it would leave the
        # obvious objection -- that the baseline was strawmanned -- unanswered,
        # and AdamW is cheap enough (~84s at 7200) that there is no excuse.
        #
        # PRE-REGISTERED, before any 7200-step AdamW row exists:
        #   A1 the alpha=0 Muon control (0.9857) BEATS the better-tuned AdamW
        #      at 7200 steps at matched STEPS. Confidence: moderate-high. Muon
        #      won by +0.0459 at 1200 (F23). Confidence is not higher because
        #      every advantage this program has measured shrinks with budget.
        #   A2 the Muon-minus-AdamW gap at 7200 is SMALLER than the +0.0459
        #      measured at 1200. Confidence: moderate-high, for the same
        #      reason. If it is NOT smaller, the budget-decay story that F48,
        #      F49 and F51 all rest on does not generalise beyond the alpha
        #      knob, which would be a significant and unwelcome surprise.
        #   A3 alpha=0.75 (0.9795) also beats the better-tuned AdamW. Implied
        #      by A1 since alpha=0.75 beats the control, but stated separately
        #      because it is the operator actually being proposed.
        #   A4 the coupled convention (lr_a = lr) tunes to a DIFFERENT optimum
        #      than the pinned one. Confidence: moderate. This is a check that
        #      sweeping both was worth the GPU time rather than ceremony.
        #
        # NOT CLAIMED, and it matters: this is matched STEPS, not matched
        # compute. AdamW costs ~84s per 7200 steps against Muon's 182s, so a
        # fair wall-clock comparison would give AdamW ~15,600 steps -- 192M
        # tokens, which EXCEEDS the 90M corpus. Matched-compute is therefore
        # not measurable at this budget on this dataset, and the matched-steps
        # result must not be quoted as if it were.
        st = 'round23-adam-7200'
        grid = [1.75e-4, 3.5e-4, 7e-4, 1.4e-3, 2.8e-3]
        ladder('adamw', grid, study=st, steps=7200)          # coupled lr_a=lr
        for lr in grid:
            go('adamw', lr, DEFAULT_LEDGER, st + '-pinned', [0], rnd=RND,
               steps=7200, lr_a=3e-3)
    elif which == 'adam7200fine':
        # Both conventions closed interior at lr=0.0014, but 0.0007 was within
        # 0.0004 of it in both -- a near-tie on a 2x grid, which means the true
        # optimum sits between them and neither endpoint is it. This is THE
        # baseline every speedup claim in the program is about to be measured
        # against, so it gets a finer grid than an ordinary arm would. Two runs
        # is a cheap price for closing the "you strawmanned the baseline"
        # objection.
        for st, kw in (('round23-adam-7200', {}),
                       ('round23-adam-7200-pinned', {'lr_a': 3e-3})):
            for lr in (0.001, 0.002):
                go('adamw', lr, DEFAULT_LEDGER, st, [0], rnd=RND, steps=7200,
                   **kw)
    elif which == 'adam4800':
        # To say "alpha=0.75 is Nx faster than AdamW" honestly, the speedup
        # must be measured against ADAMW'S OWN loss curve, not the Muon
        # control's. They are different curves with different slopes, and
        # dividing a Muon-vs-AdamW loss gap by the MUON slope would silently
        # assume they are the same. So AdamW gets its own second budget.
        # Bracketed at 4800 rather than assumed at the 7200 optimum, because
        # F48 already showed the optimal lr moves with budget.
        for lr in (0.0007, 0.001, 0.0014, 0.002):
            go('adamw', lr, DEFAULT_LEDGER, 'round23-adam-4800-pinned', [0],
               rnd=RND, steps=4800, lr_a=3e-3)
    elif which == 'adam7200seeds':
        st = sys.argv[2]
        lr = float(sys.argv[3])
        kw = {'lr_a': 3e-3} if st.endswith('-pinned') else {}
        for sd in (1, 2, 3, 4):
            go('adamw', lr, DEFAULT_LEDGER, st, [sd], rnd=RND, steps=7200,
               **kw)
    elif which == 'cost':
        # F52 caveat 1, written before this ran: the favourable wall-clock
        # reading is INHERITED, NOT MEASURED. F52 measured a 2.17x per-step
        # cost ratio at bs=48 and a 1.37x step-speedup, so AdamW wins on wall
        # clock HERE. The only reason to think that reverses at scale is round
        # 01's 1.06x at bs=768 -- measured for plain `muon`, at 1200 steps,
        # never for the alpha operator, which adds arithmetic on top of Muon's.
        #
        # Every practical-usefulness claim in this program currently rests on
        # that borrowed number. This measures it directly.
        #
        # PRE-REGISTERED, before any row exists:
        #   C1 the alpha=0.75-to-AdamW per-step cost ratio falls MONOTONICALLY
        #      as the batch grows. Confidence: high -- the polar iteration is a
        #      fixed cost per matrix while the gradient cost scales with
        #      tokens, so this is close to arithmetic. If it fails, something
        #      is wrong with the measurement, not with the theory.
        #   C2 THE DECISION-RELEVANT ONE. At the largest batch that fits, the
        #      alpha=0.75-to-AdamW cost ratio is BELOW 1.37x -- the step
        #      speedup F52 measured. That is exactly the break-even point:
        #      below it the operator wins on wall clock, above it AdamW does.
        #      Confidence: moderate. Round 01 got 1.06x for plain muon at
        #      bs=768, but alpha adds a per-matrix row-norm and a power, and
        #      nobody has measured what that costs.
        #   C3 alpha=0.75 costs strictly MORE per step than alpha=0 at every
        #      batch. Confidence: high. The extra exponent is not free and
        #      claiming otherwise would need evidence.
        #   C4 the alpha SURCHARGE -- alpha=0.75 divided by alpha=0 -- shrinks
        #      as the batch grows, for the same amortisation reason as C1.
        #      Confidence: high.
        #
        # NOT PREDICTED: where it OOMs. cost_ratio.py reports nan and carries
        # on, so the largest batch that fits is discovered, not assumed.
        import subprocess
        subprocess.run(
            [sys.executable,
             os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'cost_ratio.py'),
             '--batches', '48,96,192,384,768',
             '--specs', 'adamw,eqns:m:inst:0,eqns:m:inst:0.75'],
            check=False)
    elif which == 'fil9ctl':
        # THE CORPUS RE-VALIDATION. F53 caveat 2 named a question that cannot
        # be asked on text8 at all: 7200 steps at bs=384 needs 708M tokens
        # against a 90M train split. Two consecutive findings (F52, F53) ended
        # at that ceiling, so the corpus stopped being a nice-to-have.
        #
        # data/fil9 is the full 713 MB filtering of enwik9, and text8 is BY
        # DEFINITION its first 100 MB. scripts/corpus_verify.py checks the
        # published MD5, diffs the whole 100 MB overlap byte-for-byte, and
        # checks the alphabets match; scripts/data_guard.py checks that the
        # [90M, 95M) validation window is the identical tensor and that text8
        # batches are bit-identical to the pre-upgrade implementation. So the
        # val scale is provably unchanged and the train set is a strict
        # superset -- 708,069,767 tokens against 90,000,000, 7.9x.
        #
        # None of that says the TRAINING is unchanged, which is what this
        # stage buys. The new text is real Wikipedia, but enwik9's middle
        # contains a large block of auto-generated US-census articles that
        # compress far better than average prose, and fil9's tail includes it.
        #
        # SEALED CONSTANTS, from results/ledger.jsonl, study round23-steps-4800,
        # lr=0.006, seeds 0-4, n=5, all on text8:
        #     alpha=0     1.0116  (sd 0.0020)
        #     alpha=0.75  1.0037  (sd 0.0011)
        #     gain        +0.0079
        # Graded against those NUMBERS, not against a re-measurement, which is
        # the device that made Z2 the only extrapolation in this program ever
        # to survive an out-of-sample test.
        #
        # PRE-REGISTERED, before any fil9 training row exists:
        #   D1 the lr optimum on fil9 at 4800 steps is INTERIOR and is still
        #      0.006 for both arms. Confidence: high. Same model, same tokens
        #      per step, nearly the same distribution. If it MOVES, then every
        #      lr this program has tuned is a property of the corpus and not
        #      of the operator, which would be a serious external-validity
        #      problem rather than a tuning detail.
        #   D2 the alpha=0 control on fil9 lands within +/-0.010 of 1.0116.
        #      Confidence: moderate-high. At 4800 steps text8 draws 230,400
        #      windows out of ~90M possible start positions and consumes 59M
        #      of 90M tokens, so it is NOT yet data-limited -- 7.9x more text
        #      should therefore change little. A big move would mean the tail
        #      is distributionally different enough to matter, which is worth
        #      knowing either way.
        #   D3 the alpha=0.75-minus-alpha=0 gain on fil9 at 4800 is POSITIVE
        #      and inside [+0.004, +0.012], bracketing text8's +0.0079.
        #      Seed-paired, per the H34/P3 debt. Confidence: moderate. This is
        #      the one that matters: it is the first test of whether the frame
        #      effect is a property of the operator or of text8.
        #   D4 fil9 costs no more than 1.05x text8 per step. Confidence:
        #      moderate. Storage went int64 -> uint8 (which should help) but
        #      the gather now reads from a 675 MiB tensor instead of 86 MiB,
        #      and that could cost cache.
        #
        # NOT PREDICTED, deliberately: whether fil9 trains BETTER or WORSE.
        # More data should help; the census block should hurt. I do not know
        # which dominates and will not pretend a direction after the fact.
        st = 'round24-fil9-4800'
        for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.75'):
            ladder(spec, [0.006], seeds=(0, 1, 2, 3, 4), study=st,
                   steps=4800, corpus='fil9')
            ladder(spec, [0.003, 0.012], seeds=(0,), study=st,
                   steps=4800, corpus='fil9')
    elif which == 'b384floor':
        # ============ H49: IS F55'S NOISE FLOOR BATCH-SCOPED?
        #
        # F55's floor (sd 0.00128, 12 df) is measured from 9 repeat cells and
        # ALL NINE ARE bs=48. The ledger holds 140 bs=384 rows and not one
        # repeated key among them, so the floor at bs=384 has never been
        # measured -- yet F58's frame gain and H11's refutation both live
        # there. This measures it.
        #
        # THE DESIGN POINT, AND THE WHOLE REASON THIS IS A NEW STUDY: the cheap
        # move is to re-run a banked round-25 cell and difference against the
        # stored value. That measures CODE DRIFT PLUS NONDETERMINISM, which is
        # exactly the confound that forced F65's exclusion from this very
        # floor. The banked bs=384 rows are weeks and many commits old. So
        # every comparison here is fresh-vs-fresh under one code state, in a
        # study no banked row can contaminate.
        #
        # Two arms rather than one, because F55's own hard-won lesson is that
        # BOTH ARMS OF A PAIRED STAGE PRODUCE A REPEAT -- and because a floor
        # measured on a single operator could be that operator's property
        # rather than the harness's.
        #
        # Predictions are pre-registered in docs/research-program.md under H49
        # and were committed before this stage was launched. P2 is the
        # discriminating test: floor_384 <= 0.00065 is 'proportional', >=
        # 0.00128 is 'amplification', between is ambiguous and gets reported
        # as ambiguous.
        S = 'round26-b384-floor'
        for rep in range(3):
            for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.75'):
                ladder(spec, [0.012], seeds=(0,), study=S, steps=4800,
                       corpus='fil9', B=384)
    elif which == 'ns8':
        # ============ H50: DOES LIFTING THE BULK EARLY ACTUALLY TRAIN BETTER?
        #
        # The first stage in this program that proposes a better OPTIMIZER
        # rather than a better description of the existing one.
        #
        # F91 measured that Muon's five Newton-Schulz steps leave only 63.5%
        # of update energy below the noise edge at initialisation, against the
        # exact polar factor's 94.3%, and that eight steps reaches 92.7% and
        # then plateaus. F90 measured that Muon BECOMES the polar factor over
        # training rather than starting as one. Both are mechanism. This asks
        # the only question that decides whether the mechanism is actionable:
        # does the 8-step map reach a lower loss?
        #
        # WHY THIS COSTS NOTHING EXTRA, AND WHY THAT IS THE POINT. `nsgain` is
        # the exact-SVD route, where the NS iteration is a scalar recurrence on
        # the singular values and the SVD dominates. Three extra iterations are
        # very nearly free HERE, which cleanly separates "does the 8-step map
        # train better" from "is it worth its compute". Only the first is being
        # asked. The cost question belongs to a deployment arm on the `eqns`
        # route, and is not worth costing until this answers yes.
        #
        # ONLY ARM B IS RUN. Arm A (`shape:nsgain:5:0` at these exact lrs and
        # seeds) is banked in round24-h41a. Reusing banked rows is normally the
        # F65 error -- that study straddles FIVE commits touching steepest/,
        # one of which (7acf877) changed the signature of `shaped()` itself.
        # So the reuse was PROVEN rather than assumed:
        # scripts/op_identity_probe.py hashed shaped()'s output under git
        # worktrees at c79aced and HEAD and found all four arms bit-identical,
        # and git log over experiments/train.py across the same window is
        # empty. Operator and harness both provably unmoved. That proof is the
        # only thing licensing the halved cost; if it had failed, both arms
        # would have to be run fresh.
        #
        # GRADED PAIRED AT EACH ARM'S OWN OPTIMUM, never at fixed lr. A new map
        # shifts lr*, and grading at fixed lr is how F87 over-claimed by 2.3x
        # and how H45 came to be voided. Three lrs per seed give one
        # parabola-interpolated lr* and val* per arm per seed; the statistic is
        # the paired difference on 4 df against t = 2.776.
        #
        # PRE-REGISTERED ABORT: if any seed's interpolated lr* falls outside
        # [0.006, 0.018] the parabola is extrapolating, and that arm is
        # out-of-bracket and must be re-run on a shifted grid before anything
        # is graded. An out-of-bracket interpolation is not a result.
        #
        # All three readings -- B wins, tie, B loses -- are written down in
        # docs/research-program.md under H50 and committed before launch.
        # Recorded expectation: a tie.
        ladder('shape:nsgain:8:0', [0.006, 0.012, 0.018],
               seeds=(0, 1, 2, 3, 4), study='round27-ns8')
    elif which in ('b48adam', 'b48adamseeds', 'b384brk', 'b384adam72',
                   'b384seeds', 'b384adam72seeds'):
        # ============ ROUND 25: DOES THE STEP SPEEDUP SURVIVE A LARGE
        # ============ BATCH? This is the question fil9 was bought for.
        #
        # Every practical claim this program makes reduces to two numbers,
        # and until now only ONE of them has been measured across batch:
        #
        #   per-step COST ratio   F53 measured it at 5 batches. It collapses
        #                         from 2.19x at bs=48 to 1.08x at bs=768, and
        #                         crosses 1.37x at bs=192.
        #   step SPEEDUP          measured ONLY at bs=48. F53 closed the
        #                         borrowed cost ratio and immediately opened a
        #                         borrowed speedup.
        #
        # F53's headline -- "at bs >= 192 the operator pays for itself" --
        # multiplies a measured cost by an ASSUMED-CONSTANT speedup. Round 01
        # found the entire Muon-vs-AdamW comparison changing sign with batch,
        # so assuming it is constant is not a formality. This measures it.
        #
        # DESIGN, and why it is shaped this way.
        #
        # (a) The speedup is read off AdamW's OWN loss curve, not off a
        #     parallel-curves assumption. F52 measured AdamW's slope at
        #     -0.0842/e-fold against alpha=0.75's -0.0638: the curves are
        #     demonstrably NOT parallel, so AdamW needs TWO budgets at every
        #     batch. That is the single most expensive constraint here and it
        #     is not negotiable.
        # (b) Everything is on fil9, INCLUDING a fresh bs=48 leg. The sealed
        #     bs=48 speedup is a text8 number, and F54/D2 showed the two
        #     corpora differ by +0.0199 in level -- 2.8x the effect under
        #     study. Re-measuring bs=48 on fil9 costs ~22 min (11.6 ms/step)
        #     and removes the corpus from the batch contrast entirely.
        # (c) It also fixes a real weakness in the sealed number: the bs=48
        #     AdamW 4800 cell has n=1. A one-seed endpoint on a slope is how
        #     you get a confident wrong exponent.
        # (d) Both batches are reported at 4800 steps, with each batch's own
        #     AdamW slope taken over the same [4800, 7200] interval. F51
        #     showed slopes change with budget, so the interval must match.
        # (e) alpha=0.75 is kept even though F50 puts the ladder optimum at
        #     1/2 for long budgets. The question is whether F52's 1.37x
        #     survives; changing the operator would answer a different one.
        #
        # SEALED CONSTANTS, computed from the ledger before any round-25 row
        # exists:
        #   bs=48, text8, AdamW pinned  4800 = 1.0402 (n=1)  7200 = 1.0061
        #   bs=48, text8, AdamW slope   -0.0842 per e-fold
        #   bs=48, text8, alpha=0.75    4800 = 1.0037       7200 = 0.9795
        #   bs=48, text8 SPEEDUP        4800 = 1.543x       7200 = 1.371x
        #   bs=48, fil9, 4800           alpha=0 1.0315, alpha=0.75 1.0244,
        #                               gain +0.0071  (F54/D3)
        #   bs=48 optimal lr            alpha family 0.006, AdamW 0.001
        #   round 01 at bs=384, ~1000 steps, text8:
        #     plain `muon` best 0.02  (0.01 -> 1.0243, 0.02 -> 1.0163,
        #                              0.04 -> 1.0805)
        #     `adamw`      best 0.001-0.002 (0.0005 -> 1.1155, 0.001 -> 1.0854,
        #                              0.002 -> 1.0872, 0.004 -> 1.1469)
        #   per-step cost at bs=384 (F53): adamw 103.9 ms, alpha=0.75 120.2 ms
        #                                  -> cost ratio 1.156x
        #
        # PRE-REGISTERED, before any round-25 row exists:
        #
        #   E1 every bracketed cell closes INTERIOR. Confidence: moderate.
        #      The grids are set from round 01's bs=384 priors, which were
        #      measured at ~1000 steps on text8 with a different operator.
        #
        #   E2 THE LEARNING-RATE ASYMMETRY. The alpha=0.75 optimum at bs=384
        #      is >= 0.012, at least 2x its bs=48 value of 0.006; AdamW's is
        #      <= 0.002, at most 2x its bs=48 value of 0.001. Confidence:
        #      high -- this is a replication of round 01 at a new budget, a
        #      new corpus and a new operator. Graded against the CONSTANTS
        #      0.006 and 0.001, not against a re-measurement.
        #
        #   E3 THE DECISION-RELEVANT ONE. The step speedup of alpha=0.75 over
        #      tuned AdamW at bs=384 and 4800 steps, computed on AdamW's own
        #      fil9 curve, is >= 1.15. Confidence: moderate. The sealed bs=48
        #      value at the same budget is 1.543x, so this allows the speedup
        #      to lose two thirds of its margin and still pass.
        #
        #   E4 THE DIRECTION, called in advance rather than after the fact.
        #      The bs=384 speedup at 4800 is LESS than the bs=48 speedup at
        #      4800 measured on the SAME corpus. Confidence: low-moderate --
        #      this is a coin I am calling, and it is the most likely
        #      prediction here to fail. Mechanism if TRUE: part of the
        #      operator's edge is robustness of the update DIRECTION under
        #      gradient noise, and an 8x batch buys that robustness anyway.
        #      Mechanism if FALSE: the edge is about CONDITIONING, which
        #      averaging more samples does not fix, and the operator should
        #      then be expected to hold its margin at production batch sizes.
        #      Either answer is informative, which is why it is written down.
        #
        #   E5 THE FRAME GAIN AT A LARGE BATCH -- F54 caveat 3, owed. The
        #      alpha=0.75-minus-alpha=0 gain at bs=384, 4800 steps, fil9 is
        #      POSITIVE and within [+0.002, +0.014]. Sealed reference:
        #      +0.0071 at bs=48. Confidence: moderate.
        #
        #   E6 THE BOTTOM LINE. At bs=384 the operator beats tuned AdamW on
        #      WALL CLOCK at 4800 steps -- that is, E3's measured speedup
        #      exceeds F53's measured 1.156x cost ratio at this batch.
        #      Confidence: moderate-high. This is the claim the whole program
        #      has been building toward, and it is the first time both of its
        #      two factors will have been measured at the same batch size
        #      instead of one being borrowed from another.
        #
        # NOT PREDICTED, deliberately: whether the FRAME gain rises or falls
        # with batch (E5 pins a range, not a direction), and whether AdamW's
        # loss-curve SLOPE steepens or flattens at bs=384. I have no argument
        # for either and will not manufacture one afterwards.
        B4, F9 = 384, 'fil9'
        S48A = 'round25-b48-adam-fil9'
        S384 = 'round25-b384-4800'
        S384A = 'round25-b384-adam'
        if which == 'b48adam':
            # Stage A, ~11 min. The cheap leg: re-ground the bs=48 AdamW
            # baseline on fil9 at both budgets, on round 23's own grid so the
            # comparison to the sealed text8 numbers is grid-for-grid.
            #
            # THE LOWER HALF OF THIS GRID WAS ADDED AFTER THE FIRST PASS, and
            # is recorded here rather than left in shell history. Round 23's
            # grid closed at an EDGE on fil9 at 4800 -- best 0.0007, the
            # smallest lr offered -- so it was extended down to 0.00025 until
            # the minimum was interior. That is E1 doing its job before any
            # seed was spent, not a result. The 7200 grid was already interior
            # at 0.001 and got the same two extra points for symmetry.
            for st, n in ((f'{S48A}-4800', 4800), (f'{S48A}-7200', 7200)):
                ladder('adamw',
                       [0.00025, 0.00035, 0.0005, 0.0007, 0.001, 0.0014,
                        0.002],
                       seeds=(0,), study=st, steps=n, corpus=F9, lr_a=3e-3)
        elif which == 'b48adamseeds':
            # Stage A', ~11 min. n-extend at the bracketed winner.
            lr4, lr7 = float(sys.argv[2]), float(sys.argv[3])
            for st, n, lr in ((f'{S48A}-4800', 4800, lr4),
                              (f'{S48A}-7200', 7200, lr7)):
                ladder('adamw', [lr], seeds=(1, 2, 3, 4), study=st, steps=n,
                       corpus=F9, lr_a=3e-3)
        elif which == 'b384brk':
            # Stage B, ~2 h. The bs=384 brackets at 4800, seed 0 only.
            # F30's lesson: resolve the ladder fully before spending seeds.
            ladder('adamw', [0.0007, 0.001, 0.0014, 0.002, 0.003], seeds=(0,),
                   study=f'{S384A}-4800', steps=4800, corpus=F9, B=B4,
                   lr_a=3e-3)
            for spec in ('eqns:m:inst:0', 'eqns:m:inst:0.75'):
                ladder(spec, [0.006, 0.012, 0.024, 0.048], seeds=(0,),
                       study=S384, steps=4800, corpus=F9, B=B4)
        elif which == 'b384adam72':
            # Stage C, ~1 h. AdamW's second budget -- the slope endpoint that
            # makes the speedup readable off its own curve rather than off an
            # assumption. Bracketed independently because F48 showed the lr
            # optimum moves with budget.
            ladder('adamw', [0.0007, 0.001, 0.0014, 0.002, 0.003], seeds=(0,),
                   study=f'{S384A}-7200', steps=7200, corpus=F9, B=B4,
                   lr_a=3e-3)
        elif which == 'b384seeds':
            # Stage D. n-extend all four bs=384 cells to n=5 at their own
            # bracketed optima, passed in rather than hardcoded.
            #
            # THE CONTROL GETS TWO LEARNING RATES, and that is not symmetry
            # for its own sake. The seed-0 grid closed like this:
            #     alpha=0     0.012 -> 0.9253   0.024 -> 0.9252
            #     alpha=0.75  0.012 -> 0.9199   0.024 -> 0.9231
            # alpha=0.75's minimum is clear -- 0.0032 clear of its neighbour,
            # far outside seed noise. alpha=0's is flat to 0.0001, which at
            # n=1 is a coin flip deciding which lr the control is "tuned" at.
            # Round 11 compared tuned arms against a control past its own
            # optimum and lost two of three results to it; F30's rule is that
            # an unbracketed CONTROL is as much an upper bound as an
            # unbracketed treatment. So the control is measured at n=5 at BOTH
            # candidates and the better one is used, at a cost of 39 minutes.
            a4, z, a = (float(sys.argv[2]), float(sys.argv[3]),
                        float(sys.argv[4]))
            ladder('adamw', [a4], seeds=(1, 2, 3, 4), study=f'{S384A}-4800',
                   steps=4800, corpus=F9, B=B4, lr_a=3e-3)
            ladder('eqns:m:inst:0', [z, 0.012 if z != 0.012 else 0.024],
                   seeds=(1, 2, 3, 4), study=S384, steps=4800, corpus=F9, B=B4)
            ladder('eqns:m:inst:0.75', [a], seeds=(1, 2, 3, 4), study=S384,
                   steps=4800, corpus=F9, B=B4)
        elif which == 'b384adam72seeds':
            # Stage D', split out because it is the ONLY cell that depends on
            # stage C's bracket. Keeping it separate lets stages D and C run
            # back to back without the GPU idling while a human reads a grid.
            ladder('adamw', [float(sys.argv[2])], seeds=(1, 2, 3, 4),
                   study=f'{S384A}-7200', steps=7200, corpus=F9, B=B4,
                   lr_a=3e-3)
    elif which == 'ctlbracket':
        # The bracket the control never got. `shape:power:0:0` is alpha = 0 --
        # the Muon frame, and the arm F42's entire +0.0252 headline is
        # measured against -- but it has only ONE learning rate in this study,
        # 0.012. Every arm it is compared to is bracketed; it is not.
        #
        # Found by scripts/h30_prediction.py refusing to grade P2 against an
        # unbracketed control, which is what that refusal is for. F30's rule
        # cuts both ways: an unbracketed CONTROL is as much an upper bound as
        # an unbracketed treatment, and if 0.012 is not actually Muon's best
        # here then F42's gap is overstated.
        ladder('shape:power:0:0', [0.006, 0.024])
    elif which == 'cells':
        # F42 caveat 6, owed. H28 pre-registered a 2x2 -- {g,m} x {ema,inst} --
        # and F42 reports one DIAGONAL of it as the 2x2's answer. Seeded
        # coverage is ashape:a n=5, g:ema n=5, m:inst n=5, but g:inst n=1 and
        # m:ema n=1, so neither contrast that would actually decompose SOURCE
        # from MEMORY can be evaluated:
        #
        #   ema vs inst at fixed source   needs g:ema vs g:inst  (and m:*)
        #   g vs m at fixed memory        needs g:inst vs m:inst (and *:ema)
        #
        # The n=1 numbers that exist differ by 0.0015, exactly F38's
        # within-session floor, so they are not evidence either way. Both
        # cells are already bracketed interior on seed 0, so this seeds a
        # rung rather than re-laddering.
        #
        # BOTH SEEDED AT 0.012, and for m:ema that is NOT its seed-0 argmin:
        # 0.006 scores 1.1368 against 0.012's 1.1373. The margin is 0.0005,
        # roughly a third of the within-session floor and a seventh of the
        # seed-to-seed floor, so the rung is not a real degree of freedom --
        # the same situation F40 caveat 2 resolved by measuring both rungs
        # and finding them tied at t=-0.67. 0.012 is chosen because every
        # other cell of the 2x2 is read there and a matched lr is what makes
        # the four cells comparable. If m:ema turns out to carry anything,
        # its 0.006 rung has to be seeded before that is believed.
        ladder('equil:g:inst:power:0:0', [0.012], seeds=(1, 2, 3, 4))
        ladder('equil:m:ema:power:0:0', [0.012], seeds=(1, 2, 3, 4))
    elif which == 'beta':
        # H26: sweep the whitening strength of the frame-forming input.
        #   frame:0:power:0:0 == shape:power:0:0    (Muon's frame)
        #   frame:1:power:0:0 == ashape:a:power:0:0 (AdamZ's frame)
        # both bit-exact -- verified on CPU by scripts/frame_wiring.py before
        # any GPU time was spent here. So the endpoints are wiring controls and
        # only the interior is a new measurement.
        #
        # lr is NOT inherited across beta. The endpoints optimise at different
        # lrs (0.010 vs 0.012 here), so each interior beta gets the same
        # three-point bracket and must show an interior optimum to count.
        for b in (0.25, 0.5, 0.75):
            ladder(f'frame:{b}:power:0:0', [0.006, 0.012, 0.024])
    elif which == 'reten':
        # H35: allocate the step by MEASURED RETENTION rather than by sigma.
        #
        # F59 measured rho -- the fraction of a direction's spent budget that
        # survives as net displacement -- at a 1.23x spread across the
        # spectrum where sigma spans 11.76x. The H35 derivation makes the
        # optimal gain proportional to rho, which makes Muon's flat allocation
        # approximately right and mildly head-weighting it exactly right.
        #
        # RUN ORDER IS THE POINT. gamma = 0 first, because it is the wiring
        # control and it is bit-identical to muon on CPU (25 checks in
        # scripts/reten_wiring.py). If its ledger row does not reproduce muon's
        # 1.1564 at lr=0.01, something in the GPU path differs from the CPU
        # path and NOTHING ELSE IN THIS STUDY MEANS ANYTHING. It costs one run
        # to find that out and F8 is the reason it is worth one run.
        #
        # PRE-REGISTERED (docs/research-program.md, H35), before any row:
        #   P1 reten:0 reproduces muon at lr=0.01 to within the 0.0035
        #      same-seed floor. Confidence: HIGH. It is the same operator.
        #   P2 reten:1 >= muon. Confidence: LOW-MODERATE, and deliberately so.
        #      A 1.23x reweighting is small next to the equilibration operator
        #      that collapses row imbalance from 2.3e7 to 1e3. A null is a
        #      real possibility and is recorded IN ADVANCE as one.
        #   P3 reten:-1 < muon, STRICTLY. This is the falsifier and it is the
        #      informative arm: if inverting the signal changes nothing, the
        #      signal does nothing and P1/P2 passed for unrelated reasons.
        #   P4 the gamma sweep has an interior optimum near 1.
        #
        # Every arm preserves the base operator's Frobenius norm exactly
        # (measured at 3.3e-07 worst deviation), so all of them should optimise
        # near muon's own 0.010 -- but each gets its own bracket rather than
        # inheriting one, per F30.
        #
        # AMENDMENT P5, AND WHAT WAS ON DISK WHEN IT WAS WRITTEN. Two rows
        # existed: reten:1 @ 0.005 = 1.1789 and @ 0.01 = 1.1676, both losing to
        # muon's 1.1598. NO row existed for gamma in {-1, 2, 0.5, 4}, so P5 is
        # post-hoc for P2 and strictly pre-hoc for P3 and P4 -- which is the
        # only reason it is worth writing down rather than discovering later.
        #
        # Preserving the Frobenius norm was chosen so the arm would redistribute
        # a fixed budget instead of changing the learning rate. It does that.
        # But it is not the only thing it does, and the other thing was not
        # noticed until the arm was already losing. Measured on real dumped
        # momenta (all four matrix shapes, seed 0):
        #
        #   gamma   ||out||_2 / ||o||_2      effective rank, relative
        #   +1        1.24 - 1.51             0.44 - 0.66
        #   +2        1.47 - 1.73             0.33 - 0.47
        #   -1        1.52 - 10.74            0.009 - 0.44
        #
        # Concentrating a fixed Frobenius budget onto fewer directions RAISES
        # the spectral norm, and the spectral norm is the one Muon exists to
        # control -- its contract is that every singular value is 1, and the
        # trust region that makes lr transferable is ||dW||_2. So every arm in
        # this family silently spends a larger step in the norm that governs
        # stability, and gamma = -1 spends 10.7x on proj.weight because the
        # rho >= 1e-2 clamp hands 100x gain to directions with no motion.
        #
        #   P5 P3 IS COMPROMISED AND ITS PASS MUST NOT BE READ AS A PASS.
        #      reten:-1 will lose to muon, satisfying P3 as written, for a
        #      reason that has nothing to do with retention: it puts 99% of
        #      the budget on one direction. Confidence: HIGH on the loss,
        #      which is exactly why the loss is uninformative. A falsifier
        #      that passes for a mechanism other than the one under test is
        #      not evidence, and P3 was the arm carrying the whole study.
        #
        #   P6 P4's interior optimum, if it appears, is an interior optimum in
        #      CONCENTRATION, not in retention. |gamma| = 0 concentrates least
        #      and 4 concentrates most, so a peak near 1 is what a pure
        #      spectral-norm-inflation penalty would also produce. P4 cannot
        #      separate the two hypotheses and must not be reported as if it
        #      can.
        #
        # The disambiguator is a normalisation that holds the SPECTRAL norm
        # fixed and lets the Frobenius budget fall -- same maximum step in any
        # direction, redistributed underneath. That arm is not run here; adding
        # cells to a study already in flight is how F8 happened. It is queued
        # as its own stage so it gets its own brackets and its own seal.
        ladder('reten:0', [0.01])
        for g in (1, -1, 2, 0.5, 4):
            ladder(f'reten:{g}', [0.005, 0.01, 0.02])
    elif which == 'retensnorm':
        # THE DISAMBIGUATOR. Every arm of the `reten` stage renormalises to the
        # base operator's Frobenius norm, which was chosen so the arm would
        # redistribute a fixed budget rather than disguise a learning-rate
        # change. It does that, and it also does something nobody asked for:
        # concentrating a fixed budget onto fewer directions RAISES the
        # spectral norm, which is the norm Muon exists to control. Measured on
        # real dumped momenta, gamma = +1 inflates it 1.24-1.51x and gamma = -1
        # inflates it 1.52-10.74x while collapsing the effective rank to 0.9%
        # of Muon's.
        #
        # That is fatal for the falsifier rather than merely untidy. P3 asked
        # whether inverting the retention profile HURTS, and gamma = -1 is
        # guaranteed to hurt for a reason with no retention content in it. A
        # falsifier satisfied by the wrong mechanism is not evidence.
        #
        # `snorm` divides the eigenvalue profile by its own maximum. Because
        # V diag(d) V^T is symmetric PSD its eigenvalues ARE d, so this pins
        # ||w||_2 = 1 exactly, for free, with no second decomposition -- and
        # scripts/reten_wiring.py checks that against a real SVD on 12 cells
        # rather than trusting the argument. The update becomes a pure
        # direction-dependent CONTRACTION: it can never take a larger step
        # than Muon in any direction.
        #
        # WHAT THIS ARM IS STILL CONFOUNDED BY, stated rather than hidden. It
        # shrinks the Frobenius budget, to 0.44-0.90 of Muon's depending on
        # gamma. The MEAN of that shrinkage is degenerate with the learning
        # rate and every arm here gets its own bracket, so the ladder absorbs
        # it by construction and only the SHAPE survives. What the ladder
        # cannot absorb is the PER-MATRIX spread of the shrinkage, 0.44 to
        # 0.90. That is real, and it is milder than the 1.24-10.74 spectral
        # spread it replaces, on the axis Muon's trust region is actually
        # stated in. Neither normalisation is clean alone; the pair brackets.
        #
        # PRE-REGISTERED, before any snorm row exists at any gamma or any lr:
        #   K1 reten:1:snorm BEATS reten:1:fro at their respective interior
        #      optima, by more than the 0.0035 same-seed floor. Confidence:
        #      MODERATE. fro's best is 1.1676 against muon's 1.1598, and if
        #      spectral inflation is why it lost then removing the inflation
        #      should recover most of that 0.0078. If K1 FAILS, inflation was
        #      not the mechanism and the operator is simply bad -- which is a
        #      cleaner and more useful null than the one fro could deliver.
        #   K2 reten:1:snorm >= muon. THE ACTUAL HYPOTHESIS. Confidence: LOW.
        #      It has to win while spending strictly less budget in every
        #      direction, and F60 already cut the measured decoupling this
        #      operator trades on from 9.6x to 2.8-14.8x.
        #   K3 THE REPAIRED FALSIFIER. reten:-1:snorm is WORSE than
        #      reten:1:snorm by more than the floor. Under snorm both arms
        #      hold the same maximum step, so the sign of gamma is the only
        #      thing separating them and a null here means the profile is
        #      inert. This is the arm the whole H35 line now rests on.
        #   K4 the snorm optimum sits at a HIGHER lr than muon's 0.010, since
        #      the operator strictly contracts. Confidence: HIGH -- close to
        #      arithmetic, and if it fails the grid is wrong, not the theory.
        #
        # WHAT THIS STAGE NO LONGER IS, recorded before it was ever run.
        # K3 above claims that "under snorm both arms hold the same maximum
        # step, so the sign of gamma is the only thing separating them". That
        # is false, and measuring the null-space energy is what showed it.
        # snorm rescales the eigenvalue profile but PRESERVES ITS ORDERING,
        # so on any matrix with more columns than rows the 640 structurally
        # null directions that the 1e-2 clamp hands a gain of 100 keep their
        # rank and still dominate: 99.97% of the gamma = -1 update's energy
        # on blocks.3.down.weight, against plain muon's 39.89%. The sign of
        # gamma is emphatically NOT the only thing separating the two arms,
        # and K3 would have been satisfied by the clamp constant exactly as
        # P3 was. A falsifier repaired against one confound and silent on a
        # second is not repaired.
        #
        # So this stage is superseded by `retenedge` below rather than run.
        # That is 12 GPU-runs not spent on an arm already known to be
        # unreadable, and the reasoning is left here rather than deleted
        # because the mistake it records -- fixing the confound you found and
        # assuming it was the only one -- is the same mistake twice now.
        raise SystemExit(
            "stage 'retensnorm' is superseded by 'retenedge': snorm does not "
            "repair the null-space confound, only the spectral one. See the "
            "comment above.")
    elif which == 'interact':
        # SUPERSEDED by the `h33` stage above, which predates it and is
        # methodologically stricter. This stage ran seeds 0-4 at lr=0.012
        # directly, which ASSUMES 0.012 is interior for the treatment arm;
        # `h33` brackets on seed 0 first and only then seeds, at whatever
        # lr the bracket actually selected. That is F30's rule, and this
        # stage was a regression against it.
        #
        # The grader written for this stage is kept and is the part that
        # was genuinely missing: scripts/interact_prediction.py, self-
        # tested by scripts/interact_selftest.py (16 checks). It reads the
        # same arm `h33`/`h33seeds` produce, so nothing is lost.
        raise SystemExit(
            'interact is superseded -- run `h33` to bracket, then '
            '`h33seeds <lr>` at the lr it selects, then '
            'python scripts/interact_prediction.py to grade.')
    elif which == 'retenedge':
        # THE REPAIRED FALSIFIER, second attempt. Two confounds are now known
        # in the `reten` family and this arm is the first that removes both.
        #
        # CONFOUND 1, SPECTRAL. Renormalising to the base operator's
        # Frobenius norm concentrates a fixed budget onto fewer directions
        # and so RAISES the spectral norm -- the one Muon exists to control
        # -- by 1.24-1.51x at gamma = +1 and up to 10.74x at gamma = -1.
        # `snorm` removes it exactly: V diag(d) V^T is symmetric PSD so its
        # eigenvalues ARE d, and dividing d by max(d) pins ||w||_2 = 1 with
        # no second decomposition. Checked against a real SVD on 12 cells.
        #
        # CONFOUND 2, THE NULL SPACE, and it is the larger of the two. A^T A
        # for a (384, 1024) matrix is 1024x1024 with rank at most 384, so 640
        # of its eigenvalues are zero structurally. The smallest REAL rho
        # measured across all four shapes is 0.3987, so the 1e-2 clamp sits
        # 40x below anything the data contains: it binds ONLY on those 640
        # empty directions, and what it does to them decides the arm. Update
        # energy landing in that subspace, against muon's own 39.89%:
        #
        #     gamma   -1      -0.5    0       +0.5   +1      +2
        #     clamp   99.97%  98.09%  39.89%  0.82%  0.01%   0.00%
        #     edge    70.47%  56.34%  39.89%  24.69% 13.56%  3.25%
        #
        # `clamp` is a step function at gamma = 0, not a family. Below it the
        # update is almost entirely null space; above it 40% of muon's update
        # is silently DISCARDED. `edge` clamps at the smallest rho the
        # spectrum itself contains, so the profile is continued from the
        # nearest observed value and no constant enters.
        #
        # THE DESIGN. gamma = +1 and gamma = -1 only. Same |gamma|, opposite
        # sign, identical spectral norm, identical treatment of the undefined
        # directions -- the profile's SIGN is now the only thing separating
        # them, which is the sentence K3 could not honestly say. gamma = 0 is
        # bitwise muon under both rules (asserted in reten_wiring.py), so the
        # control is already in the ledger and needs no runs.
        #
        # L1 reten:1:edge:snorm BEATS reten:1 (fro/clamp)'s 1.1676.
        #    Confidence: HIGH. Two confounds removed, both of which pushed
        #    the arm away from muon.
        # L2 reten:1:edge:snorm >= muon's 1.1598. THE HYPOTHESIS ITSELF.
        #    Confidence: LOW. It must win while spending strictly less
        #    budget in every direction than muon does.
        # L3 THE FALSIFIER. reten:1:edge:snorm and reten:-1:edge:snorm
        #    differ by more than the 0.0035 floor. If they do not, the
        #    retention profile is INERT -- weighting by it and against it
        #    are the same -- and H35 is finished on its own terms rather
        #    than on a confound's. This is the arm the line now rests on.
        # L4 both arms bracket INTERIOR on [0.01, 0.02, 0.04]. Confidence:
        #    MEDIUM. snorm strictly contracts so the optimum should move UP
        #    from muon's 0.010, which is why the grid starts there; but
        #    reten:-1 under clamp closed at the TOP of its grid and that
        #    grid was the same width.
        #
        # Every cell must close interior before it is read, per F30.
        for g in (1, -1):
            ladder(f'reten:{g}:edge:snorm', [0.01, 0.02, 0.04])
    elif which == 'retenlag':
        # The lag arms, run SECOND and separately, because they answer a
        # different question and a null on them means something different.
        #
        # retlag uses A = EMA(polar(M_t)) directly as the step, which buys the
        # retention shape and an extra filter delay in one move. lagctl is the
        # matched control: the SAME filter at the SAME timescale applied to
        # polar's INPUT instead of its output. If polar were linear the two
        # would be identical operators; CPU measurement puts them 4.9e-03
        # apart, so the contrast is real.
        #
        #   retlag > lagctl  ->  the ORDER of the nonlinearity is what pays,
        #                        which is the retention story.
        #   retlag == lagctl ->  it is a momentum schedule, and the retention
        #                        framing adds nothing. Reported as such.
        #
        # `preorth` is why this control is not optional. That arm did
        # "orthogonalise first, average second" on RAW GRADIENTS and lost
        # badly -- 1.1942 against muon's 1.1564, a gap ten times E5's entire
        # headline, ladder still improving at the edge. The failure mode is
        # understood (polar(g) lifts every noise direction to sigma = 1, and
        # averaging afterwards recovers only sqrt(T)). H35 leaves Muon's order
        # intact and filters the OUTPUT, so it should not share that fate --
        # but "should not" is what the control is for.
        ladder('retlag', [0.005, 0.01, 0.02])
        ladder('lagctl', [0.005, 0.01, 0.02])
    elif which == 'retenseeds':
        # Only after the ladders bracket INTERIOR, per F30. Takes the argmin
        # lr per arm from the command line rather than assuming they share
        # muon's, because that assumption is exactly what F30 punished.
        lr1 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
        lrm = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
        ladder('reten:1', [lr1], seeds=(1, 2, 3, 4))
        ladder('reten:-1', [lrm], seeds=(1, 2, 3, 4))
    elif which == 'eqreten':
        # H35 prediction 5, the interaction, and the one whose failure would
        # most surprise me. F59 measured sigma spread at 5.92x on the
        # equilibrated arm against 11.76x on the flat one: equilibration
        # ALREADY moves sigma toward the retention profile. If the mechanism
        # is what the derivation says, explicit retention weighting must be
        # PARTLY REDUNDANT with it, so the gain here must be SMALLER than the
        # same gamma buys on plain muon.
        #
        # This is a prediction with a direction and a comparator, not a
        # fishing expedition: a gain that is equal or larger on the
        # equilibrated arm falsifies the shared-mechanism reading.
        ladder('eqreten:0.75:0', [0.012])
        for g in (1, -1):
            ladder(f'eqreten:0.75:{g}', [0.006, 0.012, 0.024])
    elif which == 'h21b48':
        # ROUND 26: repair H21's BASELINE before pre-registering against it.
        #
        # An independent audit of scripts/h21_prediction.py found that the
        # sealed constant R_48(0.10) = 2.5 rests on a numerator measured at
        # n = 1. The down-gain at p=-0.10 carries 5 distinct seeds, but the
        # up-cost at p=+0.10 @ 0.009 is a SINGLE run. Propagating the
        # down-gain's own 95% interval alone puts R_48(0.10) anywhere between
        # roughly 0.9 and 7.5 -- an uncertainty wider than the effect N3 was
        # written to detect, which makes "R must fall below 1.25" a threshold
        # against a number the program does not actually know.
        #
        # The fix is to measure it, not to argue about it, and to do so NOW,
        # while zero bs=384 rows exist. Changing a baseline after the test
        # data lands is not pre-registration; changing it before is just
        # measurement. Ordered so the arm N3 depends on completes first.
        #
        # bs=48, 1200 steps, text8 -- identical cells to the rows already on
        # disk, so these pool rather than forming new cells. Corpus pinned
        # for the reason documented on the h21 stage below.
        ladder('shape:power:0.1:0', [0.009], seeds=(1, 2, 3, 4),
               study='round26-h21-b48top', corpus='text8')
        ladder('shape:power:0.25:0', [0.0043], seeds=(3, 4),
               study='round26-h21-b48top', corpus='text8')
        # F66's plateau claim -- "no downward tilt costs as much as one
        # seed-sd" -- rests on p=-0.40 at n=1 too. Cheaper to close it here
        # than to defend it later.
        ladder('shape:power:-0.4:0', [0.022], seeds=(1, 2, 3, 4),
               study='round26-h21-b48top', corpus='text8')
    elif which in ('h21', 'h21seeds', 'h21ctl'):
        # ============ ROUND 26: H21, THE HALF THAT WAS NEVER RUN.
        #
        # H21 says the edge of the suppression plateau is a GRADIENT-NOISE
        # boundary, and a noise boundary is not a constant of the
        # architecture -- it must move with batch size. The small-batch half
        # needed no GPU time at all: `shape:power:<p>:0` at bs=48 already
        # spans eight exponents on disk, and scripts/h21_premise.py
        # re-derives the whole asymmetry from rows that were already there
        # (F66). What is missing is the LARGE-BATCH arm, and it is the half
        # carrying the entire novelty claim.
        #
        # THE MECHANISM, restated so the grid can be checked against it. The
        # top singular directions of a minibatch average are where the
        # batch-to-batch variance concentrates. Tilting DOWN removes signal
        # and noise together from the same directions, so to first order it
        # costs nothing -- the plateau. Tilting UP amplifies the directions
        # whose signal-to-noise is already worst per unit of gain, and the
        # variance term is quadratic in the gain where the signal term is
        # linear -- the wall. Variance falls as ~1/B while signal does not,
        # so at 8x the batch the wall must SOFTEN and the basin must slide in
        # the +p direction. If the boundary instead sits in the same place at
        # 12k and 98k tokens per step, the noise story is wrong and something
        # scale-free -- conditioning, H19's territory -- is setting it.
        # Either answer is a result, which is why it is worth 20 runs.
        #
        # SEALED at bs=48, seed-0 paired against the p=0 control at its own
        # best lr, 1200 steps. Every number here was measured by
        # scripts/h21_premise.py BEFORE any bs=384 row existed:
        #
        #      p       best lr    delta vs p=0    in seed-sd (0.00267, F55)
        #     -0.40    0.0220     +0.0012          +0.4
        #     -0.25    0.0120     -0.0062          -2.3
        #     -0.10    0.0120     -0.0054          -2.0
        #      0.00    0.0100     control          --
        #     +0.10    0.0090     +0.0135          +5.1
        #     +0.25    0.0043     +0.0364         +13.6
        #     +0.90    0.0012     +0.1311         +49.1
        #
        #   asymmetry ratio R(|p|) = up-penalty / down-gain:
        #     R_48(0.10) = 2.5     R_48(0.25) = 5.9
        #
        # p = +0.40 is EXCLUDED at every batch and is not in the grid below:
        # its bs=48 optimum sits at the edge of its own bracket, and an
        # un-optimised arm inflates its own penalty (F30). p = -0.40 and
        # p = +0.90 are dropped for cost -- the ratio is read at the two
        # magnitudes that were run in BOTH directions, which is what makes
        # the asymmetry measurable at all.
        #
        # THE CONTROL IS shape:power:0:0, NOT bare `muon`, and that is not a
        # detail. p = 0 through this spec goes down the identical shaped()
        # path -- exact SVD, Frobenius renormalisation to sqrt(r) -- so the
        # exponent is the only thing that moves between arms. `muon` is a
        # Newton-Schulz arm and would confound the operator with the tilt.
        # The exponent is written as a STRING so the control's spec is
        # `shape:power:0:0` byte-for-byte, the same key the ledger already
        # carries 20 rows under; an f-string over the float 0.0 would have
        # silently opened a second, empty arm called `shape:power:0.0:0`.
        #
        # TRAP 2, which H21 names itself and which this grid exists to avoid:
        # changing the batch moves the optimal lr INDEPENDENTLY of the shape.
        # An lr inherited from bs=48 would make the boundary appear to move
        # for a reason that has nothing to do with noise, and the result
        # would be worthless. So every arm gets its OWN four-point ladder,
        # centred roughly 2-3x above that arm's own bs=48 optimum (round 01
        # measured the lr optimum rising with batch) and spanning 8x, and no
        # arm is read at all unless its optimum closes INTERIOR (F30).
        #
        # THE FIVE PRE-REGISTERED CHECKS are named N1-N5 and live in
        # scripts/h21_prediction.py, together with their thresholds and the
        # rationale for each. They are deliberately NOT restated here: this
        # file is parsed for prediction text by scale_prediction.predictions(),
        # the `h32` stage above already owns the N-series, and a second N1 in
        # this file would make scripts/side_prediction.py refuse to grade.
        # The headline is N3 -- the asymmetry ratio at |p| = 0.10 must at
        # least HALVE, R_384(0.10) < 1.25. N1 is the premise and voids the
        # rest. N5 is the falsifier and can fire. scripts/h21_selftest.py
        # drives the grader against synthetic ledgers so that each check is
        # known to be able to come out both ways.
        S21 = 'round26-h21-b384'
        B21, STEPS21 = 384, 1200
        # THE CORPUS IS PINNED, and it has to be. `ladder()` forwards to
        # `go(..., corpus=None)`, and None does NOT mean text8 -- it means
        # "ask the environment", via steepest/data.py:62-73:
        #
        #     def resolve_corpus_path(corpus=None):
        #         if corpus: ...                     # explicit wins
        #         env = os.environ.get('STEEPEST_CORPUS')
        #         if env: return env                 # <-- the hole
        #         return DEFAULT_CORPUS              # 'data/text8'
        #
        # go() hands that same value to BOTH run() (the data) and
        # harness_label() (the label), so an exported STEEPEST_CORPUS would
        # move this arm to fil9 and correctly relabel it, silently and
        # without error. That is not hypothetical here: the round-25 stages
        # above are the only other bs=384 rows in the ledger and they are
        # fil9, so this file already contains a live fil9 batch-384 study.
        # All 65 bs=48 shape:power rows this arm is read against are
        # gpt-6L-384d-6h-text8-char-seq256-bs48; measure the large batch on a
        # different corpus and the difference H21 reports is the dataset, not
        # the noise. corpus_tag('text8') == corpus_tag(None) == 'text8', so
        # pinning changes no label -- it only removes the ambient hole.
        # scripts/h21_prediction.py re-checks it from the harness strings as
        # N0, before anything else is graded.
        T8 = 'text8'
        ARMS21 = (('-0.25', [0.012, 0.024, 0.048, 0.096]),
                  ('-0.1',  [0.012, 0.024, 0.048, 0.096]),
                  ('0',     [0.010, 0.020, 0.040, 0.080]),
                  ('0.1',   [0.009, 0.018, 0.036, 0.072]),
                  ('0.25',  [0.004, 0.008, 0.016, 0.032]))
        if which == 'h21ctl':
            # STAGED START, on the audit's recommendation. All five ladders
            # are anchored at [1x, 2x, 4x, 8x] of their OWN bs=48 optimum, so
            # wherever the control lands calibrates the batch factor for all
            # of them. Direct evidence on this exact harness: muon's optimum
            # moves 0.01 -> 0.02 from bs=48 to bs=384 (2.00x, 8 replicates at
            # 0.02, ~3.6 sigma against F55's bs=384 seed sd of 0.00129) and
            # adamw's moves 2.86x. A 2-3x shift lands every arm on rung 2 or
            # 3. If this control closes at 0.020, commit the other 16 runs
            # unchanged; if it closes at 0.010 or 0.040, RE-ANCHOR all five
            # before spending the remaining ~2.3 GPU-hours. 4 runs, ~35 min,
            # against ~2.9 h for the full grid.
            p, lrs = next(a for a in ARMS21 if a[0] == '0')
            ladder(f'shape:power:{p}:0', lrs, study=S21, steps=STEPS21,
                   B=B21, corpus=T8)
        elif which == 'h21':
            # Seed 0 only, 20 runs. F30's expensive lesson: resolve the
            # ladder fully before spending seeds on it.
            for p, lrs in ARMS21:
                ladder(f'shape:power:{p}:0', lrs, study=S21, steps=STEPS21,
                       B=B21, corpus=T8)
        else:
            # n-extension, run ONLY after all five ladders close INTERIOR,
            # and only at the lr each arm actually selected -- five lrs, one
            # per arm, in the same p order as ARMS21, which is why both
            # stages read that one table instead of restating it.
            #
            # seeds 1-4 takes every arm to n=5, which is also what gives the
            # grader the bs=384 seed sd it computes for itself. It may not
            # borrow bs=48's 0.00267: F55 found the large-batch cells sitting
            # at HALF the bs=48 seed noise (0.00129), so the two batches are
            # separate noise populations and a pooled floor estimates
            # neither.
            lrs = [float(x) for x in sys.argv[2:7]]
            if len(lrs) != len(ARMS21):
                raise SystemExit(
                    f'h21seeds needs {len(ARMS21)} learning rates, one per '
                    f'arm, in the order '
                    f'{" ".join("p=" + p for p, _ in ARMS21)} -- got '
                    f'{len(lrs)}: {lrs}')
            for (p, _grid), lr in zip(ARMS21, lrs):
                ladder(f'shape:power:{p}:0', [lr], seeds=(1, 2, 3, 4),
                       study=S21, steps=STEPS21, B=B21, corpus=T8)
    else:
        raise SystemExit(f'unknown stage {which!r}')
