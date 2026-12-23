"""Regenerate the publication evidence table from saved measurements (CPU, stdlib).

This is a reanalysis, never a training run. No missing measurement is filled in.
Old files remain untouched. Comparisons use explicit cohorts and paired seeds.
Run with --write to refresh results/publication-audit.{json,txt}.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from cells import paired_stats
from analyze import by_seed

HARNESS = 'gpt-6L-384d-6h-text8-char-seq256-bs48'
EVAL = 'fixed20240115x120'
PROTECTED = ('study', 'harness', 'batch', 'steps', 'eval', 'budget',
             'device', 'lr_a', 'det', 'shape')


def paired_summary(a, b):
    """B minus A; refuse mismatched seeds, nonfinite input and pseudo-replication."""
    if set(a) != set(b) or len(a) < 2:
        raise ValueError('need identical seed sets with at least two seeds')
    seeds = sorted(a)
    if not all(math.isfinite(x) for v in (a, b) for x in v.values()):
        raise ValueError('nonfinite measurement')
    diffs = [b[s] - a[s] for s in seeds]
    p = paired_stats(diffs)
    # Exact paired sign-flip test, descriptive for historical/selected contrasts.
    # Its randomization/symmetry assumption is distinct from Student-t normality.
    perm_p = None
    if len(diffs) <= 16:
        target = abs(sum(diffs))
        perm_p = sum(abs(sum(s * x for s, x in zip(signs, diffs)))
                     >= target - 1e-14
                     for signs in itertools.product((-1, 1), repeat=len(diffs))) / 2**len(diffs)
    # At df=2 the two-sided Student-t p has this exact closed form.
    p_df2 = (1 - abs(p.t) / math.sqrt(p.t * p.t + 2)
             if p.df == 2 and math.isfinite(p.t) else None)
    return dict(n=p.n, seeds=seeds, a_values=[a[s] for s in seeds],
                b_values=[b[s] for s in seeds], a_mean=st.mean(a.values()),
                b_mean=st.mean(b.values()), differences=diffs,
                mean=p.mean, sd=p.sd, sem=p.se, t=p.t if math.isfinite(p.t) else None, df=p.df,
                ci95=[p.lo, p.hi], t_critical=p.crit,
                zero_variance=p.zero_variance,
                separated=not p.zero_variance and (p.hi < 0 or p.lo > 0),
                exact_sign_flip_p=perm_p, t_p_df2=p_df2)


def load_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def source_hash(path):
    """Hash UTF-8 text with LF endings, as stored in Git (including the final LF)."""
    return hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def load_lines(relative):
    return [dict(json.loads(line), _line=i)
            for i, line in enumerate((ROOT / relative).read_text(encoding='utf-8').splitlines(), 1)
            if line.strip()]


def uniform_context(rows):
    """Presence is part of identity; absent does not mean a default or null."""
    keys = {tuple((k in r, json.dumps(r.get(k), sort_keys=True))
                  for k in PROTECTED) for r in rows}
    if len(keys) != 1:
        raise ValueError('mixed recorded configurations')
    return next(iter(keys))


def old_comparison(name, path, study, steps, spec_a, lr_a, spec_b, lr_b,
                   seeds, *, historical_harness=False):
    rows = load_lines(path)
    def select(spec, lr):
        chosen = [r for r in rows if r.get('study') == study
                  and r.get('spec') == spec and r.get('lr') == lr
                  and r.get('steps') == steps and r.get('eval') == EVAL
                  and r.get('seed') in seeds
                  and (not historical_harness or r.get('harness') == HARNESS)]
        if not chosen or set(r['seed'] for r in chosen) != set(seeds):
            raise ValueError(f'{name}: incomplete cohort for {spec}')
        context = uniform_context(chosen)
        grouped = {s: [r for r in chosen if r['seed'] == s] for s in seeds}
        means = {s: st.mean(r['val'] for r in rs) for s, rs in grouped.items()}
        return chosen, context, grouped, means
    ar, ac, ag, av = select(spec_a, lr_a)
    br, bc, bg, bv = select(spec_b, lr_b)
    if ac != bc:
        raise ValueError(f'{name}: incompatible recorded configurations')
    if any(r.get('budget') is not None for r in ar+br):
        raise ValueError(f'{name}: time budget in a fixed-step comparison')
    if historical_harness and any((r['batch'], r['device'], r['lr_a']) != (48, 'rtx5090', .003)
                                  for r in ar+br):
        raise ValueError(f'{name}: unexpected round 21 settings')
    return dict(id=name, label='VERIFIED reanalysis; not a new replication',
                source=path, study=study, steps=steps,
                arm_a=dict(spec=spec_a, lr=lr_a), arm_b=dict(spec=spec_b, lr=lr_b),
                selected_lines=dict(a=[r['_line'] for r in ar], b=[r['_line'] for r in br]),
                repeats_per_seed=dict(a={s:len(v) for s,v in ag.items()},
                                      b={s:len(v) for s,v in bg.items()}),
                context={k: {'present': ac[i][0], 'value': json.loads(ac[i][1])}
                         for i,k in enumerate(PROTECTED)},
                statistics=paired_summary(av, bv))


def budget_context():
    """Descriptive round 01 rows. Different step counts, no paired inference."""
    rows = load_lines('results/ledger.jsonl')
    arms = []
    for study, batch, budget, muon, rate in [('cheap',48,32,'ns:5',.01),
                                             ('compute',384,120,'muon',.02)]:
        for spec, lr in [('adamw',.001), (muon,rate)]:
            grid = [r for r in rows if r.get('study') == study and r.get('eval') == EVAL
                    and r.get('budget') == budget and r.get('batch') == batch
                    and r.get('spec') == spec and r.get('device') == 'rtx5090'
                    and r.get('harness') == HARNESS.replace('bs48',f'bs{batch}')]
            # The original six-seed compute table pools missing and explicit
            # auxiliary rates. Retain only seeds with the field on BOTH sides.
            seeds = list(range(6) if study == 'cheap' else range(2,6))
            selected = [r for r in grid if r['lr'] == lr and r['seed'] in seeds]
            if len(selected) != len(seeds) or {r['seed'] for r in selected} != set(seeds):
                raise ValueError(f'incomplete {study}/{spec} time cohort')
            uniform_context([{k:v for k,v in r.items() if k != 'steps'} for r in selected])
            aux = .001 if spec == 'adamw' else .003
            if any(('lr_a' in r if study == 'cheap' else r.get('lr_a') != aux)
                   for r in selected):
                raise ValueError('unexpected auxiliary rate metadata')
            values = by_seed(selected)
            walls = [r['wall'] for r in selected]
            arms.append(dict(study=study, spec=spec, budget=budget, batch=batch, lr=lr,
                             auxiliary_rate=selected[0].get('lr_a', 'missing'),
                             lines=[r['_line'] for r in selected], seeds=seeds,
                             mean=st.mean(values), sd=st.stdev(values),
                             wall_range=[min(walls),max(walls)]))
    return arms


def subset(row, seeds):
    """Drop the same seed(s) from both arms, retaining the original pairing."""
    data = row['statistics']
    def extract(key):
        values = dict(zip(data['seeds'], data[key], strict=True))
        return {s:values[s] for s in seeds}
    return paired_summary(extract('a_values'), extract('b_values'))


def evidence():
    ledger, study = 'results/ledger.jsonl', 'round21-ashape'
    out = []
    for name, a, alr, b, blr, n in [
        ('F39-accuracy', 'muon', .01, 'shape:power:0:0', .012, 5),
        ('F40-exact-preconditioning', 'shape:power:0:0', .012,
         'vsplit:r1:power:0:0', .012, 5),
        ('F88-elementwise-residual', 'vsplit:r1:power:0:0', .012,
         'ashape:a:power:0:0', .012, 10),
    ]:
        out.append(old_comparison(name, ledger, study, 1200, a, alr, b, blr,
                                  list(range(n)), historical_harness=True))
    path, study = 'results/ledger_h70.jsonl', 'round39-h70'
    memory = ('eqns:m:inst:0.75', 'eqns:m:ema:0.75')
    rates = [.003, .0045, .006, .012]
    matching = [r for r in load_lines(path) if r.get('study') == study and
                r.get('spec') in memory and r.get('steps') == 4800 and r.get('eval') == EVAL]
    uniform_context(matching)
    if len(matching) != 32 or {r['lr'] for r in matching} != set(rates):
        raise ValueError('H71 grid changed, check omissions and repeated seeds')
    for lr in rates:
        name = 'H71-memory' if lr == .006 else f'H71-memory-{lr:g}'
        out.append(old_comparison(name, path, study, 4800, memory[0], lr,
                                  memory[1], lr, list(range(2500,2504))))
    for tau in ('0.01', '0.03', '0.1'):
        out.append(old_comparison('H91-deadband-'+tau, path, study, 4800,
                                 'b2:0.98:eqns:m:ema:0.75', .006,
                                 f'db:{tau}:b2:0.98:eqns:m:ema:0.75', .006,
                                 list(range(4300,4303))))
    a, b, timing = {}, {}, {}
    for arm, lr, target in [('muon', .009, a), ('champ', .006, b)]:
        grid = load_json(f'results/clean_bracket_{arm}.json')
        if (min(grid, key=lambda r:r['val'])['lr'] != lr
                or not min(r['lr'] for r in grid) < lr < max(r['lr'] for r in grid)
                or not all(r['arm'] == arm and r['seed'] == 5300 and r['det'] is True for r in grid)):
            raise ValueError('M2 bracket configuration or optimum changed')
        rs = [r for r in grid if r['lr'] == lr]
        if len(rs) != 1 or rs[0]['seed'] != 5300 or rs[0]['det'] is not True:
            raise ValueError('M2 bracket input changed')
        target[5300] = rs[0]['val']
        timing[arm] = rs[0]['wall']
    for arm, seed, lr, val in load_json('results/clean_headline_seeds.json'):
        target = a if arm == 'muon' else b
        if arm not in ('muon','champ') or seed in target or lr != (.009 if arm == 'muon' else .006):
            raise ValueError('M2 confirmation input changed')
        target[seed] = val
    if set(a) != {5300,5301,5302} or set(b) != set(a):
        raise ValueError('M2 seed set changed')
    out.append(dict(id='M2-clean-headline', label='VERIFIED reanalysis; matched steps only',
                    source=['results/clean_bracket_champ.json', 'results/clean_bracket_muon.json',
                            'results/clean_headline_seeds.json'], steps=9600,
                    limitations=['confirmation JSON omits full configuration and timing',
                                 'tuning seed 5300 is included; not an independent confirmation set',
                                 'context reconstructed from clean_bracket.py and M2 prose, not certified from rows'],
                    seed_5300_seconds=timing, statistics=paired_summary(a,b)))
    files = sorted({p for r in out for p in ([r['source']] if isinstance(r['source'],str) else r['source'])})
    by_id = {r['id']:r for r in out}
    def memory_deltas(name):
        s = by_id[name]['statistics']
        return dict(zip(s['seeds'], s['differences'], strict=True))
    sensitivity = {'F40-seeds-1-4':subset(by_id['F40-exact-preconditioning'],range(1,5)),
                   'F88-seeds-5-9':subset(by_id['F88-elementwise-residual'],range(5,10)),
                   'H71-interaction-0.006-minus-0.003':paired_summary(
                       memory_deltas('H71-memory-0.003'), memory_deltas('H71-memory')),
                   'M2-without-tuning':subset(by_id['M2-clean-headline'],[5301,5302])}
    return dict(schema='publication-audit-v2', scope=dict(harness=HARNESS, eval=EVAL,
                budget='matched steps; no compute-superiority claim'),
                source_encoding='SHA-256 of UTF-8 text with LF line endings',
                sources={p:source_hash(ROOT/p) for p in files},
                comparisons=out, sensitivity=sensitivity, round01_context=budget_context())


def render(report):
    lines = ['PUBLICATION EVIDENCE AUDIT',
             'VERIFIED reanalysis of stored measurements; no GPU runs.',
             'All differences are B minus A; lower validation loss is better.',
             'Small-sample Student-t intervals; historical selection is not corrected.',
             'Sign-flip p is descriptive, not a preregistered historical decision rule.', '']
    for r in report['comparisons']:
        s=r['statistics']
        t='undefined' if s['t'] is None else f"{s['t']:+.5f}"
        lines += [r['id'], f"  n={s['n']} mean={s['mean']:+.8f} sd={s['sd']:.8f} sem={s['sem']:.8f}",
                  f"  t={t}, df={s['df']}, 95% CI [{s['ci95'][0]:+.8f}, {s['ci95'][1]:+.8f}]",
                  f"  separated={s['separated']} exact sign-flip p={s['exact_sign_flip_p']}"]
        if s['t_p_df2'] is not None:
            lines.append(f"  exact df=2 two-sided t p={s['t_p_df2']:.8f}")
        lines.append('')
    lines.append('Exploratory subsets of the above comparisons, not independent replications')
    for name,s in report['sensitivity'].items():
        lines.append(f"{name}  n={s['n']} mean={s['mean']:+.8f} sd={s['sd']:.8f} "
                     f"95% CI [{s['ci95'][0]:+.8f}, {s['ci95'][1]:+.8f}]")
    lines += ['', 'Round 01 descriptive context only: nominal time budgets, unmatched steps']
    for r in report['round01_context']:
        lines.append(f"{r['study']} {r['spec']} lr={r['lr']} mean={r['mean']:.6f} "
                     f"sd={r['sd']:.6f} n={len(r['seeds'])} wall={r['wall_range'][0]:.2f}"
                     f"..{r['wall_range'][1]:.2f} s")
    return '\n'.join(lines)+'\n'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    report=evidence()
    text=render(report)
    print(text)
    paths={ROOT/'results/publication-audit.json':json.dumps(report,indent=2,allow_nan=False)+'\n',
           ROOT/'results/publication-audit.txt':text}
    if a.write:
        for p,s in paths.items(): p.write_text(s,encoding='utf-8')
    if a.check:
        for p,s in paths.items():
            if not p.exists() or p.read_text(encoding='utf-8') != s:
                raise SystemExit(f'stale or missing: {p.relative_to(ROOT)}')


if __name__ == '__main__': main()
