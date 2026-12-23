"""Rebuild the paper's tables from the original runs and check the scalar proof.

    python -B paper/tables.py           # fail on a stale audit or table
    python -B paper/tables.py --write   # replace marked tables in the manuscript
"""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from scripts import cycle_certificate as cycle
from scripts import publication_audit as audit


def verified():
    report = audit.evidence()
    saved = (ROOT / 'results/publication-audit.json').read_text(encoding='utf-8')
    if saved != json.dumps(report, indent=2, allow_nan=False) + '\n':
        raise ValueError('stale evidence, run python -B scripts/publication_audit.py --check')
    return report


def markdown(headers, rows):
    def line(cells):
        if len(cells) != len(headers):
            raise ValueError('incomplete table row')
        return '| ' + ' | '.join(cells) + ' |'
    return '\n'.join([line(headers),line(['---']+['---:']*(len(headers)-1)),
                      *(line(r) for r in rows)])


def interval(s):
    lo,hi = s['ci95']
    return f'[{lo:+.6f}, {hi:+.6f}]'


POLAR = [('NS5 to SVD','F39-accuracy'), ('SVD to factored','F40-exact-preconditioning'),
         ('Factored to full','F88-elementwise-residual')]


def tables(report):
    rows = {r['id']:r for r in report['comparisons']}
    def stats(s):
        return [f"{s['mean']:+.6f}", f"{s['sd']:.6f}", interval(s)]
    polar = []
    for name,key in POLAR:
        s=rows[key]['statistics']
        polar.append([name, str(s['n']), *stats(s), f"{s['exact_sign_flip_p']:.4f}"])
    memory = []
    for name,row in rows.items():
        if name.startswith('H71-'):
            s = row['statistics']
            memory.append([f"{row['arm_a']['lr']:g}", f"{s['a_mean']:.6f}",
                           f"{s['b_mean']:.6f}", *stats(s)])
    checks = [[f'Deadband {tau}',*stats(rows['H91-deadband-'+tau]['statistics'])]
              for tau in ('0.01','0.03','0.1')]
    checks.append(['Candidate vs. Muon', *stats(rows['M2-clean-headline']['statistics'])])
    boxes, _, _ = cycle.certify()
    proof = [[str(i),cycle.decimal(a),cycle.decimal(b)] for i,(a,b) in enumerate(boxes)]
    return {
        'polar': markdown(['Change','n','Mean','SD','95% interval','Flip p'],polar),
        'memory': markdown(['Rate','Instant','EMA','Mean change','SD','95% interval'],memory),
        'checks': markdown(['Change','Mean','SD','95% interval'],checks),
        'cycle': markdown(['Iterations','Lower endpoint','Upper endpoint'],proof),
    }


def check(write=False):
    report = verified()
    path = HERE/'manuscript.md'
    original = updated = path.read_text(encoding='utf-8')
    for key, table in tables(report).items():
        start,end = f'<!-- table {key} -->',f'<!-- end {key} -->'
        updated,n = re.subn(re.escape(start)+'.*?'+re.escape(end),
                            f'{start}\n{table}\n{end}',updated,flags=re.S)
        if n != 1:
            raise ValueError(f'expected one {key} table, found {n}')
    if write:
        path.write_text(updated,encoding='utf-8')
    elif original != updated:
        raise ValueError('stale manuscript tables, run python -B paper/tables.py --write')
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    check(ap.parse_args().write)
    print('VERIFIED source hashes, paired tables, sensitivity results and four-cycle intervals.')
