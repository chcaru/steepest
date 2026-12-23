"""CPU-only tests and deliberate faults for the publication instruments.

No corpus loading, CUDA work, or new test framework. Synthetic results below
exercise the grader and are never written to the research ledger.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import publication_audit as A
from scripts import cycle_certificate as orbit
from experiments import publication_campaign as C

checks=0
def check(ok,label):
    global checks
    if not ok: raise AssertionError(label)
    checks+=1
    print('PASS '+label)

def rejects(fn,label):
    try: fn()
    except (ValueError,TimeoutError,KeyError): check(True,label)
    else: check(False,label)


def statistics_tests():
    plan=subprocess.run([sys.executable,'-B',str(ROOT/'experiments/publication_campaign.py'),'--plan'],
                        check=True,capture_output=True,text=True)
    check('PLAN ONLY' in plan.stdout and '"provenance":' not in plan.stdout,
          'read-only design preview makes no source or corpus claim')
    conflict=subprocess.run([sys.executable,'-B',str(ROOT/'experiments/publication_campaign.py'),
                             '--plan','--preflight'],capture_output=True,text=True)
    check(conflict.returncode==2, 'MUTATION: conflicting preview and execution modes rejected')
    report=A.evidence()
    evidence={r['id']:r['statistics'] for r in report['comparisons']}
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as td:
        f=Path(td)/'ledger'
        f.write_bytes(b'one\ntwo\n')
        digest=A.source_hash(f)
        f.write_bytes(b'one\r\ntwo\r\n')
        check(A.source_hash(f)==digest, 'audit survives a CRLF checkout')
        f.write_bytes(b'one\r\nthree\r\n')
        check(A.source_hash(f)!=digest, 'MUTATION: changed source content changes digest')
    boxes,bound,k=orbit.certify()
    check(k==35 and len(boxes)==5 and bound<1, 'rational four-cycle certificate and basin entry')
    rejects(lambda:orbit.certify((orbit.Q('0.68'),orbit.Q('0.681'))),
            'MUTATION: reject a box missing the cycle')
    check(all(d<0 for d in evidence['F40-exact-preconditioning']['differences']),
          'every same-rate SVD input pair is negative')
    check(evidence['F39-accuracy']['n']==5, 'repeated seed zero counts once')
    rates=[r for r in report['comparisons'] if r['id'].startswith('H71-')]
    check([r['arm_a']['lr'] for r in rates]==[.003,.0045,.006,.012] and
          all(r['arm_a']['lr']==r['arm_b']['lr'] for r in rates),
          'H71 contains the complete matched-rate grid')
    check([sum(d<0 for d in r['statistics']['differences']) for r in rates]==[0,4,4,4],
          'H71 learning-rate sign change reproduced')
    interaction=report['sensitivity']['H71-interaction-0.006-minus-0.003']
    check(interaction['n']==4 and max(interaction['differences'])<0 and
          math.isclose(interaction['mean'],-.00406276931365),
          'within-seed H71 difference of differences, four independent units')
    check(all(min(rates,key=lambda r:r['statistics'][side])['arm_a']['lr']==.006
              for side in ('a_mean','b_mean')), 'both H71 sample minima are interior')
    check([r['seeds'] for r in report['round01_context']]==[list(range(6))]*2+[list(range(2,6))]*2,
          'round 01 context never pools missing and present auxiliary rates')
    check(report['sensitivity']['M2-without-tuning']['seeds']==[5301,5302],
          'M2 sensitivity drops tuning seed from both arms')
    m=evidence['M2-clean-headline']
    check(m['n']==3 and m['ci95'][0]<0<m['ci95'][1], 'M2 interval crosses zero at df=2')
    check(abs(m['t_p_df2']-.0572474225)<1e-9, 'M2 exact small-sample p reproduces')
    check(m['mean']+1.96*m['sem']<0, 'MUTATION: normal critical value would falsely claim separation')
    check(all(not s['separated'] for k,s in evidence.items() if k.startswith('H91-')), 'all H91 deadband intervals cross zero')
    check(evidence['F88-elementwise-residual']['separated'], 'F88 residual is retained, not erased by an older null')
    rejects(lambda:A.paired_summary({0:1,1:2},{0:1,2:2}), 'MUTATION: mismatched seed sets rejected')
    rejects(lambda:A.paired_summary({0:1,1:2},{0:1,1:math.nan}), 'MUTATION: nonfinite loss rejected')
    rejects(lambda:A.uniform_context([{'eval':None},{}]), 'MUTATION: missing metadata is not null metadata')
    z=A.paired_summary({0:1.,1:1.},{0:1.,1:1.})
    check(z['t'] is None and C.separation_verdict(z)=='INCONCLUSIVE', 'zero-variance comparison does not invent confidence')
    json.dumps(z,allow_nan=False)


def synthetic_campaign():
    plan=C.read(C.PLAN_PATH); design=plan['design']
    chosen={a:C.config(a) for a in ('muon','candidate')}
    provenance={'synthetic':True}; rows=[]; profiles=[]
    seen=set()
    for a,c in chosen.items():
        for key in ('lr','lr_a','wd')+(('ns',) if a=='muon' else ()):
            vals=design['muon_ns_grid'] if key=='ns' else [c[key]/2,c[key],c[key]*2]
            cells=[]
            for x in vals:
                cc=dict(c,**{key:x}); loss=1.+(.01 if x!=c[key] else 0)
                cells.append(dict(config=cc,mean=loss))
                if C.cfg_key(cc) not in seen:
                    for seed in design['tuning_seeds']:
                        rows.append(dict(study=C.STUDY,phase='tuning',config=cc,seed=seed,val=loss,
                                         throughput=30.,budget=240,provenance=provenance))
                    seen.add(C.cfg_key(cc))
            profiles.append(dict(arm=a,axis=key,cells=cells))
    selected=dict(configs=chosen,profiles=profiles,provenance=provenance,tuning_seed_set=design['tuning_seeds'])
    for arm,c in chosen.items():
        for i,seed in enumerate(design['confirmation_seeds']):
            val=1. if arm=='muon' else .98+i*.0001
            rows.append(dict(study=C.STUDY,phase='confirmation',config=c,seed=seed,val=val,test_val=val+.02,
                             throughput=30.,steps=7200,wall=240.,budget=240,provenance=provenance,
                             environment={'synthetic':True},selection_sha256='synthetic',
                             spec=C.spec(c),lr=c['lr'],lr_a=c['lr_a'],batch=48,eval='fixed20240115x120',
                             shape='wall-linear',warmup=.05,det=True,schema='h139-v1',harness=plan['harness'],
                             test_eval='text8[95M:100M]-seed20261108x120'))
    return rows,plan,selected


def campaign_tests():
    check(C.schedule(0,240)==1e-6 and C.schedule(12,240)==1 and C.schedule(240,240)==0, 'wall-linear schedule endpoints')
    check(C.bracket({1:3,2:1,4:2})==2, 'strict interior minimum accepted')
    check(C.bracket({1:1,2:2,4:3}) is None, 'MUTATION: boundary optimum rejected')
    check(C.bracket({1:1,2:1,4:2}) is None, 'MUTATION: tied optimum cannot certify bracket')
    d=C.read(C.PLAN_PATH)['design']
    before=C.utc(d['not_before'])-dt.timedelta(seconds=1)
    rejects(lambda:C.authorized_window(d['not_before'],d['stop_at'],before), 'GPU window rejects daytime launch')
    rejects(lambda:C.authorized_window(d['not_before'],'2026-11-08T19:00:00Z',before), 'GPU window rejects a later cutoff')
    C.authorized_window(d['not_before'],d['stop_at'],C.utc(d['not_before']))
    check(True,'authorized 1 AM PST opening accepted')
    rows,plan,selected=synthetic_campaign()
    C.validate_confirmation(rows,plan,selected,'synthetic')
    check(True,'complete measured brackets and frozen eight-seed cohort accepted')
    by={a:{r['seed']:r['val'] for r in rows if r.get('phase')=='confirmation' and r['config']['arm']==a} for a in ('muon','candidate')}
    check(C.separation_verdict(A.paired_summary(by['muon'],by['candidate']))=='CONFIRMED','synthetic clear benefit is detected')
    rejects(lambda:C.validate_confirmation(rows[:-1],plan,selected,'synthetic'),'MUTATION: favorable partial confirmation cannot be graded')
    for key,value in [('config',C.config('candidate',lr=.3)),('provenance',{'changed':True}),
                      ('budget',120),('eval','changed'),('selection_sha256','changed'),
                      ('environment',{'changed':True}),('throughput',99.)]:
        mutated=copy.deepcopy(rows); mutated[-1][key]=value
        rejects(lambda:C.validate_confirmation(mutated,plan,selected,'synthetic'),'MUTATION: changed '+key+' rejected')
    mutated=copy.deepcopy(selected); mutated['profiles'][0]['cells'][0]['mean']=.5
    rejects(lambda:C.validate_confirmation(rows,plan,mutated,'synthetic'),'MUTATION: fabricated bracket mean rejected')
    rejects(lambda:C.validate_confirmation(rows+rows[-1:],plan,selected,'synthetic'),'MUTATION: duplicate confirmation rejected')
    rejects(lambda:C.validate_confirmation(rows[1:],plan,selected,'synthetic'),'MUTATION: missing tuning evidence rejected')
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as td:
        for reason in ('deadline','STOP','foreign'):
            stop=Path(td)/'STOP'
            if reason=='STOP': stop.write_text('stop')
            until=dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=44 if reason=='deadline' else 90)
            proc=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'],
                                  creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            try:
                C.supervise(proc,until.isoformat(),stop,
                            foreign_check=lambda allowed:[999] if reason=='foreign' else [],poll=.05)
            except (TimeoutError,RuntimeError): pass
            check(proc.poll() is not None,reason+' guard terminates its actual child')
            if stop.exists(): stop.unlink()


def adaptive_controller_test():
    """Drive the actual tuning/confirmation ordering with synthetic cells only."""
    class FakeCampaign(C.Campaign):
        def __init__(self):
            self.plan=C.read(C.PLAN_PATH)['design']; self.provenance={'synthetic':True}
            self.stop_at='2026-11-08T18:00:00Z'; self.index={}; self.events=[]
        def cell(self,kind,seed,c=None,phase=None,steps=None):
            key=(kind,seed,C.cfg_key(c) if c else None,phase)
            if key in self.index: return self.index[key]
            if phase=='confirmation':
                check(C.SELECTION.exists(),'selection exists before confirmation cell')
            row=dict(kind=kind,seed=seed,config=c,phase=phase,observer_state_equal=True)
            if c:
                target=C.config(c['arm'])
                # Force an NS move on round one, followed by rebracketing.
                row.update(val=1.+sum(math.log2(c[k]/target[k])**2 for k in ('lr','lr_a','wd'))
                           +.01*(c['ns']-4)**2,throughput=30.)
            self.index[key]=row; self.events.append(row)
            return row
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as td:
        old_selection,old_run,old_remaining=C.SELECTION,C.RUN,C.remaining
        try:
            C.SELECTION=Path(td)/'selection.json'; C.RUN=Path(td); C.remaining=lambda _:100000
            fake=FakeCampaign(); fake.run()
            confirm=[r for r in fake.events if r['phase']=='confirmation']
            check(len(confirm)==16 and {r['seed'] for r in confirm}==set(fake.plan['confirmation_seeds']),
                  'adaptive controller executes all eight confirmation pairs after tuning')
            selected=C.read(C.SELECTION)
            check(selected['configs']['muon']['ns']==4 and selected['round']==1,
                  'NS move forces a second round of conditional brackets')
            n_before=len(fake.events); fake.run()
            check(len(fake.events)==n_before,'identical resume reuses completed cells without duplication')
            C.remaining=lambda _:1
            fresh=FakeCampaign()
            rejects(lambda:fresh.tune(),'insufficient time refuses a tuning batch before any cell')
            check(not fresh.events,'reserve refusal spends no synthetic cell')
        finally:
            C.SELECTION,C.RUN,C.remaining=old_selection,old_run,old_remaining


def observer_tests():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from steepest.model import GPT
    from steepest.train import build_opt
    from experiments.h138_probe import MomentObserver, CHAMPION, noise_gain
    check(not torch.cuda.is_available(),'CUDA hidden for all preparation tests')
    def same(x,y):
        if torch.is_tensor(x): return torch.equal(x,y)
        if isinstance(x,dict): return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
        if isinstance(x,(list,tuple)): return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
        return x==y
    def trajectory(observe=False,fault=False,snr=False):
        torch.manual_seed(17)
        model=GPT(27,d=24,nl=1,nh=3,T=8)
        main,aux=build_opt(CHAMPION+(':snr0.25' if snr else ''),model,.0075,.006)
        obs=MomentObserver((1,16,65)) if observe else None
        gen=torch.Generator().manual_seed(18)
        for i in range(65):
            x=torch.randint(27,(2,8),generator=gen); y=torch.randint(27,(2,8),generator=gen)
            model(x,y).backward(); main.step(); aux.step()
            if obs: obs(i,model,main,aux)
            if fault and i==16:
                with torch.no_grad(): next(model.parameters()).add_(.001)
            main.zero_grad(set_to_none=True); aux.zero_grad(set_to_none=True)
        main.assert_stepped()
        state=copy.deepcopy([model.state_dict(),main.state_dict(),aux.state_dict(),main._k,main._n_upd,
                             gen.get_state(),torch.get_rng_state()])
        return state,obs
    original,_=trajectory()
    observed,obs=trajectory(observe=True)
    check(same(original,observed),'passive observer preserves all CPU training state through two refresh boundaries')
    check(len(obs.snapshots)==3 and all(s['coordinates']>0 for s in obs.snapshots),'observer emits every requested nonempty checkpoint')
    check(not same(original,trajectory(observe=True,fault=True)[0]),'MUTATION: trajectory check catches an observer parameter write')
    check(not same(original,trajectory(snr=True)[0]),'historical snr0.25 probe actually changes training')
    b=.95
    check(abs(noise_gain(b,1)-(1-b*b)**2)<1e-15,'finite-time IID reference has correct first step')
    # Exact variance of the impulse response, not a noisy Monte Carlo fit.
    for n in (2,10,100):
        weights=[1-b*b]+[(1-b)*b**(j+1) for j in range(1,n)]
        check(abs(sum(x*x for x in weights)-noise_gain(b,n))<1e-14,f'IID variance equals squared impulse response at step {n}')
    # Linear reduction/EMA identity is a possible implementation optimization,
    # not a measured speed claim and not adopted by the confirmation arm.
    gen=torch.Generator().manual_seed(30); full=torch.zeros(64,32); row=torch.zeros(64); col=torch.zeros(32)
    for _ in range(100):
        sq=torch.randn(64,32,generator=gen).square()
        full.mul_(.98).add_(sq,alpha=.02)
        row.mul_(.98).add_(sq.mean(1),alpha=.02); col.mul_(.98).add_(sq.mean(0),alpha=.02)
    error=max((full.mean(1)-row).abs().max().item(),(full.mean(0)-col).abs().max().item())
    check(error<1e-6,'factorized EMA reduction agrees within CPU float32 rounding; speed unmeasured')
    print(f'MEASURED CPU synthetic reduction maximum absolute error: {error:.9g}')


if __name__=='__main__':
    (ROOT/'runs').mkdir(exist_ok=True)
    statistics_tests(); campaign_tests(); adaptive_controller_test(); observer_tests()
    print(f'PASS {checks} publication checks; no GPU training performed.')
