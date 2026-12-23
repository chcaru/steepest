"""Bounded overnight H138/H139 campaign. Default mode is read-only planning.

No torch import or GPU work in the controller, --plan, or --preflight.
Every GPU cell runs in a fresh, hidden subprocess with a deadline. The
controller holds the repository GPU lock and kills its child at the cutoff.
The worker also checks the cutoff inside training. No downloads, Git pushes,
environment installs, or changes to existing result rows are performed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sweep_order import interleave
from scripts import prereg
from scripts.publication_audit import paired_summary

STUDY = 'publication-h139'
RUN = ROOT / 'runs' / 'publication-2026-11-08'
LEDGER = ROOT / 'results' / 'ledger.jsonl'
PLAN_PATH = ROOT / 'prereg' / 'h139.json'
PROBE_PATH = ROOT / 'prereg' / 'h138.json'
SELECTION = ROOT / 'results' / 'h139-selection.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def append_record(value):
    with LEDGER.open('a',encoding='utf-8') as f:
        f.write(json.dumps(value,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())


def utc(value):
    parsed = dt.datetime.fromisoformat(value.replace('Z','+00:00'))
    if parsed.tzinfo is None: raise ValueError('deadline needs an explicit timezone')
    return parsed.astimezone(dt.timezone.utc)


def remaining(stop_at):
    return (utc(stop_at) - dt.datetime.now(dt.timezone.utc)).total_seconds()


def schedule(elapsed, budget, warmup=.05):
    q = max(0.0, min(1.0, elapsed / budget))
    return max(1e-6, q/warmup) if q < warmup else (1-q)/(1-warmup)


def config(arm, lr=None, aux=None, wd=.05, ns=None):
    return dict(arm=arm, lr=(.0075 if arm=='candidate' else .009) if lr is None else lr,
                lr_a=(.006 if arm=='candidate' else .012) if aux is None else aux,
                wd=wd, ns=(4 if arm=='candidate' else 5) if ns is None else ns)


def spec(c):
    if c['arm']=='candidate':
        return f"wd:{c['wd']:g}:mp:32:b2:0.98:eqns:m:ema:0.75:ns4"
    if c['arm']=='muon': return f"wd:{c['wd']:g}:ns:{c['ns']}"
    raise ValueError('unknown arm')


def cfg_key(c): return tuple(c[k] for k in ('arm','lr','lr_a','wd','ns'))


def bracket(profile):
    """No finite minimum or a tied/boundary minimum does not certify a bracket."""
    xs=sorted(profile)
    if len(xs)<3 or not all(math.isfinite(profile[x]) for x in xs):
        return None
    best=min(xs,key=lambda x:profile[x])
    i=xs.index(best)
    if i in (0,len(xs)-1): return None
    return best if profile[best]<min(profile[xs[i-1]],profile[xs[i+1]]) else None


def sources():
    paths = sorted(set(list((ROOT/'steepest').glob('*.py')) + [
        Path(__file__), ROOT/'experiments/h138_probe.py', ROOT/'experiments/sweep_order.py',
        ROOT/'scripts/publication_audit.py', ROOT/'scripts/cells.py', ROOT/'scripts/analyze.py',
        ROOT/'scripts/prereg.py', PLAN_PATH, PROBE_PATH]))
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in paths}


def validated_plan():
    """The design must be readable in a source archive without Git or a corpus."""
    for p in (PLAN_PATH, PROBE_PATH):
        defects=prereg.check_record(read(p))
        if defects: raise ValueError(f'{p.stem}: {defects}')
    plan=read(PLAN_PATH)
    if set(plan['design']['tuning_seeds']) & set(plan['design']['confirmation_seeds']):
        raise ValueError('tuning and confirmation seeds overlap')
    return plan


def preflight(require_seal=False):
    plan=validated_plan()
    if not (ROOT/'.git').exists():
        raise ValueError('preflight requires a Git checkout of steepest')
    src=sources()
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if require_seal:
        for name in src:
            # Git's clean filter handles CRLF checkouts. Runtime byte hashes
            # remain in provenance and are checked again by every child.
            blob=subprocess.run(['git','rev-parse',f'{head}:{name}'],cwd=ROOT,capture_output=True,text=True)
            actual=subprocess.check_output(['git','hash-object','--path='+name,name],cwd=ROOT,text=True)
            if blob.returncode or blob.stdout.strip()!=actual.strip():
                raise ValueError(f'unsealed science source: {name}; commit before GPU')
    corpus=ROOT/plan['design']['corpus']
    if not corpus.is_file() or corpus.stat().st_size != 100_000_000:
        raise ValueError('expected repository-local text8; no implicit downloads')
    return dict(code_commit=head, source_sha256=src, corpus=str(corpus.relative_to(ROOT)),
                corpus_sha256=digest(corpus), cache_sha256=digest(Path(str(corpus)+'.npy')))


def authorized_window(not_before, stop_at, now=None):
    plan=read(PLAN_PATH)['design']
    if utc(not_before)!=utc(plan['not_before']) or utc(stop_at)!=utc(plan['stop_at']):
        raise ValueError('window must match the sealed November 8 authorization')
    now=now or dt.datetime.now(dt.timezone.utc)
    if now<utc(not_before): raise ValueError('too early: GPU work is deferred')
    if (utc(stop_at)-now).total_seconds()<300: raise ValueError('window ended or too little time remains')


def foreign_gpu_pids(allowed=()):
    p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                     capture_output=True,text=True,timeout=10)
    if p.returncode: raise RuntimeError('cannot inspect GPU processes: '+p.stderr.strip())
    return sorted({int(x.strip()) for x in p.stdout.splitlines() if x.strip().isdigit()}-set(allowed))


def warm_gpu_check():
    # nvidia-smi utilization is a trailing sample. Give the just-finished
    # cell time to age out, without allowing a foreign compute process.
    for attempt in range(10):
        if foreign_gpu_pids(): raise RuntimeError('foreign CUDA process; refusing contention')
        p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,timeout=10)
        if p.returncode or len(p.stdout.splitlines()) != 1:
            raise RuntimeError('expected one inspectable GPU')
        if float(p.stdout.strip()) <= 10: return
        if attempt<9: time.sleep(2)
    raise RuntimeError('GPU remains busy before cell; no training started')


def worker_guard(job):
    if remaining(job['stop_at']) < 45 or (RUN/'STOP').exists():
        raise TimeoutError('campaign stop/deadline reached')


def supervise(proc, stop_at, stop_file, foreign_check=foreign_gpu_pids, poll=30):
    """Bound the child even if CUDA hangs. Killing the parent is not a stop API."""
    try:
        while proc.poll() is None:
            if remaining(stop_at)<45 or Path(stop_file).exists():
                raise TimeoutError('deadline/STOP: terminating active cell')
            try: proc.wait(timeout=min(poll,max(.05,remaining(stop_at)-45)))
            except subprocess.TimeoutExpired:
                foreign=foreign_check((proc.pid,))
                if foreign: raise RuntimeError(f'foreign GPU processes during cell: {foreign}')
    finally:
        if proc.poll() is None: proc.kill(); proc.wait(timeout=15)


def train_cell(job):
    """Direct synchronized wall-clock training; no calibration-based step proxy.

The loop is intentionally local to this experiment. Schedule progress is wall
fraction, measured after each completed step. Every step synchronization is
inside the measured budget on both arms. Final evaluation is outside it.
"""
    import torch
    from steepest import train as T
    c=job['config']; budget=job['budget']; corpus=str(ROOT/job['provenance']['corpus'])
    setup_start=time.perf_counter()
    data=T.get_data(corpus,256,48)
    # Cold kernels/allocator warmed on a disposable model and private generators.
    T.measure_step_cost(spec(c),c['lr'],c['lr_a'],data,cal=8,warm=24)
    model,main,aux=T._build(spec(c),c['lr'],c['lr_a'],job['seed'],data,384,6,6,256)
    gen=torch.Generator(device='cuda').manual_seed(job['seed']+1)
    bm=[g['lr'] for g in main.param_groups]; ba=[g['lr'] for g in aux.param_groups]
    torch.cuda.synchronize(); start=time.perf_counter(); elapsed=0.; steps=0
    setup_seconds=start-setup_start
    last_loss=None
    while elapsed < budget:
        if steps % 16 == 0: worker_guard(job)
        scale=schedule(elapsed,budget)
        for g,b in zip(main.param_groups,bm): g['lr']=b*scale
        for g,b in zip(aux.param_groups,ba): g['lr']=b*scale
        x,y=data.batch('train',gen)
        with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(x,y)
        loss.backward(); main.step(); aux.step()
        main.zero_grad(set_to_none=True); aux.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        steps+=1; elapsed=time.perf_counter()-start
        last_loss=loss
    main.assert_stepped(); T.assert_split_fired(main)
    worker_guard(job)
    val=T.evaluate(model,data,T.eval_gen(),iters=T.EVAL_ITERS)
    if not math.isfinite(val) or not torch.isfinite(last_loss).item():
        raise ValueError('nonfinite training/validation result')
    out=dict(spec=spec(c),lr=c['lr'],lr_a=c['lr_a'],seed=job['seed'],steps=steps,
             val=val,wall=elapsed,budget=budget,throughput=steps/elapsed,
             batch=48,harness='gpt-6L-384d-6h-text8-char-seq256-bs48',
             eval=f'fixed{T.EVAL_SEED}x{T.EVAL_ITERS}',shape='wall-linear',warmup=.05,
             config=c,phase=job['phase'],det=True,setup_and_warm_seconds=setup_seconds,
             schedule_note='linear in synchronized training wall; first step uses multiplier 1e-6')
    # Reserved current-model test window is never read for tuning or selection.
    # Historical fil9 studies used this text, so this is not a program-wide virgin set.
    if job['phase']=='confirmation':
        import copy
        import numpy as np
        test=copy.copy(data)
        arr=np.load(str(ROOT/job['provenance']['corpus'])+'.npy',mmap_mode='r')
        test.va=torch.from_numpy(arr[95_000_000:100_000_000].copy()).to('cuda')
        out['test_val']=T.evaluate(model,test,torch.Generator(device='cuda').manual_seed(20261108),iters=120)
        out['test_eval']='text8[95M:100M]-seed20261108x120'
        if not math.isfinite(out['test_val']): raise ValueError('nonfinite test result')
        out['selection_sha256']=job['selection_sha256']
    out['evaluation_seconds']=time.perf_counter()-start-elapsed
    return out


def observer_control(job):
    import torch
    from steepest import train as T
    from experiments.h138_probe import CHAMPION, MomentObserver
    def run(observed):
        obs=MomentObserver((128,)) if observed else None
        def callback(i,m,o,a):
            if i%16==0: worker_guard(job)
            if obs: obs(i,m,o,a)
        m,_,main,aux,_=T.train_model(CHAMPION,.0075,lr_a=.006,steps=128,seed=job['seed'],
                                      shape='lin',corpus=str(ROOT/job['provenance']['corpus']),
                                      on_step=callback,quiet=True)
        # Capture the whole training state, not only validation loss.
        def cpu(x):
            if torch.is_tensor(x): return x.detach().cpu().clone()
            if isinstance(x,dict): return {k:cpu(v) for k,v in x.items()}
            if isinstance(x,list): return [cpu(v) for v in x]
            return x
        return cpu([m.state_dict(),main.state_dict(),aux.state_dict(),main._k,main._n_upd,
                    torch.get_rng_state(),torch.cuda.get_rng_state()])
    a,b=run(False),run(True)
    def same(x,y):
        if torch.is_tensor(x): return torch.equal(x,y)
        if isinstance(x,dict): return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
        if isinstance(x,list): return len(x)==len(y) and all(same(u,v) for u,v in zip(x,y))
        return x==y
    passed=same(a,b)
    return dict(seed=job['seed'],observer_state_equal=passed,steps=128)


def worker(path):
    job=read(path)
    authorized_window(read(PLAN_PATH)['design']['not_before'],job['stop_at'])
    if job['provenance']['source_sha256'] != sources(): raise ValueError('science source changed')
    worker_guard(job)
    # Must be set before importing torch; parent is a stdlib-only controller.
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    from steepest import train as T
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    T.enable_determinism(warn_only=False)
    device_identity=subprocess.check_output(
        ['nvidia-smi','--query-gpu=uuid,driver_version','--format=csv,noheader,nounits'],
        text=True,timeout=10).strip()
    started=dt.datetime.now(dt.timezone.utc).isoformat()
    if job['kind']=='control': out=observer_control(job)
    elif job['kind']=='probe':
        from experiments.h138_probe import run_probe
        out=run_probe(job['seed'],job['steps'],str(ROOT/job['provenance']['corpus']),
                      on_step_guard=lambda i,*args:worker_guard(job) if i%16==0 else None)
    else: out=train_cell(job)
    out.update(provenance=job['provenance'],kind=job['kind'],cell_id=job['cell_id'],
               utc_started=started,utc_finished=dt.datetime.now(dt.timezone.utc).isoformat(),
               schema='h138-v1' if job['kind']!='train' else 'h139-v1',
               study='publication-h138' if job['kind']!='train' else STUDY,
               environment=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                                cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(0),
                                gpu_uuid_and_driver=device_identity,threads=torch.get_num_threads(),
                                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    atomic_json(job['result_path'],out)


class Campaign:
    def __init__(self, stop_at, provenance):
        self.stop_at,self.provenance=stop_at,provenance
        self.plan=read(PLAN_PATH)['design']; self.rows=[]
        RUN.mkdir(parents=True,exist_ok=True)
        self.index={}
        for line in LEDGER.read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r.get('study') in (STUDY,'publication-h138'):
                if r['provenance'] != provenance: raise ValueError('cannot mix campaign provenance')
                if r['cell_id'] in self.index: raise ValueError('duplicate campaign cell')
                self.index[r['cell_id']]=r

    def cell(self, kind, seed, c=None, phase=None, steps=None):
        identity=dict(kind=kind,seed=seed,config=c,phase=phase,steps=steps,
                      budget=self.plan['budget_seconds'] if kind=='train' else None)
        ident=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
        if ident in self.index:
            if self.index[ident].get('valid_wall_budget') is False:
                raise RuntimeError('recorded cell failed its wall budget; no silent rerun')
            return self.index[ident]
        if remaining(self.stop_at) < (self.plan['budget_seconds']+120 if kind=='train' else 900):
            raise TimeoutError('insufficient time for another complete cell')
        if (RUN/'STOP').exists(): raise TimeoutError('STOP file present')
        warm_gpu_check()
        job=dict(identity,cell_id=ident,stop_at=self.stop_at,provenance=self.provenance,
                 result_path=str(RUN/(ident+'.json')))
        if phase=='confirmation': job['selection_sha256']=digest(SELECTION)
        jobpath=RUN/(ident+'-job.json'); atomic_json(jobpath,job)
        print(f"START {kind} {phase or ''} seed={seed} {c or ''}",flush=True)
        log=(RUN/(ident+'.log')).open('w',encoding='utf-8')
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__)), '--worker',str(jobpath)],
                              cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
        try:
            supervise(proc,self.stop_at,RUN/'STOP')
            if proc.returncode: raise RuntimeError(f'cell failed; see {ident}.log (exit {proc.returncode})')
        except BaseException as e:
            append_record(dict(study='publication-failed-attempt',schema='publication-failure-v1',
                               cell_id=ident,attempt=identity,provenance=self.provenance,
                               utc_failed=dt.datetime.now(dt.timezone.utc).isoformat(),
                               reason=f'{type(e).__name__}: {e}',log=str((RUN/(ident+'.log')).relative_to(ROOT))))
            raise
        finally:
            if proc.poll() is None: proc.kill(); proc.wait(timeout=15)
            log.close()
        result=read(job['result_path'])
        if result['cell_id']!=ident: raise ValueError('wrong worker output')
        if kind=='train':
            result['valid_wall_budget']=self.plan['budget_seconds']<=result['wall']<=self.plan['budget_seconds']*1.005
        append_record(result)
        self.index[ident]=result
        if result.get('valid_wall_budget') is False:
            raise RuntimeError('wall budget tolerance exceeded; invalid cell preserved in ledger')
        print(f"DONE {kind} seed={seed} val={result.get('val')} wall={result.get('wall')}",flush=True)
        return result

    def measured(self,c):
        rs=[r for r in self.index.values() if r.get('phase')=='tuning'
            and r.get('config')==c and r['seed'] in self.plan['tuning_seeds']]
        return len(rs)==len(self.plan['tuning_seeds'])

    def measure(self, configs):
        # Drop cached cells BEFORE ordering: skipping them afterwards would
        # destroy balance when one arm has more cached neighbors than another.
        cells=[(c['arm'],c,s) for c in configs for s in self.plan['tuning_seeds']
               if not any(r.get('phase')=='tuning' and r.get('config')==c and r['seed']==s
                          for r in self.index.values())]
        needed=len(cells)*(self.plan['budget_seconds']+60)+self.plan['confirmation_reserve_seconds']
        if cells and remaining(self.stop_at)<needed:
            raise TimeoutError('next full tuning batch plus confirmation reserve will not fit')
        for _,c,s in interleave(cells,seed=self.plan['order_seed']):
            self.cell('train',s,c,'tuning')

    def mean(self,c):
        rows=[r for r in self.index.values() if r.get('phase')=='tuning' and r.get('config')==c]
        if len(rows)!=len(self.plan['tuning_seeds']) or {r['seed'] for r in rows}!=set(self.plan['tuning_seeds']):
            raise ValueError('mean requested before interleaved tuning measurements finished')
        if any(r.get('valid_wall_budget') is False for r in rows):
            raise RuntimeError('invalid tuning wall budget; no silent exclusion')
        if max(r['throughput'] for r in rows)/min(r['throughput'] for r in rows)>1.06:
            raise ValueError('tuning cohort throughput spread >6%; no selection')
        return st.mean(r['val'] for r in rows)

    def tune(self):
        grids=self.plan['initial_grids']
        cells=[config(arm,lr,aux) for arm in ('muon','candidate')
               for lr in grids[arm]['lr'] for aux in grids[arm]['lr_a']]
        self.measure(cells)
        chosen={a:min((c for c in cells if c['arm']==a),key=self.mean) for a in ('muon','candidate')}
        # Coordinate searches are repeated after every move. This is a local,
        # conditional bracket, not a claim of a global optimum over all knobs.
        for round_index in range(self.plan['max_tuning_rounds']):
            proposals=[]; axes={}
            for arm,c in chosen.items():
                for key in ('lr','lr_a','wd'):
                    vals=sorted(set([c[key]/self.plan['extension_factor'],c[key],c[key]*self.plan['extension_factor']]))
                    if min(vals)<=0: raise ValueError('nonpositive tuning grid')
                    cs=[dict(c,**{key:x}) for x in vals]
                    axes[(arm,key)]=cs; proposals.extend(cs)
                if arm=='muon':
                    cs=[dict(c,ns=k) for k in self.plan['muon_ns_grid']]
                    axes[(arm,'ns')]=cs; proposals.extend(cs)
            self.measure(list({cfg_key(c):c for c in proposals}.values()))
            changes={}
            for arm,c in chosen.items():
                nearby=[x for (a,_),xs in axes.items() if a==arm for x in xs]
                best=min(nearby,key=self.mean)
                continuous_ok=all(bracket({x[k]:self.mean(x) for x in axes[(arm,k)]})==c[k]
                                  for k in ('lr','lr_a','wd'))
                if cfg_key(best)!=cfg_key(c) or not continuous_ok: changes[arm]=best
            if not changes:
                profiles=[dict(arm=a,axis=k,cells=[dict(config=c,mean=self.mean(c)) for c in cs])
                          for (a,k),cs in axes.items()]
                selected=dict(provenance=self.provenance,configs=chosen,profiles=profiles,
                            tuning_seed_set=self.plan['tuning_seeds'],round=round_index,
                            note='local coordinate brackets; baseline NS selected from preregistered finite set')
                if SELECTION.exists() and read(SELECTION)!=selected:
                    raise ValueError('refusing to change an existing confirmation selection')
                atomic_json(SELECTION,selected)
                return chosen
            chosen.update(changes)
        raise ValueError('tuning not locally bracketed within sealed rounds; no confirmation')

    def run(self):
        probes=read(PROBE_PATH)['design']
        for seed in probes['control_seeds']:
            if not self.cell('control',seed,steps=128)['observer_state_equal']:
                raise ValueError('observer changed the training state; campaign stopped')
        # Primary performance question first; diagnostics cannot consume its budget.
        try:
            chosen=self.tune()
        except (TimeoutError,ValueError) as e:
            # A boundary result does not become a finding just because the
            # night is ending. Keep the reason and use remaining time on H138.
            atomic_json(RUN/'incomplete-tuning.json',dict(reason=str(e),provenance=self.provenance))
            print('H139 INCOMPLETE: '+str(e),flush=True)
        else:
            confirm=[(arm,c,s) for arm,c in chosen.items() for s in self.plan['confirmation_seeds']]
            for _,c,s in interleave(confirm,seed=self.plan['order_seed']+1):
                self.cell('train',s,c,'confirmation')
        for seed in probes['probe_seeds']: self.cell('probe',seed,steps=probes['steps'])


def validate_confirmation(rows, plan, selected, selection_hash):
    """Reject incomplete/changed cohorts and recheck brackets from measured rows."""
    design=plan['design']; seeds=set(design['confirmation_seeds'])
    cr=[r for r in rows if r.get('study')==STUDY and r.get('phase')=='confirmation']
    by={a:[r for r in cr if r['config']['arm']==a] for a in ('muon','candidate')}
    if len(cr)!=2*len(seeds) or any(len(v)!=len(seeds) or {r['seed'] for r in v}!=seeds for v in by.values()):
        raise ValueError('incomplete or duplicate confirmation cohort')
    if selected['tuning_seed_set']!=design['tuning_seeds']:
        raise ValueError('selection tuning seeds differ')
    environments={json.dumps(r['environment'],sort_keys=True) for r in cr}
    if len(environments)!=1: raise ValueError('mixed runtime environments')
    for r in cr:
        c=selected['configs'][r['config']['arm']]
        if r['config']!=c or r['selection_sha256']!=selection_hash or r['provenance']!=selected['provenance']:
            raise ValueError('confirmation differs from frozen selection/provenance')
        expected=dict(spec=spec(c),lr=c['lr'],lr_a=c['lr_a'],budget=design['budget_seconds'],
                      batch=48,eval='fixed20240115x120',shape='wall-linear',warmup=.05,det=True,
                      schema='h139-v1',harness=plan['harness'],test_eval='text8[95M:100M]-seed20261108x120')
        if any(r.get(k)!=v for k,v in expected.items()): raise ValueError('mixed confirmation context')
        if not all(math.isfinite(r[k]) for k in ('wall','throughput','val','test_val')) or r['steps']<1:
            raise ValueError('invalid numeric confirmation measurement')
        if not math.isclose(r['throughput'],r['steps']/r['wall'],rel_tol=1e-12):
            raise ValueError('throughput does not match steps/wall')
    expected_axes={('muon',k) for k in ('lr','lr_a','wd','ns')} | {('candidate',k) for k in ('lr','lr_a','wd')}
    profiles=selected['profiles']
    if len(profiles)!=7 or {(p['arm'],p['axis']) for p in profiles}!=expected_axes:
        raise ValueError('missing selection bracket profiles')
    for p in profiles:
        center=selected['configs'][p['arm']]; axis=p['axis']
        vals=design['muon_ns_grid'] if axis=='ns' else [center[axis]/2,center[axis],center[axis]*2]
        expected=[dict(center,**{axis:x}) for x in vals]
        if sorted(cfg_key(x['config']) for x in p['cells'])!=sorted(map(cfg_key,expected)):
            raise ValueError('wrong conditional bracket configurations')
        profile={}
        for cell in p['cells']:
            rs=[r for r in rows if r.get('study')==STUDY and r.get('phase')=='tuning' and r.get('config')==cell['config']]
            if len(rs)!=len(design['tuning_seeds']) or {r['seed'] for r in rs}!=set(design['tuning_seeds']):
                raise ValueError('incomplete or duplicate tuning evidence')
            if any(r['provenance']!=selected['provenance'] or r['budget']!=design['budget_seconds'] for r in rs):
                raise ValueError('mixed tuning provenance/budget')
            if max(r['throughput'] for r in rs)/min(r['throughput'] for r in rs)>1.06:
                raise ValueError('contaminated tuning cohort')
            mean=st.mean(r['val'] for r in rs)
            if not math.isfinite(mean) or mean!=cell['mean']: raise ValueError('selection profile does not reproduce ledger')
            profile[cell['config'][axis]]=mean
        if axis=='ns':
            if profile[center[axis]]!=min(profile.values()): raise ValueError('NS selection not optimal on its sealed grid')
        elif bracket(profile)!=center[axis]: raise ValueError('selection minimum is not interior')
    return by


def separation_verdict(summary):
    if summary['zero_variance']: return 'INCONCLUSIVE'
    if summary['ci95'][1]<0 and summary['exact_sign_flip_p']<=.05: return 'CONFIRMED'
    if summary['ci95'][0]>0 and summary['exact_sign_flip_p']<=.05: return 'REFUTED'
    return 'INCONCLUSIVE'


def grade():
    rows=[json.loads(x) for x in LEDGER.read_text(encoding='utf-8').splitlines() if x.strip()]
    plan=read(PLAN_PATH); seeds=plan['design']['confirmation_seeds']
    cr=[r for r in rows if r.get('study')==STUDY and r.get('phase')=='confirmation']
    lines=['H139: prospective matched-wall confirmation','=== verdict ===']
    by={a:[r for r in cr if r['config']['arm']==a] for a in ('muon','candidate')}
    complete=all(len(v)==len(seeds) and {r['seed'] for r in v}==set(seeds) for v in by.values())
    validation_error=None
    if complete:
        try: by=validate_confirmation(rows,plan,read(SELECTION),digest(SELECTION))
        except (ValueError,KeyError,OSError) as e:
            validation_error=str(e); complete=False
    if complete:
        gap=paired_summary({r['seed']:r['val'] for r in by['muon']},{r['seed']:r['val'] for r in by['candidate']})
        test=paired_summary({r['seed']:r['test_val'] for r in by['muon']},{r['seed']:r['test_val'] for r in by['candidate']})
        wall=max(abs(r['wall']/r['budget']-1) for r in cr)
        spread=max(max(r['throughput'] for r in v)/min(r['throughput'] for r in v)-1 for v in by.values())
        wall_ok=wall<=.005 and all(r['wall']>=r['budget'] for r in cr)
        valid=wall_ok and spread<=.06
        lines += [f"P1  {separation_verdict(gap) if valid else 'NOT GRADED'}  validation mean delta={gap['mean']:+.8f}",
                  f"P2  {separation_verdict(test) if valid else 'NOT GRADED'}  secondary test mean delta={test['mean']:+.8f}",
                  f"P3  {'CONFIRMED' if wall_ok else 'REFUTED'}  max wall excess={wall:.6f}",
                  f"P4  {'CONFIRMED' if spread<=.06 else 'REFUTED'}  throughput range={spread:.6f}"]
        report=dict(complete=True,valid=valid,validation=gap,test=test,wall_excess=wall,throughput_range=spread)
    else:
        reason=validation_error or 'confirmation incomplete; no inference from partial seeds'
        lines += [f'P{i}  NOT GRADED  {reason}' for i in range(1,5)]
        report=dict(complete=False,counts={k:len(v) for k,v in by.items()},validation_error=validation_error)
    lines+=['',json.dumps(report,indent=2,allow_nan=False)]
    output='\n'.join(lines)+'\n'
    if not prereg.check_grader_output(plan,output)['ok']: raise ValueError('H139 prediction correspondence failed')
    (ROOT/'results/h139_grade.txt').write_text(output,encoding='utf-8')
    pr=read(PROBE_PATH); ps=pr['design']['probe_seeds']; cs=pr['design']['control_seeds']
    controls=[r for r in rows if r.get('study')=='publication-h138' and r.get('kind')=='control']
    probes=[r for r in rows if r.get('study')=='publication-h138' and r.get('kind')=='probe']
    if len({json.dumps(r['provenance'],sort_keys=True) for r in controls+probes})>1:
        raise ValueError('mixed H138 provenance')
    ctl=len(controls)==len(cs) and {r['seed'] for r in controls}==set(cs) and all(r['observer_state_equal'] for r in controls)
    pc=len(probes)==len(ps) and {r['seed'] for r in probes}==set(ps)
    pl=['H138: observational metric probe','=== verdict ===',
        'P1  '+('REFUTED' if any(not r['observer_state_equal'] for r in controls) else
                 'CONFIRMED' if ctl else 'NOT GRADED')+'  whole-state observation control']
    if pc and ctl:
        distance=st.median(r['observations'][-1]['median_relative_distance'] for r in probes)
        pl.append(f"P2  {'CONFIRMED' if distance<=.2 else 'REFUTED'}  median relative IID-reference distance={distance:.8f}")
    else: pl.append('P2  NOT GRADED  probe/control seed set incomplete')
    po='\n'.join(pl)+'\n'
    if not prereg.check_grader_output(pr,po)['ok']: raise ValueError('H138 prediction correspondence failed')
    (ROOT/'results/h138_grade.txt').write_text(po,encoding='utf-8')
    print(output); print(po)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--plan',action='store_true',help='print the registered design only (default)')
    mode.add_argument('--preflight',action='store_true',help='also verify checkout, corpus and cache')
    mode.add_argument('--run',action='store_true'); mode.add_argument('--grade',action='store_true')
    mode.add_argument('--worker'); ap.add_argument('--not-before'); ap.add_argument('--stop-at')
    args=ap.parse_args()
    if args.worker: return worker(args.worker)
    if args.grade: return grade()
    if not args.run:
        description=dict(design=validated_plan()['design'],probe=read(PROBE_PATH)['design'])
        if args.preflight:
            description['provenance']=preflight(require_seal=True)
        print(json.dumps(description,indent=2))
        print('PREFLIGHT PASSED. No GPU work.' if args.preflight else
              'PLAN ONLY. No source seal, corpus check or GPU work.')
        return
    if not args.not_before or not args.stop_at: raise ValueError('explicit start and hard stop are required')
    authorized_window(args.not_before,args.stop_at)
    provenance=preflight(require_seal=True)
    from steepest import gpulock
    gpulock.acquire('publication H138/H139; hard stop '+args.stop_at)
    try:
        Campaign(args.stop_at,provenance).run()
    except BaseException as e:
        atomic_json(RUN/'campaign-status.json',dict(status='stopped',reason=f'{type(e).__name__}: {e}'))
        raise
    else:
        atomic_json(RUN/'campaign-status.json',dict(status='finished',
                    note='Inspect graders: finished does not imply every prediction was graded.'))
    finally:
        gpulock.release()
        grade()


if __name__=='__main__': main()
