"""Observational replacement for H134, preregistered as H138.

The historical probe enabled snr0.25 to obtain a gradient-square buffer.
That token changes the update. Its saved output is historical data from
the intervened arm, not a measurement of the champion.

This observer maintains private row/column gradient-square EMAs. It never
changes optimizer state, parameters, gradients, or RNG. Ratios are compared
to an explicitly conditional IID-noise reference; proximity is not a test
that the true signal is zero. Startup corrections average the finite-time
Nesterov gains instead of dividing by the final gain.

The overnight runner owns launch, provenance, locking and persistence.
Importing this module never launches training or reads a corpus.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

CHAMPION = 'wd:0.05:mp:32:b2:0.98:eqns:m:ema:0.75:ns4'


def noise_gain(beta, step=None):
    """Nesterov variance gain under independent, stationary unit noise."""
    tail = 1.0 if step is None else 1.0 - beta ** (2 * (step - 1))
    return (1-beta*beta)**2 + beta**4 * (1-beta)/(1+beta) * tail


class MomentObserver:
    def __init__(self, marks, beta=0.95, beta2=0.98):
        self.marks = set(marks)
        self.beta, self.beta2 = beta, beta2
        self.shadow = {}
        self.snapshots = []
        self.null_sum = self.signal_sum = self.mass = 0.0
        self.steps = 0

    @torch.no_grad()
    def __call__(self, index, model, main, aux):
        t = index + 1
        if t != self.steps + 1:
            raise ValueError('observer must see every step exactly once')
        self.steps = t
        b, b2 = self.beta, self.beta2
        self.null_sum = b2*self.null_sum + (1-b2)*noise_gain(b, t)
        self.signal_sum = b2*self.signal_sum + (1-b2)*(1-b**(t+1))**2
        self.mass = b2*self.mass + (1-b2)
        names = {id(p):name for name,p in model.named_parameters()}
        for group in main.param_groups:
            if group.get('b2', 0.95) != b2 or group['momentum'] != b:
                raise ValueError('observer/optimizer timescales differ')
            if group.get('equil_snr', 0) or group.get('equil_sub', 0):
                raise ValueError('H138 requires the unmodified champion')
            for p in group['params']:
                if p.grad is None:
                    continue
                state = main.state[p]
                if 'vm' not in state or state['t2'] != t:
                    raise ValueError('missing or late optimizer statistic')
                sq = p.grad.detach().float().square()
                r, c = sq.mean(1), sq.mean(0)
                if id(p) not in self.shadow:
                    self.shadow[id(p)] = [torch.zeros_like(r), torch.zeros_like(c), names[id(p)]]
                sr, sc, _ = self.shadow[id(p)]
                sr.mul_(b2).add_(r, alpha=1-b2)
                sc.mul_(b2).add_(c, alpha=1-b2)
        if t in self.marks:
            self.snapshots.append(self.snapshot(main))

    @torch.no_grad()
    def snapshot(self, main):
        values, layers = [], []
        for group in main.param_groups:
            for p in group['params']:
                if id(p) not in self.shadow:
                    continue
                sr, sc, name = self.shadow[id(p)]
                vm = main.state[p]['vm'].double()
                r = vm.mean(1) / sr.double().clamp_min(1e-30)
                c = vm.mean(0) / sc.double().clamp_min(1e-30)
                values.extend((r, c))
                layers.append(dict(name=name, shape=list(p.shape),
                                   row_median=r.median().item(), column_median=c.median().item()))
        if not values:
            raise ValueError('observer measured no coordinates')
        rho = torch.cat(values)
        q = torch.quantile(rho, torch.tensor([.05,.25,.5,.75,.95], device=rho.device, dtype=rho.dtype))
        k = self.null_sum / self.mass
        return dict(step=self.steps, coordinates=rho.numel(),
                    rho_quantiles=dict(zip(('q05','q25','q50','q75','q95'),q.tolist())),
                    iid_noise_reference=k, constant_signal_reference=self.signal_sum/self.mass,
                    fraction_below_iid_reference=(rho<k).double().mean().item(),
                    fraction_within_20pct_iid_reference=((rho/k-1).abs()<=.2).double().mean().item(),
                    median_relative_distance=abs(q[2].item()/k-1), per_layer=layers,
                    interpretation='descriptive ratio; IID/stationary reference is not an identified SNR')


def run_probe(seed, steps, corpus, *, on_step_guard=None):
    from steepest import train as T
    obs = MomentObserver((steps//8, steps//2, steps))
    def callback(i, model, main, aux):
        if on_step_guard is not None:
            on_step_guard(i, model, main, aux)
        obs(i, model, main, aux)
    model, data, main, aux, wall = T.train_model(
        CHAMPION, .0075, lr_a=.006, steps=steps, seed=seed,
        corpus=corpus, shape='lin', quiet=True, on_step=callback)
    val = T.evaluate(model, data, T.eval_gen(), iters=T.EVAL_ITERS)
    return dict(seed=seed, spec=CHAMPION, lr=.0075, lr_a=.006,
                steps=steps, val=val, wall=wall, observations=obs.snapshots,
                eval=f'fixed{T.EVAL_SEED}x{T.EVAL_ITERS}', det=T.DETERMINISTIC)


if __name__ == '__main__':
    raise SystemExit('Run the sealed H138 stage with experiments/publication_campaign.py; '
                     'this module is not an unregistered launcher.')
