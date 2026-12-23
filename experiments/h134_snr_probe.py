"""H134 mechanism probe: how much of the gradient is SIGNAL, per row, for real?

`scripts/snr_wiring.py` measured vm/vg at 20x spread on a 24-step CPU toy. That
number cannot be read as physics for two reasons, and both are fixable here.

  1. `vm` is built from the RAW momentum buffer, not from m_hat -- the
     `1 - beta**t` correction is applied later, to `m`, and never enters `vm`.
     So at small t the numerator is depressed by (1 - 0.95^t)^2 and the ratio
     reads far more pessimistic than the truth. At t = 24 that factor is 0.50.
  2. T=64/B=8 is 512 tokens per step against the real harness's 12,288. Noise
     variance falls like 1/batch, so the toy is ~24x noisier by construction.

What the ratio MEANS. Write g = s + n with n zero-mean minibatch noise. The
Nesterov blend u = (1-b)(1+b) g_t + b^2 buf_{t-1} has unit gain on s and, for
iid n, variance ratio

    Var(u)/sigma^2 = (1-b)^2 (1+b)^2 + b^4 (1-b)/(1+b)  =  0.03039 at b = 0.95

so E[u^2] = s^2 + 0.03039 sigma^2 while E[g^2] = s^2 + sigma^2. The ratio

    rho = E[u^2] / E[g^2]

therefore runs from 0.03039 (pure noise) to 1 (pure signal), and inverting it
gives the per-row signal-to-noise ENERGY ratio directly:

    s^2/sigma^2 = (rho - k) / (1 - rho),      k = 0.03039

That inversion is the point of this probe. `rho` is what the operator can see;
s^2/sigma^2 is what the theory is about.

WHAT THE ANSWER DECIDES. The `snr<gamma>` token interpolates the metric's
source between vm (gamma = 0, the champion) and vg (gamma = 0.75, which is
`src='g'`, measured at +0.0039 by R38-L). Whether the useful direction is
gamma > 0 or gamma < 0 depends on whether rows differ in reliability by enough
to matter and on where the bulk sits:

  - rho near k for nearly every row  ->  vm is dominated by its own noise
    floor, the champion is equilibrating on NOISE MAGNITUDE, and subtracting
    the floor (H135) is the move rather than reweighting by a power.
  - rho well above k with wide spread ->  the gate has real signal to promote
    and the power-law form is enough.

Run:  python experiments/h134_snr_probe.py [--steps 3000]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

import steepest.train as T  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Var(u)/sigma^2 for the Nesterov blend at momentum b, iid noise.
def noise_gain(b):
    return (1 - b) ** 2 * (1 + b) ** 2 + b ** 4 * (1 - b) / (1 + b)


def snapshot(opt, b1, tag, out):
    """Read rho off the optimizer's own buffers, per row and per column.

    `vm` is EMA_b2[m*m] on the RAW m, so the momentum's own bias correction
    (1 - b1**t)^2 has to be divided out here or every early snapshot reports a
    signal fraction that is an artefact of the buffer being young. `vg` is
    EMA_b2[g*g] and needs no such correction -- g is not itself an average.
    The shared EMA bias correction (1 - b2**t) cancels in the ratio but is
    applied anyway so the printed magnitudes mean something.
    """
    k = noise_gain(b1)
    rows = []
    per_layer = []
    for grp in opt.param_groups:
        b2 = grp.get('b2', 0.95)
        for p in grp['params']:
            st = opt.state.get(p, {})
            if 'vm' not in st or 'vg' not in st:
                continue
            t = st['t2']
            bc = 1 - b2 ** t
            mbc = (1 - b1 ** t) ** 2
            vm = (st['vm'].double() / bc) / mbc
            vg = st['vg'].double() / bc
            r = (vm.mean(dim=1) / vg.mean(dim=1).clamp_min(1e-30))
            c = (vm.mean(dim=0) / vg.mean(dim=0).clamp_min(1e-30))
            rows.append(r)
            rows.append(c)
            per_layer.append((tuple(p.shape), r.median().item(),
                              r.min().item(), r.max().item()))
    a = torch.cat([x.reshape(-1) for x in rows])
    q = torch.quantile(a, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95],
                                       dtype=torch.float64, device=a.device))
    # s^2/sigma^2 from rho, clamped at 0: rho below k is sampling error, not a
    # negative signal energy.
    snr = ((a - k) / (1 - a).clamp_min(1e-9)).clamp_min(0.0)
    rec = dict(tag=tag, k=k, n=a.numel(),
               rho_min=a.min().item(), rho_max=a.max().item(),
               rho_q05=q[0].item(), rho_q25=q[1].item(), rho_q50=q[2].item(),
               rho_q75=q[3].item(), rho_q95=q[4].item(),
               frac_at_floor=(a <= k * 1.05).double().mean().item(),
               snr_q50=snr.median().item(), snr_q95=torch.quantile(
                   snr, torch.tensor(0.95, dtype=torch.float64,
                                     device=snr.device)).item(),
               snr_max=snr.max().item(),
               per_layer=per_layer)
    out.append(rec)
    print(f"[{tag}]  rho: min {rec['rho_min']:.4f}  q05 {rec['rho_q05']:.4f}"
          f"  MED {rec['rho_q50']:.4f}  q95 {rec['rho_q95']:.4f}"
          f"  max {rec['rho_max']:.4f}   (pure-noise floor k = {k:.5f})",
          flush=True)
    print(f"          s^2/sigma^2: median {rec['snr_q50']:.4f}"
          f"  q95 {rec['snr_q95']:.4f}  max {rec['snr_max']:.4f}"
          f"   |  {100*rec['frac_at_floor']:.1f}% of rows AT the noise floor",
          flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=5300)
    ap.add_argument('--lr', type=float, default=0.006)
    ap.add_argument('--out', default='results/h134_snr_probe.json')
    a = ap.parse_args()

    T.enable_determinism()
    # snr0.25's VALUE is irrelevant here -- the token is present only because
    # it is what allocates and advances the `vg` buffer. The probe reads the
    # buffers, not the loss, so any non-zero gamma gives the same measurement.
    spec = 'wd:0.05:mp:32:b2:0.98:eqns:m:ema:0.75:ns4:snr0.25'
    marks = sorted({max(1, a.steps // 16), max(1, a.steps // 4),
                    max(1, a.steps // 2), a.steps})
    out = []
    seen = {}

    def on_step(i, model, main, aux):
        if (i + 1) in marks and (i + 1) not in seen:
            seen[i + 1] = True
            snapshot(main, 0.95, f'step{i+1}', out)

    print(f"spec {spec}\nsteps {a.steps}  seed {a.seed}  lr {a.lr}\n",
          flush=True)
    T.train_model(spec, a.lr, lr_a=0.006, steps=a.steps, seed=a.seed,
                  shape='lin', quiet=True, on_step=on_step)

    path = os.path.join(REPO, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {path}")

    last = out[-1]
    print("\nper-matrix median rho at the final snapshot:")
    for shp, med, lo, hi in last['per_layer'][:8]:
        print(f"   {str(shp):<14} median {med:.4f}   range {lo:.4f}..{hi:.4f}")


if __name__ == '__main__':
    raise SystemExit(
        'Historical H134 probe withdrawn: snr0.25 changes the trajectory. '
        'Saved results are preserved. Use the observational H138 campaign '
        '(experiments/publication_campaign.py), which records provenance and '
        'checks that the observer leaves the training trajectory unchanged.')
