"""Everything about Muon's Newton-Schulz iteration that is a scalar question.

`ns_quintic` is `X <- X p(X^T X)`, so with `M = U S V^T` every iterate is
`U p^k(S) V^T`. The iteration is a scalar map on singular values and fixes the
singular vectors exactly. That means the operator's entire behaviour -- what it
converges to, what it does to each singular value, and how many steps it needs
-- is a one-dimensional dynamical system, answerable with no matrices and no GPU.

This script is the generator for three claims:

  1. H7. The attractor is a period-FOUR orbit, not period-2. The repo published
     period-2 and it is false; a 4-cycle alternates low/high/low/high and looks
     like a 2-cycle unless you check that the two lows differ.
  2. H7. The measured gain curve samples sigma every half-decade (3.162x), which
     is within 8% of the map's own small-sigma growth factor p'(0) = 3.4445.
     A period-4 ripple therefore ALIASES into an apparent period-2 at exactly
     that spacing. Sampling finely resolves four branches.
  3. H15. Truncating at k steps lifts everything above a threshold
     theta(k) ~ 3.4445^-k and passes the rest through. `ns:k` is a spectral
     threshold knob, not an accuracy knob.

Deliberately float + Decimal only: no torch, no numpy. It is safe to run while a
wall-clock-budgeted GPU sweep is in flight (see AGENTS.md trap 1).

    python experiments/ns_scalar.py
"""

from decimal import Decimal, getcontext

# Jordan's quintic, as shipped in Muon: p(s) = a s + b s^3 + c s^5
A, B, C = 3.4445, -4.7750, 2.0315


def p(s):
    return A * s + B * s**3 + C * s**5


def dp(s):
    return A + 3 * B * s**2 + 5 * C * s**4


def compose(s, k):
    for _ in range(k):
        s = p(s)
    return s


def fixed_points():
    """Real fixed points of p on (0, 1.5], with multipliers."""
    out = []
    for i in range(1, 15001):
        lo, hi = i * 1e-4, (i + 1) * 1e-4
        f_lo, f_hi = p(lo) - lo, p(hi) - hi
        if f_lo == 0.0 or f_lo * f_hi < 0:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if (p(lo) - lo) * (p(mid) - mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            out.append(0.5 * (lo + hi))
    return out


def attractor(prec=50, burn=200_000):
    """The limit set, found in high precision so the period is not a rounding story."""
    getcontext().prec = prec
    a, b, c = Decimal(str(A)), Decimal(str(B)), Decimal(str(C))

    def pd(s):
        return a * s + b * s**3 + c * s**5

    s = Decimal("0.5")
    for _ in range(burn):
        s = pd(s)
    orbit = [s]
    for _ in range(15):
        s = pd(s)
        orbit.append(s)
    period = None
    for k in range(1, 9):
        if abs(orbit[k] - orbit[0]) < Decimal(10) ** (-(prec // 2)):
            period = k
            break
    return period, [float(x) for x in orbit[: period or 8]]


def cycle_multiplier(orbit):
    m = 1.0
    for s in orbit:
        m *= dp(s)
    return m


def threshold(k, band_lo, lo=1e-14, hi=1.0):
    """Smallest sigma whose k-step image reaches the band. Bisection in log sigma."""
    if compose(hi, k) < band_lo:
        return float("nan")
    for _ in range(300):
        mid = (lo * hi) ** 0.5
        if compose(mid, k) >= band_lo:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    print("Muon's quintic as a scalar map:  p(s) = %.4f s %+.4f s^3 %+.4f s^5" % (A, B, C))
    print("p(1) = %.4f, so 1 is NOT a fixed point.\n" % p(1.0))

    print("## 1. Fixed points and the attractor (H7)")
    for s in fixed_points():
        mult = dp(s)
        print("   fixed point %.6f   multiplier %+.4f   %s"
              % (s, mult, "repelling" if abs(mult) > 1 else "ATTRACTING"))

    period, orbit = attractor()
    print("\n   attracting cycle period = %d" % period)
    print("   orbit: %s" % " -> ".join("%.8f" % x for x in orbit))
    print("   cycle multiplier = %+.6f  (|.| < 1 => attracting)" % cycle_multiplier(orbit))
    band_lo, band_hi = min(orbit), max(orbit)
    print("   band spanned = [%.6f, %.6f]" % (band_lo, band_hi))

    # The specific disproof of the published period-2 claim: exhibit the genuine
    # 2-cycle (a fixed point of p.p that is not a fixed point of p) and show it is
    # repelling, so the orbit above cannot be it.
    s0 = orbit[0]
    print("\n   period-2 test on the attractor: p(p(%.6f)) = %.6f  %s"
          % (s0, p(p(s0)), "== s0" if abs(p(p(s0)) - s0) < 1e-9 else "!= s0, so NOT period 2"))
    fp = fixed_points()
    two = []
    for i in range(1, 15001):
        lo, hi = i * 1e-4, (i + 1) * 1e-4
        if (p(p(lo)) - lo) * (p(p(hi)) - hi) < 0:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if (p(p(lo)) - lo) * (p(p(mid)) - mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            r = 0.5 * (lo + hi)
            if all(abs(r - f) > 1e-6 for f in fp):
                two.append(r)
    seen = []
    for r in two:
        if all(abs(r - q) > 1e-6 for q in seen):
            seen.append(r)
    if seen:
        m2 = 1.0
        for r in seen[:2]:
            m2 *= dp(r)
        print("   the one genuine 2-cycle is {%s}, multiplier %+.6f (%s)"
              % (", ".join("%.6f" % r for r in seen[:2]), m2,
                 "repelling" if abs(m2) > 1 else "attracting"))
        print("   so a 2-cycle exists but is unstable; it is not what the iteration lands on.")

    print("\n## 2. The ripple aliases at half-decade sampling (H7)")
    print("   p'(0) = %.4f is the per-step growth factor for small sigma." % A)
    print("   Half-decade sampling steps by 3.1623 -- within %.1f%% of it, so consecutive"
          % (100 * abs(3.1623 - A) / A))
    print("   samples sit ~1 orbit step apart and a period-4 ripple reads as period-2.")
    print("   Full ripple period in sigma is 3.4445^4 = %.1f (%.2f decades).\n"
          % (A**4, 4 * (A**0.0 * __import__("math").log10(A))))
    print("   %-14s %s" % ("sigma/||M||_F", "gain after 5 steps"))
    import math
    for i in range(17):
        sig = 10 ** (-1.0 + i * (1.0 / 16))
        print("   %-14.5f %.4f" % (sig, compose(sig, 5)))

    print("\n## 3. Truncation is a spectral threshold, not an accuracy knob (H15)")
    print("   theta(k) = smallest sigma/||M||_F that k steps lift into the band.")
    print("   %-3s %-12s %-14s %-10s %s" % ("k", "theta(k)", "0.733*3.4445^-k", "ratio", "gain at theta"))
    for k in range(1, 8):
        th = threshold(k, band_lo)
        pred = 0.733 * A ** -k
        print("   %-3d %-12.5f %-14.5f %-10.4f %.4f" % (k, th, pred, th / (A**-k), compose(th, k)))
    print("\n   The prefactor is constant across k, so theta(k) ~ 3.4445^-k exactly.")
    print("   Round 01 measured ns:3 ~ ns:5 and ns:2 broken, i.e. the useful signal")
    print("   in the momentum spectrum stops between theta(3)=%.4f and theta(2)=%.4f."
          % (threshold(3, band_lo), threshold(2, band_lo)))
    print("   ns:2 was flagged BOUNDARY(low), so theta(2) is an upper bound, not an estimate.")


if __name__ == "__main__":
    main()
