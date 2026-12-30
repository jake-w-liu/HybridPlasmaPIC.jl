"""Exact two-population controls for first-release momentum admission.

The opening report at step two fixes K, the kinetic energy after release
one. Each receiver owns its rounding error. No plasma solver or Julia needed.
"""
from fractions import Fraction as Q
from random import Random

# precision, exponent (normal minimum), exponent (quantization tick)
MODES = [(11,-14,-24),(24,-126,-149),(53,-1022,-1074)]


def controls(bits, normal, smallest):
    u = Q(1,2**bits)
    tick = Q(2)**smallest
    m0 = Q(2)**normal
    # Each population has two units of represented mass. Opposed velocities
    # (+/-1/4,+/-1/4,0) scale by two without rounding. K after both kicks = 1.
    mass = (Q(2), Q(2))
    K = sum(mass)*2*Q(1,2)**2/2
    stored = ideal = (K/2)*(1-Q(1,4))
    assert K == 1 and stored == Q(3,8)
    qmax = 2*u**2*K + 3*sum(mass)*m0**2
    injected = 5*u/2
    # Grid check, parity check, and the available-work impulse bound.
    lattice = injected/tick
    count = 2*stored/tick**2
    assert lattice.denominator == count.denominator == 1
    assert (count-lattice)%2 == 0 and count%2 == 0
    assert injected**2 < 2*ideal*mass[0]
    assert 2*stored <= K
    assert injected**2 <= sum(mass)*qmax
    assert injected**2/mass[0] > qmax
    print("Counterexample", bits,
          "grid, parity, dose and pooled checks passed",
          "receiver ratio", float(injected**2/(mass[0]*qmax)))
    # Two receivers can each be below the individual full-K limit while
    # drawing on overlapping portions of K.
    split = 3*u/2
    assert split**2 <= mass[0]*qmax
    assert 2*split**2 <= sum(mass)*qmax
    assert 2*split**2/mass[0] > qmax
    print("Both receivers", bits, "sum of required energies / bound",
          float(2*split**2/(mass[0]*qmax)))


def round_grid(y, bits, normal, smallest):
    if not y:
        return y
    q = abs(y)
    exponent = q.numerator.bit_length() - q.denominator.bit_length()
    if q < Q(2)**exponent:
        exponent -= 1
    spacing = Q(2)**max(exponent - bits + 1, smallest)
    return round(y/spacing)*spacing


def sample(bits, normal, smallest, size=80):
    rng=Random(292+bits)
    unit=Q(2)**normal
    u=Q(1,2**bits)
    worst=0
    for k in range(size):
        K=mass=charged=Q(0)
        for _ in range(2+k%4):
            M=Q(0)
            err=[Q(0)]*3
            for j in range(2+k%5):
                m=Q(rng.randrange(1,100),2**(1+j))
                M+=m
                for d in range(3):
                    exponent=rng.choice([smallest-1, normal, -1, 1, bits//5])
                    q=1 << (bits+8)
                    y=Q(rng.randrange(-q,q+1),q)*Q(2)**exponent
                    x=round_grid(y,bits,normal,smallest)
                    assert abs(y-x)<=max(u*abs(x),unit)
                    err[d]+=m*(x-y)
                    K+=m*x*x/2
            mass+=M
            charged+=sum(a*a for a in err)/M
        bound=2*u*u*K+3*mass*unit*unit
        assert charged<=bound
        worst=max(worst,float(charged/bound))
    assert worst > 0.01
    print("Rounding",bits,"feasible populations",size,"worst ratio",worst)


if __name__=="__main__":
    for mode in MODES[1:]:
        controls(*mode)
    for mode in MODES:
        sample(*mode)
