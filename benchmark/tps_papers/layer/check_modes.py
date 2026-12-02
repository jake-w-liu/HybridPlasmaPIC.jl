"""Post-solve checks only: evaluate exported spline modes; do not solve for frequencies."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import roots_legendre


def composite(edges, order):
    z, w = roots_legendre(int(order))
    e = np.array(edges)
    half = np.diff(e)[:, None] / 2
    return (e[:-1, None] + half * (1 + z)).ravel(), (half * w).ravel()


def rules(row):
    k = row['kabs']
    s = np.sqrt(1 - row['U']**2)
    end = row['time_cutoff'] / (k*s)
    base = min(9, row['time_cutoff']) / (k*s)
    edges = [0.]
    for stop, dt in [(min(base, 8), .35), (min(base, 32), .8), (base, 1.5), (end, 1.5)]:
        if stop > edges[-1]:
            n = int(np.ceil((stop-edges[-1])/(dt*row['time_scale'])))
            edges.extend(np.linspace(edges[-1], stop, n+1)[1:])
    t, tw = composite(edges, row['time_order'])
    vcut = row['velocity_cutoff']
    vedges = [x for x in [0., .2, .5, 1., 2., 3.5, 5.5, 8.5] if x < vcut]
    vp, wp = composite(vedges + [vcut], row['velocity_order'])
    v = np.r_[-vp[::-1], vp]
    return t, tw, v, np.r_[wp[::-1], wp] * np.exp(-v*v/2) / np.sqrt(2*np.pi)


def past(x, v, t, ell):
    if ell == 0:
        return np.abs(x-t*v)
    logv = -x/ell
    loge = np.logaddexp(logv, np.log(v*v/2))
    a = np.log(np.abs(v)) - (np.log(2.) + logv)/2
    # asinh(e^a) = a + log[1 + sqrt(1 + e^(−2a))] on the positive half-line.
    eta = np.where(a > 0, a + np.log1p(np.sqrt(1+np.exp(-2*np.maximum(a, 0)))),
                   np.arcsinh(np.exp(np.minimum(a, 0)))) * np.sign(v)
    z = eta - (np.exp((loge-np.log(2.))/2)/ell)*t
    return ell * (2*(np.logaddexp(z, -z) - np.log(2.)) - loge)


def sampled_equation(row, knots, spline, x, where, audit):
    """Direct unscaled Poisson residual at 3 *interior* rows, without Julia's tables,
    Horner basis, bordered solver or any archived operator. Includes normalization row.
    """
    ell, k = row['ell'], row['sign']*row['kabs']
    u, d, s2 = row['U'], row['d'], 1-row['U']**2
    omega = complex(row['omega_r'], row['gamma'])
    t, tw, v, gw = rules(row)
    if len(t) != row['nt'] or len(v) != row['nv']:
        raise ValueError(f'independent quadrature dimensions differ: {where}')
    anchor = np.clip(np.argmin(abs(x-ell)), 1, len(x)-2)
    for i in [anchor, np.argmin(abs(x-4.)), len(x)-2]:
        xi = x[i]
        vpot = 0. if ell == 0 else np.exp(-xi/ell)
        phi, second = spline(xi), spline(xi, 2)
        rhs = 0j
        for T, w, drift in [(1-d, .25, u), (1., .5, -u), (1+d, .25, u)]:
            y = past(xi, np.sqrt(T)*v, t[:, None], ell)
            yc = np.clip(y, knots[0], knots[-1])
            avg = (spline(yc)*np.exp(-abs(k)*abs(y-yc))) @ gw
            drifts = [drift] if row['kind'] == 'correlated' else [u, -u]
            for uj in drifts:
                Om = omega-k*uj
                kw = (-1j*Om/T + (k*k*t)*(1-s2/T))*np.exp(-1j*Om*t - .5*k*k*s2*t*t)
                rhs += (w/len(drifts))*np.exp(-vpot/T)*(phi/T + (tw*kw) @ avg)
        audit.delta('direct_unscaled_Poisson_residual', second-k*k*phi, rhs, 3e-6, f'{where}/x={xi:g}')


def check_mode(row, out, ref, refbase, where, audit, numeric):
    camp, ell, kind, sign = (row[k] for k in ('campaign', 'ell', 'kind', 'sign'))
    folder = out / camp / f'ell{round(100*ell)}'
    (knots,) = numeric(folder / 'knots.csv', 'knot')
    data = numeric(folder / f'{kind}_{sign:d}.csv',
                   'x V density current phi_r phi_i ex_r ex_i ey_r ey_i c_r c_i')
    x, V, density, flux, pr, pi, xr, xi, yr, yi, cr, ci = data
    c, phi, ex, ey = cr+1j*ci, pr+1j*pi, xr+1j*xi, yr+1j*yi
    if not (len(x) == row['n'] == len(knots)-4 and np.all(np.diff(x) > 0)
            and np.all(knots[:4] == x[0]) and np.all(knots[-4:] == x[-1])
            and np.all(np.diff(knots[3:-3]) > 0)):
        raise ValueError(f'inconsistent clamped mesh at {where}')
    spline = BSpline(knots, c, 3, extrapolate=False)
    audit.delta('Greville_coordinates', x, (knots[1:-3]+knots[2:-2]+knots[3:-1])/3, 2e-13, where)
    audit.delta('domain', [x[0], x[-1]], [-ell*np.log(row['left_potential']), row['tail']/row['kabs']], 2e-13, where)
    k = sign*row['kabs']
    analytic_v = np.zeros_like(x) if ell == 0 else np.exp(-x/ell)
    n = np.array([w*np.exp(-analytic_v/T) for w,T in ((.25,1-row['d']),(.5,1.),(.25,1+row['d']))])
    j = row['U']*(n[0]-n[1]+n[2]) if kind == 'correlated' else np.zeros_like(x)
    for name, generated, expected, tol in [
        ('mode_V', V, analytic_v, 3e-12), ('mode_density', density, n.sum(axis=0), 4e-14),
        ('mode_current', flux, j, 4e-14), ('phi_from_coefficients', phi, spline(x), 2e-13),
        ('Ex_from_coefficients', ex, -spline(x, 1), 3e-10), ('Ey_from_phi', ey, 1j*k*phi, 2e-14),
        ('normalization', spline(ell), 1., 3e-12),
        ('Robin_ends', ex[[0, -1]], np.array([-abs(k), abs(k)])*phi[[0, -1]], 3e-10),
    ]:
        audit.delta(name, generated, expected, tol, where)
    sampled_equation(row, knots, spline, x, where, audit)
    if camp != 'coarse':  # no coarse field archives; direct equation check still applies
        file = f'{refbase}_ell{ell:g}_{kind}_{sign:+d}.npz'
        saved = ref.arrays(file)
        for name, arr in [('knots',knots), ('x',x), ('V',V), ('density',density), ('current',flux)]:
            audit.delta(f'archive_mode_{name}', arr, saved[name], 4e-12, where)
        # The archive solver uses the complex conjugate time/spatial convention.
        # With the same φ(ell)=1 gauge both c and φ—not only ω—are conjugated.
        audit.delta('archive_mode_phi', phi, saved['phi'].conj(), 2e-5, where)
        audit.delta('archive_mode_coefficients', c, saved['coefficients'].conj(), 2e-5, where)
        saved_spline = BSpline(saved['knots'], saved['coefficients'].conj(), 3)
        audit.delta('archive_mode_Ex', ex, -saved_spline(saved['x'], 1), 1e-4, where)
    return spline
