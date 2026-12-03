"""Independent finite-rectangle bulk winding check. No root catalog or root solver."""

import numpy as np
from scipy.special import wofz


def mode_factors(v, K, degrees):
    """Integrate the lab-frame Maxwell velocity-pole moments conditioned on v_L.

    For D = v - v_L, E[1/D] = J1, E[1/D²] = J2; the Gaussian conditional
    mean of v_T is m - h D. Divide M_LL by v² and M_LT by v analytically,
    not by subtraction near marginality. Bulk convention exp(-i ω t).
    """
    theta = np.deg2rad(degrees)
    a, b = np.sin(theta), np.cos(theta)
    mu, sy2_e = 1 / 73440.0, 1 - 0.65**2
    populations = (
        (0.25, 0.65, 0.1, sy2_e),
        (0.50, -0.65, 1.0, sy2_e),
        (0.25, 0.65, 1.9, sy2_e),
        (mu, 0.0, mu / 3, mu / 3),
    )
    E, C = K**2, 0.0
    T = O = (K * v)**2 - 1 - mu - (400 * K)**2
    for w, drift, sx2, sy2 in populations:
        var = a*a*sx2 + b*b*sy2
        width = np.sqrt(2 * var)
        z = (v - b * drift) / width
        Z = 1j * np.sqrt(np.pi) * wofz(z)
        J1, J2 = -Z / width, -(1 + z * Z) / var
        h = a * b * (sx2 - sy2) / var
        m = -a * drift + h * (v - b * drift)
        E = E - w * J2
        C = C - w * (m * J2 - h * J1)
        T = T - w * ((sx2 * sy2 / var + m**2) * J2 - 2 * m * h * J1 + h**2)
        O = O - w * sx2 * J2
    return np.array([O, E * T - C**2])


def reference_counts(K, angle):
    """Close both contours on exactly the declared phase-velocity rectangle.

    Two independent edge meshes; bisect only the intervals with large phase
    steps. Both windings must resolve and agree. Exhaustion is not absence.
    """
    low = 1e-8 / K
    corners = [-2 + 1j*low, 2 + 1j*low, 2 + 1.5j, -2 + 1.5j, -2 + 1j*low]

    def winding(n):
        v = np.concatenate([
            np.linspace(x, y, n, endpoint=False) for x, y in zip(corners, corners[1:])
        ])
        z = mode_factors(v, K, angle)
        left, right, zl, zr = v, np.roll(v, -1), z, np.roll(z, -1, axis=1)
        total = np.zeros(2)
        for _ in range(30):
            if not all(np.isfinite(q).all() and (np.abs(q) > 0).all() for q in (zl, zr)):
                break
            steps = np.angle(zr / zl)
            split = np.max(np.abs(steps), axis=0) > 0.4
            total += steps[:, ~split].sum(axis=1)
            if not split.any():
                count = total / (2 * np.pi)
                if np.max(np.abs(count - np.rint(count))) < 1e-8:
                    return np.rint(count)
                break
            l, r = left[split], right[split]
            m = (l + r) / 2
            zm = mode_factors(m, K, angle)
            left, right = np.r_[l, m], np.r_[m, r]
            zl, zr = np.c_[zl[:, split], zm], np.c_[zm, zr[:, split]]
        raise ValueError(f'unresolved independent broad contour at {angle=}, {K=}')

    coarse, fine = winding(256), winding(513)
    if not np.array_equal(coarse, fine):
        raise ValueError(f'independent broad contour refinement at {angle=}, {K=}: {coarse}, {fine}')
    return fine
