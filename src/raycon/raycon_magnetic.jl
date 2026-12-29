# raycon_magnetic.jl — magnetic field amplitude, flux-coordinate metric and
# Stix basis vectors with 1st/2nd derivatives (port of magnetic.m+dmagnetic.m).
#
# Basis (components in cylindrical (r, φ, z)): e_n = ∇s/|∇s| (normal), e_p = B̂
# (parallel), e_b = e_p × e_n (binormal, as upstream). The wave
# vector is projected as k_{n,b,p} = kr·e_{n,b,p}r + kφ·e_{n,b,p}φ + kz·e_{n,b,p}z.
#
# The field derivatives are analytic. Differencing b at a fixed spatial step
# amplifies roundoff in the Hessian and makes amplitude/conversion results
# sensitive to the last-bit changes introduced by SI/normalized round trips.

# At the inner midplane atan returns the represented value of π.
# sin(Float64(π)) leaves a spurious parallel wave number, turning the
# zero-width, undamped ray into an unresolved cyclotron crossing.
_field_sine(θ) = abs(θ) == Float64(π) && !_legacy_monitors() ? 0.0 : sin(θ)

# Only the magnitude enters here. Reversing both poloidal signs relative
# to e_p below leaves it and all its derivatives unchanged. Differentiate
# b = sqrt(Bφ² + Br² + Bz²): b_ij = (B_i·B_j + B·B_ij - b_i*b_j)/b.
function _dmagnetic(eq::SolovevEquilibrium, rho::Float64, theta::Float64)
    r = rho * cos(theta) + eq.r0
    z = -rho * _field_sine(theta)
    fac = eq.psin / (eq.iaspr * eq.r0^2)^2
    ielong2 = inv(eq.elong^2)
    Bphi = eq.b0 * eq.r0 / r
    Br = -2 * fac * r * z * ielong2
    Bz = fac * (r^2 - eq.r0^2 + 2 * z^2 * ielong2)
    b = sqrt(Bphi^2 + Br^2 + Bz^2)
    dBphidr = -Bphi / r
    dBrdr = -2 * fac * z * ielong2
    dBrdz = -2 * fac * r * ielong2
    dBzdr = 2 * fac * r
    dBzdz = 4 * fac * z * ielong2
    dbdr = (Bphi * dBphidr + Br * dBrdr + Bz * dBzdr) / b
    dbdz = (Br * dBrdz + Bz * dBzdz) / b
    dbdr2 = (dBphidr^2 + 2 * Bphi^2 / r^2 + dBrdr^2 + dBzdr^2 + 2 * fac * Bz - dbdr^2) / b
    dbdrz = (dBrdr * dBrdz - 2 * fac * ielong2 * Br + dBzdr * dBzdz - dbdr * dbdz) / b
    dbdz2 = (dBrdz^2 + dBzdz^2 + 4 * fac * ielong2 * Bz - dbdz^2) / b
    return dbdr, dbdz, dbdr2, dbdrz, dbdz2
end

"""
    magnetic_geometry(eq, rho, theta) -> NamedTuple

Full local magnetic geometry at `(ρ, θ)` (the 76-output form of `magnetic.m`):
field amplitude `b` with flux-coordinate derivatives (`dbds`, `dbdt`, 2nd
order), flux label `sflx` and its (r,z)-derivatives to 3rd order, poloidal-
angle derivatives, the Stix basis vectors `e_n, e_b, e_p` (cylindrical
components `ener…epez`), and their 1st and 2nd derivatives with respect to
`(r, z)` (the field-curvature terms used by the eigenvalue dispersion).
"""
function magnetic_geometry(eq::SolovevEquilibrium, rho::Real, theta::Real)
    (isfinite(rho) && rho > 0) || throw(ArgumentError("rho must be finite and positive"))
    isfinite(theta) || throw(ArgumentError("theta must be finite"))
    rhov = Float64(rho)
    th = Float64(theta)
    cost = cos(th)
    sint = _field_sine(th)
    rho2 = rhov^2
    r = rhov * cost + eq.r0
    s = _solovev_flux_rz(eq, r, -rhov * sint, 0.0, Val(3))
    (; sflx, dsdr, dsdz, dsdr2, dsdrz, dsdz2, dsdr3, dsdr2z, dsdrz2, dsdz3) = s
    psin = eq.psin
    dpds = 2 * sflx * psin
    dpds2 = 2 * psin
    t0 = eq.b0 * eq.r0

    # poloidal angle derivatives
    dtdr = -sint / rhov
    dtdz = -cost / rhov
    dtdr2 = 2 * sint * cost / rho2
    dtdrz = (cost^2 - sint^2) / rho2
    dtdz2 = -2 * sint * cost / rho2

    # metric (1st order)
    jac = r / (dsdz * dtdr - dsdr * dtdz)
    drds = -jac / r * dtdz
    dzds = jac / r * dtdr
    drdt = jac / r * dsdz
    dzdt = -jac / r * dsdr
    h11 = dsdr^2 + dsdz^2
    dh11dr = 2 * (dsdr * dsdr2 + dsdz * dsdrz)
    dh11dz = 2 * (dsdr * dsdrz + dsdz * dsdz2)
    dh11ds = dh11dr * drds + dh11dz * dzds
    dh11dt = dh11dr * drdt + dh11dz * dzdt
    gp2 = dpds^2 * h11
    dgp2ds = dpds^2 * (dh11ds + 2 * h11 / sflx)
    dgp2dt = dpds^2 * dh11dt

    # field amplitude (1st derivatives)
    da2ds = dgp2ds
    da2dt = dgp2dt
    r2 = r^2
    bpol2 = gp2 / r2
    btor2 = (t0 / r)^2
    b = sqrt(btor2 + bpol2)
    dbds = da2ds / (2 * b * r2) - b * drds / r
    dbdt = da2dt / (2 * b * r2) - b * drdt / r
    bp = sqrt(bpol2 / btor2)

    # basis vectors
    gs = sqrt(h11)
    ener = dsdr / gs
    enef = 0.0
    enez = dsdz / gs
    eber = t0 * dsdz / (r * b * gs)
    ebef = -dpds * gs / (r * b)
    ebez = -t0 * dsdr / (r * b * gs)
    eper = dpds * dsdz / (r * b)
    epef = t0 / (r * b)
    epez = -dpds * dsdr / (r * b)

    # mixed second derivatives of (s, t) along flux coordinates
    dsdrt = dsdr2 * drdt + dsdrz * dzdt
    dsdzt = dsdrz * drdt + dsdz2 * dzdt
    dtdrs = dtdr2 * drds + dtdrz * dzds
    dtdrt = dtdr2 * drdt + dtdrz * dzdt
    dtdzs = dtdrz * drds + dtdz2 * dzds
    dtdzt = dtdrz * drdt + dtdz2 * dzdt

    # metric (2nd order)
    djacdr = jac / r * (1 - jac * (dsdrz * dtdr + dsdz * dtdr2 - dsdr2 * dtdz - dsdr * dtdrz))
    djacdz = jac / r * (-jac * (dsdz2 * dtdr + dsdz * dtdrz - dsdrz * dtdz - dsdr * dtdz2))
    djacds = djacdr * drds + djacdz * dzds
    djacdt = djacdr * drdt + djacdz * dzdt
    drds2 = -(djacds * dtdz - jac * drds * dtdz / r + jac * dtdzs) / r
    dzds2 = (djacds * dtdr - jac * drds * dtdr / r + jac * dtdrs) / r
    drdst = -(djacdt * dtdz - jac * drdt * dtdz / r + jac * dtdzt) / r
    dzdst = (djacdt * dtdr - jac * drdt * dtdr / r + jac * dtdrt) / r
    drdt2 = (djacdt * dsdz - jac * drdt * dsdz / r + jac * dsdzt) / r
    dzdt2 = -(djacdt * dsdr - jac * drdt * dsdr / r + jac * dsdrt) / r

    dh11dr2 = 2 * (dsdr2 * dsdr2 + dsdr * dsdr3 + dsdrz * dsdrz + dsdz * dsdr2z)
    dh11drz = 2 * (dsdrz * dsdr2 + dsdr * dsdr2z + dsdz2 * dsdrz + dsdz * dsdrz2)
    dh11dz2 = 2 * (dsdrz * dsdrz + dsdr * dsdrz2 + dsdz2 * dsdz2 + dsdz * dsdz3)

    # analytic field-amplitude (r,z) derivatives
    dbdr, dbdz, dbdr2, dbdrz, dbdz2 = _dmagnetic(eq, rhov, th)
    dbds2 = drds2 * dbdr + dzds2 * dbdz + dbdr2 * drds^2 + dbdz2 * dzds^2 + 2 * drds * dzds * dbdrz
    dbdt2 = drdt2 * dbdr + dzdt2 * dbdz + dbdr2 * drdt^2 + dbdz2 * dzdt^2 + 2 * drdt * dzdt * dbdrz
    dbdst =
        drdst * dbdr +
        dzdst * dbdz +
        drds * drdt * dbdr2 +
        drds * dzdt * dbdrz +
        dzds * drdt * dbdrz +
        dzds * dzdt * dbdz2

    # ----- basis-vector first derivatives (field-curvature terms) -----
    zeta = 1 / (r * b)
    dzetadr = -zeta * (1 / r + dbdr / b)
    dzetadz = -zeta * dbdz / b
    mag = 1 / gs
    dmagdr = -0.5 * mag^3 * dh11dr
    dmagdz = -0.5 * mag^3 * dh11dz

    denerdr = mag * dsdr2 + dsdr * dmagdr
    denefdr = 0.0
    denezdr = mag * dsdrz + dsdz * dmagdr
    denerdz = mag * dsdrz + dsdr * dmagdz
    denefdz = 0.0
    denezdz = mag * dsdz2 + dsdz * dmagdz

    deberdr = t0 * (dsdrz * zeta * mag + dsdz * dzetadr * mag + dsdz * zeta * dmagdr)
    debefdr = -(
        dsdr * dpds2 * zeta * gs +
        dpds * dzetadr * gs +
        dpds * zeta * (dsdr * dsdr2 + dsdz * dsdrz) / gs
    )
    debezdr = -t0 * (dsdr2 * zeta * mag + dsdr * dzetadr * mag + dsdr * zeta * dmagdr)
    deberdz = t0 * (dsdz2 * zeta * mag + dsdz * dzetadz * mag + dsdz * zeta * dmagdz)
    debefdz = -(
        dsdz * dpds2 * zeta * gs +
        dpds * dzetadz * gs +
        dpds * zeta * (dsdz * dsdz2 + dsdr * dsdrz) / gs
    )
    debezdz = -t0 * (dsdrz * zeta * mag + dsdr * dzetadz * mag + dsdr * zeta * dmagdz)

    deperdr = dsdr * dpds2 * dsdz * zeta + dpds * dsdrz * zeta + dpds * dsdz * dzetadr
    depefdr = t0 * dzetadr
    depezdr = -dsdr * dpds2 * dsdr * zeta - dpds * dsdr2 * zeta - dpds * dsdr * dzetadr
    deperdz = dsdz * dpds2 * dsdz * zeta + dpds * dsdz2 * zeta + dpds * dsdz * dzetadz
    depefdz = t0 * dzetadz
    depezdz = -dsdz * dpds2 * dsdr * zeta - dpds * dsdrz * zeta - dpds * dsdr * dzetadz

    # ----- basis-vector second derivatives -----
    dzetadr2 = -dzetadr * (1 / r + dbdr / b) - zeta * (-1 / r^2 - (dbdr / b)^2 + dbdr2 / b)
    dzetadrz = -dzetadr * dbdz / b - zeta * (dbdrz / b - dbdr * dbdz / b^2)
    dzetadz2 = -dzetadz * dbdz / b - zeta * (dbdz2 / b - (dbdz / b)^2)
    dmagdr2 = 0.75 * mag^5 * dh11dr^2 - 0.5 * dh11dr2 * mag^3
    dmagdrz = 0.75 * mag^5 * dh11dr * dh11dz - 0.5 * dh11drz * mag^3
    dmagdz2 = 0.75 * mag^5 * dh11dz^2 - 0.5 * dh11dz2 * mag^3
    dgsdr = 0.5 * mag * dh11dr
    dgsdz = 0.5 * mag * dh11dz
    dgsdr2 = 0.5 * (dmagdr * dh11dr + mag * dh11dr2)
    dgsdrz = 0.5 * (dmagdr * dh11dz + mag * dh11drz)
    dgsdz2 = 0.5 * (dmagdz * dh11dz + mag * dh11dz2)
    dpdsr = dsdr * dpds2
    dpdsz = dsdz * dpds2
    dpdsr2 = dsdr2 * dpds2
    dpdsrz = dsdrz * dpds2
    dpdsz2 = dsdz2 * dpds2

    denerdr2 = mag * dsdr3 + 2 * dmagdr * dsdr2 + dsdr * dmagdr2
    denerdrz = mag * dsdr2z + dmagdz * dsdr2 + dmagdr * dsdrz + dsdr * dmagdrz
    denerdz2 = mag * dsdrz2 + 2 * dmagdz * dsdrz + dsdr * dmagdz2
    denefdr2 = 0.0
    denefdrz = 0.0
    denefdz2 = 0.0
    denezdr2 = dmagdr2 * dsdz + 2 * dmagdr * dsdrz + mag * dsdr2z
    denezdrz = dmagdrz * dsdz + dmagdr * dsdz2 + dmagdz * dsdrz + mag * dsdrz2
    denezdz2 = dmagdz2 * dsdz + 2 * dmagdz * dsdz2 + mag * dsdz3

    deberdr2 =
        t0 * (
            dsdr2z * zeta * mag +
            dsdrz * dzetadr * mag +
            dsdrz * zeta * dmagdr +
            dsdrz * dzetadr * mag +
            dsdz * dzetadr2 * mag +
            dsdz * dzetadr * dmagdr +
            dsdrz * zeta * dmagdr +
            dsdz * dzetadr * dmagdr +
            dsdz * zeta * dmagdr2
        )
    deberdrz =
        t0 * (
            dsdrz2 * zeta * mag +
            dsdz2 * dzetadr * mag +
            dsdz2 * zeta * dmagdr +
            dsdrz * dzetadz * mag +
            dsdz * dzetadrz * mag +
            dsdz * dzetadz * dmagdr +
            dsdrz * zeta * dmagdz +
            dsdz * dzetadr * dmagdz +
            dsdz * zeta * dmagdrz
        )
    deberdz2 =
        t0 * (
            dsdz3 * zeta * mag +
            dsdz2 * dzetadz * mag +
            dsdz2 * zeta * dmagdz +
            dsdz2 * dzetadz * mag +
            dsdz * dzetadz2 * mag +
            dsdz * dzetadz * dmagdz +
            dsdz2 * zeta * dmagdz +
            dsdz * dzetadz * dmagdz +
            dsdz * zeta * dmagdz2
        )

    debefdr2 = -(
        dpdsr2 * zeta * gs +
        dpdsr * dzetadr * gs +
        dpdsr * zeta * dgsdr +
        dpdsr * dzetadr * gs +
        dpds * dzetadr2 * gs +
        dpds * dzetadr * dgsdr +
        dpdsr * zeta * dgsdr +
        dpds * dzetadr * dgsdr +
        dpds * zeta * dgsdr2
    )
    debefdrz = -(
        dpdsrz * zeta * gs +
        dpdsz * dzetadr * gs +
        dpdsz * zeta * dgsdr +
        dpdsr * dzetadz * gs +
        dpds * dzetadrz * gs +
        dpds * dzetadz * dgsdr +
        dpdsr * zeta * dgsdz +
        dpds * dzetadr * dgsdz +
        dpds * zeta * dgsdrz
    )
    debefdz2 = -(
        dpdsz2 * zeta * gs +
        dpdsz * dzetadz * gs +
        dpdsz * zeta * dgsdz +
        dpdsz * dzetadz * gs +
        dpds * dzetadz2 * gs +
        dpds * dzetadz * dgsdz +
        dpdsz * zeta * dgsdz +
        dpds * dzetadz * dgsdz +
        dpds * zeta * dgsdz2
    )

    debezdr2 =
        -t0 * (
            dsdr3 * zeta * mag +
            dsdr2 * dzetadr * mag +
            dsdr2 * zeta * dmagdr +
            dsdr2 * dzetadr * mag +
            dsdr * dzetadr2 * mag +
            dsdr * dzetadr * dmagdr +
            dsdr2 * zeta * dmagdr +
            dsdr * dzetadr * dmagdr +
            dsdr * zeta * dmagdr2
        )
    debezdrz =
        -t0 * (
            dsdr2z * zeta * mag +
            dsdrz * dzetadr * mag +
            dsdrz * zeta * dmagdr +
            dsdr2 * dzetadz * mag +
            dsdr * dzetadrz * mag +
            dsdr * dzetadz * dmagdr +
            dsdr2 * zeta * dmagdz +
            dsdr * dzetadr * dmagdz +
            dsdr * zeta * dmagdrz
        )
    debezdz2 =
        -t0 * (
            dsdrz2 * zeta * mag +
            dsdrz * dzetadz * mag +
            dsdrz * zeta * dmagdz +
            dsdrz * dzetadz * mag +
            dsdr * dzetadz2 * mag +
            dsdr * dzetadz * dmagdz +
            dsdrz * zeta * dmagdz +
            dsdr * dzetadz * dmagdz +
            dsdr * zeta * dmagdz2
        )

    deperdr2 =
        dsdr2z * zeta * dpds +
        dsdrz * dzetadr * dpds +
        dsdrz * zeta * dpdsr +
        dsdrz * dzetadr * dpds +
        dsdz * dzetadr2 * dpds +
        dsdz * dzetadr * dpdsr +
        dsdrz * zeta * dpdsr +
        dsdz * dzetadr * dpdsr +
        dsdz * zeta * dpdsr2
    deperdrz =
        dsdrz2 * zeta * dpds +
        dsdz2 * dzetadr * dpds +
        dsdz2 * zeta * dpdsr +
        dsdrz * dzetadz * dpds +
        dsdz * dzetadrz * dpds +
        dsdz * dzetadz * dpdsr +
        dsdrz * zeta * dpdsz +
        dsdz * dzetadr * dpdsz +
        dsdz * zeta * dpdsrz
    deperdz2 =
        dsdz3 * zeta * dpds +
        dsdz2 * dzetadz * dpds +
        dsdz2 * zeta * dpdsz +
        dsdz2 * dzetadz * dpds +
        dsdz * dzetadz2 * dpds +
        dsdz * dzetadz * dpdsz +
        dsdz2 * zeta * dpdsz +
        dsdz * dzetadz * dpdsz +
        dsdz * zeta * dpdsz2

    depefdr2 = t0 * dzetadr2
    depefdrz = t0 * dzetadrz
    depefdz2 = t0 * dzetadz2

    depezdr2 = -(
        dsdr3 * zeta * dpds +
        dsdr2 * dzetadr * dpds +
        dsdr2 * zeta * dpdsr +
        dsdr2 * dzetadr * dpds +
        dsdr * dzetadr2 * dpds +
        dsdr * dzetadr * dpdsr +
        dsdr2 * zeta * dpdsr +
        dsdr * dzetadr * dpdsr +
        dsdr * zeta * dpdsr2
    )
    depezdrz = -(
        dsdr2z * zeta * dpds +
        dsdrz * dzetadr * dpds +
        dsdrz * zeta * dpdsr +
        dsdr2 * dzetadz * dpds +
        dsdr * dzetadrz * dpds +
        dsdr * dzetadz * dpdsr +
        dsdr2 * zeta * dpdsz +
        dsdr * dzetadr * dpdsz +
        dsdr * zeta * dpdsrz
    )
    depezdz2 = -(
        dsdrz2 * zeta * dpds +
        dsdrz * dzetadz * dpds +
        dsdrz * zeta * dpdsz +
        dsdrz * dzetadz * dpds +
        dsdr * dzetadz2 * dpds +
        dsdr * dzetadz * dpdsz +
        dsdrz * zeta * dpdsz +
        dsdr * dzetadz * dpdsz +
        dsdr * zeta * dpdsz2
    )

    return (;
        b,
        dbds,
        dbdt,
        bp,
        sflx,
        dsdr,
        dsdz,
        dtdr,
        dtdz,
        ener,
        enef,
        enez,
        eber,
        ebef,
        ebez,
        eper,
        epef,
        epez,
        dbds2,
        dbdst,
        dbdt2,
        dsdr2,
        dsdrz,
        dsdz2,
        dsdr3,
        dsdr2z,
        dsdrz2,
        dsdz3,
        dtdr2,
        dtdrz,
        dtdz2,
        denerdr,
        denefdr,
        denezdr,
        denerdz,
        denefdz,
        denezdz,
        deberdr,
        debefdr,
        debezdr,
        deberdz,
        debefdz,
        debezdz,
        deperdr,
        depefdr,
        depezdr,
        deperdz,
        depefdz,
        depezdz,
        denerdr2,
        denerdrz,
        denerdz2,
        denefdr2,
        denefdrz,
        denefdz2,
        denezdr2,
        denezdrz,
        denezdz2,
        deberdr2,
        deberdrz,
        deberdz2,
        debefdr2,
        debefdrz,
        debefdz2,
        debezdr2,
        debezdrz,
        debezdz2,
        deperdr2,
        deperdrz,
        deperdz2,
        depefdr2,
        depefdrz,
        depefdz2,
        depezdr2,
        depezdrz,
        depezdz2,
        # extras used internally by the dispersion layer
        dbdr,
        dbdz,
    )
end

"""
    plasma_profiles(prob, sflx) -> (; n, T, dLNnds, dLNnds2)

Per-species density/temperature profiles and logarithmic density derivatives
at flux label `s` (identical in dispertok.m/disp_eig.m):
`n = n0·(1−na·s²)^nb`, `T = t0·(1−ta·s²)^nb` (upstream quirk: `nb`, not `tb`),
`dLNn/ds = −2·s·na·nb/(1−na·s²)`, `dLNn/ds² = dLNn/ds / s − (dLNn/ds)²/nb`.
"""
function plasma_profiles(prob::RayconProblem, sflx::Real)
    ns = length(prob.amass)
    n = Vector{Float64}(undef, ns)
    T = Vector{Float64}(undef, ns)
    dLNnds = Vector{Float64}(undef, ns)
    dLNnds2 = Vector{Float64}(undef, ns)
    s = Float64(sflx)
    for k = 1:ns
        p = 1 - s^2 * prob.na[k]
        p > 0 || throw(DomainError(s, "flux label outside the plasma (1 − na·s² ≤ 0)"))
        pt = 1 - s^2 * prob.ta[k]
        pt > 0 || throw(DomainError(s, "flux label outside the temperature profile"))
        dLNnds[k] = -2 * s * prob.na[k] * prob.nb[k] / p
        # upstream writes dLNnds/s − dLNnds²/nb, which is 0/0 on the magnetic
        # axis; substitute the algebraically identical dLNnds/s = −2·na·nb/p
        dLNnds2[k] = -2 * prob.na[k] * prob.nb[k] / p - dLNnds[k]^2 / prob.nb[k]
        n[k] = prob.n0[k] * p^prob.nb[k]
        T[k] = prob.t0[k] * pt^prob.nb[k]
    end
    profiles = (; n, T, dLNnds, dLNnds2)
    ions = prob.ion_profile
    if ions isa _RayQuasineutralIonProfiles
        electron = prob.electron_profile
        electron === nothing &&
            throw(ArgumentError("Raycon multi-ion feedback requires an electron profile"))
        _ray_apply_flux_profile!(profiles, prob, s, electron; density = false)
        _ray_quasineutral_density!(profiles, prob, s, electron.species, ions)
    else
        _ray_apply_flux_profile!(profiles, prob, s, prob.electron_profile)
        _ray_apply_flux_profile!(profiles, prob, s, ions)
    end
    return profiles
end

function _ray_apply_flux_profile!(profiles, prob, s, profile; density = true)
    profile === nothing && return nothing
    first(profile.s) < s < last(profile.s) || return nothing
    k = profile.species
    i = searchsortedlast(profile.s, s)
    h = profile.s[i+1] - profile.s[i]
    t = (s - profile.s[i]) / h
    # Both correction derivatives vanish at the knots and exterior joins.
    weight = t^3 * (10 + t * (-15 + 6t))
    if density
        nd = profile.log_density_gain[i+1] - profile.log_density_gain[i]
        density_log_gain = profile.log_density_gain[i] + weight * nd
        profiles.dLNnds[k] += (30 * (t * (1 - t))^2 / h) * nd
        profiles.dLNnds2[k] += ((60 * t * (1 - t) * (1 - 2t) / h) / h) * nd
        profiles.n[k] =
            exp(log(prob.n0[k]) + prob.nb[k] * log(1 - s^2 * prob.na[k]) + density_log_gain)
    end
    td = profile.log_temperature_gain[i+1] - profile.log_temperature_gain[i]
    temperature_log_gain = profile.log_temperature_gain[i] + weight * td
    profiles.T[k] =
        exp(log(prob.t0[k]) + prob.nb[k] * log(1 - s^2 * prob.ta[k]) + temperature_log_gain)
    all(isfinite, (profiles.n[k], profiles.T[k], profiles.dLNnds[k], profiles.dLNnds2[k])) &&
        profiles.n[k] > 0 &&
        profiles.T[k] > 0 ||
        throw(ArgumentError("Raycon coupled species profile is outside its represented range"))
    return nothing
end

function _ray_quasineutral_density!(profiles, prob, s, electron, ions)
    n, d1, d2 = profiles.n, profiles.dLNnds, profiles.dLNnds2
    number = 0.0
    for profile in ions.corrections
        _ray_apply_flux_profile!(profiles, prob, s, profile)
        k = profile.species
        contribution = prob.acharge[k] * n[k]
        isfinite(contribution) && contribution > 0 ||
            throw(ArgumentError("Raycon ion charge density is outside its represented range"))
        number += contribution
    end
    isfinite(number) && number > 0 ||
        throw(ArgumentError("Raycon electron density is unrepresentable"))
    slope = 0.0
    for profile in ions.corrections
        k = profile.species
        fraction = (prob.acharge[k] * n[k]) / number
        slope += fraction * d1[k]
    end
    curvature = 0.0
    for profile in ions.corrections
        k = profile.species
        fraction = (prob.acharge[k] * n[k]) / number
        difference = d1[k] - slope
        curvature += muladd(fraction, d2[k], (fraction * difference) * difference)
    end
    isfinite(slope) && isfinite(curvature) ||
        throw(ArgumentError("Raycon quasineutral density derivatives are unrepresentable"))
    n[electron], d1[electron], d2[electron] = number, slope, curvature
    return nothing
end
