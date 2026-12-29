# collisions.jl — BGK collision operator (§3.3 / §21.5). Relaxes the particle
# velocity distribution toward the LOCAL drifting Maxwellian at collision rate ν,
# while conserving total momentum Σ w v and total kinetic energy Σ w |v|² of the
# whole set EXACTLY (to roundoff).
#
# Standard conservative BGK scatter: a fraction (1 − exp(−ν dt)) of the particles
# are resampled from a Maxwellian built from the set's own mean velocity u and
# temperature T; the scattered subset is then momentum- and energy-corrected
# (shift + rescale) so the set totals are unchanged. Because only the scattered
# subset is touched and that subset's own momentum/energy are restored to their
# pre-scatter values, the global totals are conserved independently of the
# untouched particles.

@inline function _scaled_centered_component(rms_scale::T, value::T, center::T) where {T}
    difference = value - center
    isfinite(difference) && return rms_scale * difference
    return rms_scale * value - rms_scale * center
end

@inline function _scaled_ssq_add(scale::T, ssq::T, value::T) where {T}
    isfinite(value) || return T(Inf), one(T)
    iszero(value) && return scale, ssq
    magnitude = abs(value)
    if scale < magnitude
        ratio = scale / magnitude
        return magnitude, one(T) + ssq * ratio * ratio
    end
    ratio = magnitude / scale
    return scale, ssq + ratio * ratio
end

@inline function _accumulate_normalized_deviation(
    scale::T,
    ssq::T,
    wp::T,
    sqrt_total_weight::T,
    x::T,
    y::T,
    z::T,
    center_x::T,
    center_y::T,
    center_z::T,
) where {T}
    rms_scale = sqrt(wp) / sqrt_total_weight
    dx = _scaled_centered_component(rms_scale, x, center_x)
    dy = _scaled_centered_component(rms_scale, y, center_y)
    dz = _scaled_centered_component(rms_scale, z, center_z)
    scale, ssq = _scaled_ssq_add(scale, ssq, dx)
    scale, ssq = _scaled_ssq_add(scale, ssq, dy)
    return _scaled_ssq_add(scale, ssq, dz)
end

@inline function _scaled_ssq_energy(scale::T, ssq::T) where {T}
    iszero(scale) && return zero(T)
    norm = scale * sqrt(ssq)
    return norm * norm
end

@inline function _finite_muldiv(a::T, b::T, denominator::T) where {T}
    (iszero(a) || iszero(b)) && return zero(T)
    af, ae = frexp(a)
    bf, be = frexp(b)
    df, de = frexp(denominator)
    return ldexp((af * bf) / df, ae + be - de)
end

@inline function _finite_product3(a::T, b::T, c::T) where {T}
    (iszero(a) || iszero(b) || iszero(c)) && return zero(T)
    af, ae = frexp(a)
    bf, be = frexp(b)
    cf, ce = frexp(c)
    return ldexp(af * bf * cf, ae + be + ce)
end

# `rate * speed * dt` can overflow in the first multiplication and then be
# brought back into range by a subnormal `dt` (or underflow before a large third
# factor). Reconstruct the product from mantissas/exponents only on that rare
# path so ordinary collision loops retain the inexpensive direct expression.
@inline function _collision_probability(rate::T, speed::T, dt::T) where {T}
    rate_speed = rate * speed
    optical_depth = rate_speed * dt
    if !(
        isfinite(rate_speed) &&
        abs(rate_speed) >= floatmin(T) &&
        isfinite(optical_depth) &&
        abs(optical_depth) >= floatmin(T)
    )
        optical_depth = _finite_product3(rate, speed, dt)
    end
    return -expm1(-optical_depth)
end

@inline function _convex_weighted_mean(
    current::T,
    value::T,
    old_weight::T,
    new_weight::T,
    total_weight::T,
) where {T}
    current == value && return current
    old_fraction = old_weight / total_weight
    new_fraction = new_weight / total_weight
    old_term =
        iszero(old_fraction) ? _finite_muldiv(old_weight, current, total_weight) :
        old_fraction * current
    new_term =
        iszero(new_fraction) ? _finite_muldiv(new_weight, value, total_weight) :
        new_fraction * value
    return old_term + new_term
end

"""
    collide_bgk!(ps::ParticleSet{D,T}, ν, dt; rng=Random.default_rng(),
                 work=nothing, selection_work=nothing) -> ps

Apply one BGK collision substep of duration `dt` at collision frequency `ν`.

The velocity distribution relaxes toward the local drifting Maxwellian: a random
fraction `1 − exp(−ν·dt)` of the particles is resampled from an isotropic
Maxwellian with the set's weighted mean velocity `u` and scalar temperature
`T = Σ w |v−u|² / (3 Σ w)` (so `v_c = u_c + √T·𝒩(0,1)`). The scattered subset is
then corrected (a uniform velocity shift to restore its momentum, followed by an
isotropic rescaling of its velocity fluctuations to restore its energy) so that
the whole-set totals `Σ w v` and `Σ w |v|²` are conserved exactly to roundoff.

Finite `ν ≥ 0`, finite `dt ≥ 0`, finite velocities, and finite non-negative
macro-particle weights are required. `ν·dt = 0`, fewer than two particles, or
an all-zero-weight set is a no-op. Every positive weight must remain nonzero
when normalized by the largest weight. The sampled update is transactional: an
invalid sampled state throws without changing `ps`, while an affine correction
that is not representable leaves the selected state unchanged. By default this
uses three temporary velocity vectors; repeated callers can pass a non-aliasing
3-tuple of particle-length vectors as `work` and a particle-length
`AbstractVector{Bool}` as `selection_work`. Returns `ps`.
"""
function collide_bgk!(
    ps::ParticleSet{D,T},
    ν::Real,
    dt::Real;
    rng = Random.default_rng(),
    work = nothing,
    selection_work = nothing,
) where {D,T}
    νT = _require_finite_nonnegative_real("collision frequency ν", ν, T)
    dtT = _represented_nonnegative_dt(T, dt; name = "collide_bgk!")
    N = _check_particle_storage_axes(ps)
    _require_finite_particle_velocities(ps, "collide_bgk!")
    vx, vy, vz = ps.v
    w = ps.weight

    # Normalize weights once so a uniform, physically irrelevant macro-weight
    # scale cannot overflow the conserved-moment arithmetic.
    wmax = zero(T)
    @inbounds for p = 1:N
        wp = w[p]
        (isfinite(wp) && wp >= zero(T)) ||
            throw(ArgumentError("collide_bgk!: particle $p weight must be finite and non-negative"))
        wmax = max(wmax, wp)
    end
    # Need at least two particles to have a fluctuation to relax/correct.
    (N < 2 || iszero(νT) || iszero(dtT) || iszero(wmax)) && return ps
    _require_collision_outputs(ps, "collide_bgk!")
    _require_nonaliasing_collision_scratch(selection_work, "selection_work", work, "collide_bgk!")

    # --- whole-set weighted mean velocity u and scalar temperature T ----------
    Wtot = zero(T)
    ux = zero(T)
    uy = zero(T)
    uz = zero(T)
    @inbounds for p = 1:N
        wp = w[p] / wmax
        (w[p] > zero(T) && iszero(wp)) && throw(
            ArgumentError(
                "collide_bgk!: particle $p positive weight is below the normalized numeric range relative to the largest weight",
            ),
        )
        iszero(wp) && continue
        Wnew = Wtot + wp
        ux = _convex_weighted_mean(ux, vx[p], Wtot, wp, Wnew)
        uy = _convex_weighted_mean(uy, vy[p], Wtot, wp, Wnew)
        uz = _convex_weighted_mean(uz, vz[p], Wtot, wp, Wnew)
        Wtot = Wnew
    end
    (isfinite(ux) && isfinite(uy) && isfinite(uz)) ||
        throw(ArgumentError("collide_bgk!: weighted mean velocity exceeds numeric range"))

    thermal_scale = zero(T)
    thermal_ssq = one(T)
    sqrt_Wtot = sqrt(Wtot)
    @inbounds for p = 1:N
        wp = w[p] / wmax
        iszero(wp) && continue
        thermal_scale, thermal_ssq = _accumulate_normalized_deviation(
            thermal_scale,
            thermal_ssq,
            wp,
            sqrt_Wtot,
            vx[p],
            vy[p],
            vz[p],
            ux,
            uy,
            uz,
        )
    end
    s2 = _scaled_ssq_energy(thermal_scale, thermal_ssq)
    isfinite(s2) || throw(ArgumentError("collide_bgk!: thermal energy exceeds numeric range"))
    # scalar temperature (per-component variance) → isotropic thermal speed
    Tscalar = s2 / 3
    vth = sqrt(Tscalar)

    # --- select the scattered subset (Bernoulli with p = 1 − exp(−ν dt)) ------
    Pcoll = -expm1(-νT * dtT)                    # = 1 − exp(−ν dt), accurate near 0
    sel = _collision_selection_work(ps, selection_work, "collide_bgk!")
    nsel = 0
    @inbounds for p = 1:N
        if rand(rng, T) < Pcoll
            sel[p] = true
            nsel += 1
        end
    end
    # A subset of <2 particles carries no fluctuation we can rescale, so leave it
    # untouched — its momentum/energy are already "conserved" trivially.
    nsel < 2 && return ps

    # --- record the subset's normalized weight, mean, and thermal energy ------
    Wsub = zero(T)
    ūx = zero(T)
    ūy = zero(T)
    ūz = zero(T)
    @inbounds for p = 1:N
        sel[p] || continue
        wp = w[p] / wmax
        iszero(wp) && continue
        Wnew = Wsub + wp
        ūx = _convex_weighted_mean(ūx, vx[p], Wsub, wp, Wnew)
        ūy = _convex_weighted_mean(ūy, vy[p], Wsub, wp, Wnew)
        ūz = _convex_weighted_mean(ūz, vz[p], Wsub, wp, Wnew)
        Wsub = Wnew
    end
    Wsub > 0 || return ps
    target_scale = zero(T)
    target_ssq = one(T)
    sqrt_Wsub = sqrt(Wsub)
    @inbounds for p = 1:N
        sel[p] || continue
        wp = w[p] / wmax
        iszero(wp) && continue
        target_scale, target_ssq = _accumulate_normalized_deviation(
            target_scale,
            target_ssq,
            wp,
            sqrt_Wsub,
            vx[p],
            vy[p],
            vz[p],
            ūx,
            ūy,
            ūz,
        )
    end
    Ktarget = _scaled_ssq_energy(target_scale, target_ssq)
    isfinite(Ktarget) ||
        throw(ArgumentError("collide_bgk!: selected thermal energy exceeds numeric range"))

    # --- resample the subset from the local drifting Maxwellian ---------------
    vnew = _collision_velocity_work(ps, work, "collide_bgk!")
    nvx, nvy, nvz = vnew
    @inbounds for p = 1:N
        sel[p] || continue
        sx = ux + vth * randn(rng, T)
        sy = uy + vth * randn(rng, T)
        sz = uz + vth * randn(rng, T)
        (isfinite(sx) && isfinite(sy) && isfinite(sz)) ||
            throw(ArgumentError("collide_bgk!: sampled velocity must be finite"))
        nvx[p] = sx
        nvy[p] = sy
        nvz[p] = sz
    end

    # --- affine correction: restore the subset's momentum and thermal energy ---
    # Current post-resample subset weighted mean:
    n̄x = zero(T)
    n̄y = zero(T)
    n̄z = zero(T)
    Wnewsub = zero(T)
    @inbounds for p = 1:N
        sel[p] || continue
        wp = w[p] / wmax
        iszero(wp) && continue
        Wnew = Wnewsub + wp
        n̄x = _convex_weighted_mean(n̄x, nvx[p], Wnewsub, wp, Wnew)
        n̄y = _convex_weighted_mean(n̄y, nvy[p], Wnewsub, wp, Wnew)
        n̄z = _convex_weighted_mean(n̄z, nvz[p], Wnewsub, wp, Wnew)
        Wnewsub = Wnew
    end
    # Measure the original sampled deviations. Applying a rounded shift first can
    # turn identical samples into a common nonzero residual that is then amplified.
    sampled_scale = zero(T)
    sampled_ssq = one(T)
    @inbounds for p = 1:N
        sel[p] || continue
        wp = w[p] / wmax
        iszero(wp) && continue
        sampled_scale, sampled_ssq = _accumulate_normalized_deviation(
            sampled_scale,
            sampled_ssq,
            wp,
            sqrt_Wsub,
            nvx[p],
            nvy[p],
            nvz[p],
            n̄x,
            n̄y,
            n̄z,
        )
    end
    K1 = _scaled_ssq_energy(sampled_scale, sampled_ssq)
    isfinite(K1) ||
        throw(ArgumentError("collide_bgk!: corrected thermal energy exceeds numeric range"))
    restore_original = false
    if K1 > 0
        α = sqrt(Ktarget) / sqrt(K1)
        restore_original = !isfinite(α)
        if !restore_original
            @inbounds for p = 1:N
                sel[p] || continue
                corrected_x = ūx + α * (nvx[p] - n̄x)
                corrected_y = ūy + α * (nvy[p] - n̄y)
                corrected_z = ūz + α * (nvz[p] - n̄z)
                if !(isfinite(corrected_x) && isfinite(corrected_y) && isfinite(corrected_z))
                    restore_original = true
                    break
                end
                nvx[p] = corrected_x
                nvy[p] = corrected_y
                nvz[p] = corrected_z
            end
        end
    elseif Ktarget > 0
        # A degenerate random source (or finite-precision collapse) can give every
        # resampled particle the same velocity, so there is no fluctuation to
        # rescale. Preserve the original selected state transactionally instead
        # of synthesizing deviations that may not be representable at this scale.
        restore_original = true
    else
        @inbounds for p = 1:N
            sel[p] || continue
            nvx[p] = ūx
            nvy[p] = ūy
            nvz[p] = ūz
        end
    end
    if restore_original
        @inbounds for p = 1:N
            sel[p] || continue
            nvx[p] = vx[p]
            nvy[p] = vy[p]
            nvz[p] = vz[p]
        end
    end

    @inbounds for p = 1:N
        sel[p] || continue
        (isfinite(nvx[p]) && isfinite(nvy[p]) && isfinite(nvz[p])) ||
            throw(ArgumentError("collide_bgk!: corrected velocity must be finite"))
    end
    for c = 1:3
        copyto!(ps.v[c], vnew[c])
    end
    return ps
end

# ---------------------------------------------------------------- Coulomb (Takizuka-Abe)

# One Takizuka-Abe pair scatter with variance ⟨δ²⟩ = gcdt·(max(wᵢ,wⱼ)/w̄) / max(|g|, uf)³.
# All particles of a set share the ONE physical mass ps.m, so the physical kick is the
# symmetric half-kick about the true midpoint (vᵢ+vⱼ)/2 regardless of macro-particle
# weight. Unequal weights use the CORRECTED rejection scheme (Higginson, Holod & Link,
# JCP 413 (2020) 109450, eqs. 31-32, fixing Nanbu & Yonemura 1998 / Sentoku & Kemp 2008):
# each partner accepts its update with probability w_other/max(wᵢ,wⱼ) AND the pair
# variance is scaled by max(wᵢ,wⱼ)/w̄ (w̄ = mean set weight). For a given partner j the
# acceptance-weighted variance factor for i is wⱼ/w̄. Momentum and energy are conserved
# in expectation (exactly up to roundoff for equal weights, since both accept).
# When ⟨δ²⟩ > 1 the Gaussian tan(Θ/2) model is invalid (the sampled Θ → π, g' ≈ −g is a
# statistical no-op, so relaxation would STALL as collisionality rises); the pair then
# draws an isotropic scattering angle instead (strong-collision limit, Nanbu 1997 /
# Pérez et al. 2012), so relaxation saturates at the collision rate.
@inline function _coulomb_pair_scatter!(
    vx,
    vy,
    vz,
    w,
    i::Int,
    j::Int,
    gcdt::T,
    wbar,
    weight_scale::T,
    uf::T,
    twoπ::T,
    rng,
    rate_factors,
    exact_mean::Bool,
    weight_total,
) where {T}
    @inbounds begin
        wi = w[i] / weight_scale
        wj = w[j] / weight_scale
        wmax = max(wi, wj)
        wmax > 0 || return nothing

        gx = vx[i] - vx[j]
        gy = vy[i] - vy[j]
        gz = vz[i] - vz[j]
        (isfinite(gx) && isfinite(gy) && isfinite(gz)) ||
            throw(ArgumentError("collide_coulomb!: relative velocity exceeds numeric range"))
        gmag = hypot(gx, gy, gz)
        isfinite(gmag) ||
            throw(ArgumentError("collide_coulomb!: relative speed exceeds numeric range"))
        gmag > 0 || return nothing             # identical velocities: no relative motion

        sample = _coulomb_sample_increment(
            gx,
            gy,
            gz,
            gmag,
            gcdt,
            wmax,
            wbar,
            uf,
            twoπ,
            rng,
            _CoulombPrescribedRate(rate_factors, max(w[i], w[j]), weight_scale, w),
            exact_mean,
            weight_total,
        )
        # Rejection step: the max-weight partner is probabilistically skipped (equal
        # weights short-circuit — no draw, both always accept).
        accept_i, accept_j = _coulomb_weight_updates(rng, w[i], w[j])
        # An exact identity rotation preserves the original velocity bits.
        # Reconstructing midpoint ± g/2 can erase a tiny component. Keep the
        # validation and rejection draws above even when no physical kick occurs.
        sample.identity && return nothing
        original_a = (vx[i], vy[i], vz[i])
        original_b = (vx[j], vy[j], vz[j])
        half = one(T) / 2
        complete =
            sample.complete || any(
                c -> _coulomb_complete_needed(
                    original_a[c],
                    original_b[c],
                    sample.increment[c],
                    half,
                    half,
                ),
                1:3,
            )
        if complete
            newa, newb =
                _coulomb_complete_update(original_a, original_b, one(T), one(T), gmag, sample)
            ((!accept_i || all(isfinite, newa)) && (!accept_j || all(isfinite, newb))) ||
                throw(ArgumentError("collide_coulomb!: scattered velocity must be finite"))
            for c = 1:3
                accept_i && ((vx, vy, vz)[c][i] = newa[c])
                accept_j && ((vx, vy, vz)[c][j] = newb[c])
            end
            return nothing
        end
        for c = 1:3
            newa, newb = _coulomb_mass_update(
                original_a[c],
                original_b[c],
                one(T),
                one(T),
                half,
                half,
                sample.increment[c],
            )
            ((!accept_i || isfinite(newa)) && (!accept_j || isfinite(newb))) ||
                throw(ArgumentError("collide_coulomb!: scattered velocity must be finite"))
            accept_i && ((vx, vy, vz)[c][i] = newa)
            accept_j && ((vx, vy, vz)[c][j] = newb)
        end
    end
    return nothing
end

function _collision_permutation(rng, ps::ParticleSet, index_work, context::AbstractString)
    N = nparticles(ps)
    index_work === nothing && return randperm(rng, N)
    index_work isa AbstractVector{Int} ||
        throw(ArgumentError("$context: index_work must be an AbstractVector{Int}"))
    axes(index_work, 1) == Base.OneTo(N) || throw(
        DimensionMismatch(
            "$context: index_work axes $(axes(index_work, 1)) do not match particle axes $(Base.OneTo(N))",
        ),
    )
    _mightalias_particle_storage(index_work, ps) &&
        throw(ArgumentError("$context: index_work must not alias particle storage"))
    _require_collision_buffer(index_work, context)
    @inbounds for p = 1:N
        index_work[p] = p
    end
    shuffle!(rng, index_work)
    return index_work
end

@inline function _coulomb_normalized_weight(weight::T, weight_scale::T, p) where {T}
    normalized = weight / weight_scale
    (weight > zero(T) && iszero(normalized)) && throw(
        ArgumentError(
            "collide_coulomb!: particle $p positive weight is below the normalized numeric range relative to the largest weight",
        ),
    )
    return normalized
end

function _coulomb_normalized_mean(w, weight_scale::T) where {T}
    # A hardware-float population has at most typemax(Int) entries in [0,1],
    # including a unit entry. Float64 retains both its total and its mean
    # without narrowing the particle count or underflowing a sparse mean.
    A = promote_type(T, Float64)
    total, correction = zero(A), zero(A)
    @inbounds for p in eachindex(w)
        normalized = _coulomb_normalized_weight(w[p], weight_scale, p)
        value = T !== A && issubnormal(normalized) ? A(w[p]) / A(weight_scale) : A(normalized)
        updated = total + value
        correction +=
            abs(total) >= abs(value) ? (total - updated) + value : (value - updated) + total
        total = updated
    end
    combined = total + correction
    isfinite(combined) ||
        throw(ArgumentError("collide_coulomb!: normalized total weight exceeds numeric range"))
    return combined / length(w)
end

function _coulomb_normalized_mean(w, weight_scale::BigFloat)
    # Guard bits grow with the positive-term count so coarse caller precision
    # cannot stall either a sum or its correction. Only this local accumulator
    # has extra precision; global MPFR precision and rounding stay unchanged.
    count_bits = ndigits(length(w); base = 2)
    total = BigFloat(0; precision = precision(BigFloat) + count_bits + 2)
    mode = Base.MPFR.rounding_raw(BigFloat)
    @inbounds for p in eachindex(w)
        value = _coulomb_normalized_weight(w[p], weight_scale, p)
        ccall(
            (:mpfr_add, Base.MPFR.libmpfr),
            Cint,
            (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
            total,
            total,
            value,
            mode,
        )
    end
    isfinite(total) ||
        throw(ArgumentError("collide_coulomb!: normalized total weight exceeds numeric range"))
    # MPFR divides by the exact integer without converting a large count into
    # the caller's floating exponent range. Base rounds the result at active p.
    return total / BigInt(length(w))
end

"""
    collide_coulomb!(ps::ParticleSet{D,T}, gcoeff, dt; rng=Random.default_rng(),
                     u_floor=1e-3, angle_law=:takizuka_abe, work=nothing,
                     index_work=nothing) -> ps

One **Takizuka-Abe (1977)** binary-Coulomb collision substep. The particles are
randomly paired; each pair's relative velocity `g = v_i − v_j` is rotated by a polar
scattering angle `Θ` (azimuth `Φ` uniform) with `δ = tan(Θ/2)` drawn from
`𝒩(0, ⟨δ²⟩)`, `⟨δ²⟩ = gcoeff·dt / max(|g|, u_floor)³`. The `|g|⁻³` velocity dependence
is the physical Coulomb law (slow particles scatter through larger angles); `gcoeff`
bundles the collisional prefactor `n·lnΛ·(qᵢqⱼ/…)²` in the code's normalized units, so
it sets the collisionality. When `⟨δ²⟩ > 1` the small-angle Gaussian model is invalid
(`Θ → π` degenerates into a velocity swap), so the pair draws an **isotropic**
scattering angle instead (`cosΘ` uniform on [−1,1] — the strong-collision limit, Nanbu
1997 / Pérez et al. 2012): relaxation saturates with collisionality instead of stalling.

`angle_law=:exact_mean` draws `cos²(Θ/2) = U^tanh⟨δ²⟩` with a uniform `U` instead. The mean of
`cosΘ` is then `exp(-2⟨δ²⟩)`, as for diffusion on a sphere, and long collisions become isotropic
without a switch. [Angle laws](docs/LOCAL_COULOMB.md#angle-laws)

All particles of a set share the one physical mass `ps.m`, so each partner receives
half of the relative-velocity change with opposite signs:

    Δg = R(Θ,Φ) g − g,   v_i ← v_i + Δg/2,   v_j ← v_j − Δg/2

The implementation evaluates the increment directly to retain small physical
kicks. Original finite rate factors and a binary-scaled tangent preserve finite
updates when intermediate products or variances leave the floating-point range.
Cancellation-sensitive updates complete the same sampled expression with wider,
compensated or exact arithmetic. Native sampled angles and geometric quantities
still carry their own rounding error. At the isotropic threshold the sampler
compares the original coefficient, interval, maximum pair weight and population
sum using the represented relative speed or floor. Exact equality stays Gaussian.
The odd triangle includes its factor of one half in the comparison.

For **unequal macro-particle weights** the update is applied via the corrected rejection
scheme (Higginson, Holod & Link, JCP 413 (2020) 109450, fixing Nanbu & Yonemura 1998 /
Sentoku & Kemp 2008): the pair's `⟨δ²⟩` is scaled by `max(wᵢ,wⱼ)/w̄` (`w̄` = mean set
weight), particle `i` accepts its update with probability `wⱼ/max(wᵢ,wⱼ)` and `j` with
`wᵢ/max(wᵢ,wⱼ)`. For a given partner `j`, the variance factor times the probability
of updating `i` is `wⱼ/w̄`. With uniform pairing among the other `N−1` markers
this factor averages to `(N w̄ − wᵢ)/((N−1) w̄)` for marker `i`. Its average over
all markers is one. The actual variance also depends on the relative speed.
The pair conserves `Σwv` and `Σw|v|²` **in expectation**. Equal weights accept both
updates always, and `|g'| = |g|` (a pure rotation) then conserves
each pair's momentum **and** energy exactly (to roundoff), hence the whole-set totals.
Unlike BGK ([`collide_bgk!`]) this reproduces true Coulomb velocity-space diffusion and
relaxes a temperature **anisotropy** toward isotropy at the physical, speed-dependent
rate.

Whole-set pairing (0-D velocity-space relaxation, same scope as `collide_bgk!`);
cell-local pairing is the spatially-resolved upgrade. Odd `N` uses the Takizuka-Abe
triplet: the first three particles of the permutation form the pairs (1,2),(2,3),(3,1),
each scattered with **half** the rate coefficient. Each triplet member thus takes
part in two half steps. `gcoeff ≥ 0`, `dt ≥ 0`; fewer than
two particles or an all-zero-weight set is a no-op. Velocities must be finite;
macro-particle weights must be finite and non-negative, and every positive weight must remain
nonzero when normalized by the largest weight. The normalized population mean
includes zero-weight particles. Hardware floats accumulate with compensation in
Float64; BigFloat uses local count-dependent guard bits and rounds the mean at
the active precision. A narrow particle type does not narrow its population count.
Updates are staged transactionally
in three temporary velocity vectors; repeated callers can pass non-aliasing
particle-length vectors as `work`. A supplied particle-length
`AbstractVector{Int}` in `index_work` also reuses the pairing permutation storage.
An exactly sampled identity rotation leaves the original velocities unchanged;
angle, azimuth and unequal-weight acceptance draws are still consumed.
Returns `ps`.
"""
function collide_coulomb!(
    ps::ParticleSet{D,T},
    gcoeff::Real,
    dt::Real;
    rng = Random.default_rng(),
    u_floor::Real = 1e-3,
    angle_law::Symbol = :takizuka_abe,
    work = nothing,
    index_work = nothing,
) where {D,T}
    gc = _require_finite_nonnegative_real("collision coefficient gcoeff", gcoeff, T)
    dtT = _require_finite_nonnegative_real("dt", dt, T)
    uf = _require_finite_positive_real("u_floor", u_floor, T)
    exact_mean = _coulomb_angle_law(angle_law) === :exact_mean
    N = _check_particle_storage_axes(ps)
    _require_finite_particle_velocities(ps, "collide_coulomb!")
    w = ps.weight
    weight_scale = zero(T)
    @inbounds for p = 1:N
        wp = w[p]
        (isfinite(wp) && wp >= zero(T)) || throw(
            ArgumentError("collide_coulomb!: particle $p weight must be finite and non-negative"),
        )
        weight_scale = max(weight_scale, wp)
    end
    (N < 2 || iszero(gc) || iszero(dtT) || iszero(weight_scale)) && return ps
    _require_collision_outputs(ps, "collide_coulomb!")
    _require_nonaliasing_collision_scratch(index_work, "index_work", work, "collide_coulomb!")
    gcdt = gc * dtT

    # Mean macro-particle weight w̄ normalizes the per-pair variance factor max(wᵢ,wⱼ)/w̄
    # (Higginson 2020): the scheme is then invariant under re-partitioning the same
    # physical plasma into different macro-weights at fixed gcoeff, and reduces exactly
    # to plain Takizuka-Abe for uniform weights (factor ≡ 1).
    wbar = _coulomb_normalized_mean(w, weight_scale)
    weight_total = Ref{Union{Nothing,_CoulombWeightTerms}}(nothing)

    vnew = _collision_velocity_work(ps, work, "collide_coulomb!")
    vx, vy, vz = vnew
    idx = _collision_permutation(rng, ps, index_work, "collide_coulomb!")
    twoπ = 2 * T(π)
    base = 0
    if isodd(N)
        # Takizuka-Abe odd-N prescription: the first three particles of the permutation
        # form the pairs (1,2),(2,3),(3,1). Each member takes part twice at half
        # the rate coefficient, with its partner's weight and their current speed.
        i1 = idx[1]
        i2 = idx[2]
        i3 = idx[3]
        halfgcdt = gcdt / 2
        _coulomb_pair_scatter!(
            vx,
            vy,
            vz,
            w,
            i1,
            i2,
            halfgcdt,
            wbar,
            weight_scale,
            uf,
            twoπ,
            rng,
            (gc, dtT, T(0.5)),
            exact_mean,
            weight_total,
        )
        _coulomb_pair_scatter!(
            vx,
            vy,
            vz,
            w,
            i2,
            i3,
            halfgcdt,
            wbar,
            weight_scale,
            uf,
            twoπ,
            rng,
            (gc, dtT, T(0.5)),
            exact_mean,
            weight_total,
        )
        _coulomb_pair_scatter!(
            vx,
            vy,
            vz,
            w,
            i3,
            i1,
            halfgcdt,
            wbar,
            weight_scale,
            uf,
            twoπ,
            rng,
            (gc, dtT, T(0.5)),
            exact_mean,
            weight_total,
        )
        base = 3
    end
    npair = (N - base) ÷ 2
    @inbounds for k = 1:npair
        _coulomb_pair_scatter!(
            vx,
            vy,
            vz,
            w,
            idx[base+2k-1],
            idx[base+2k],
            gcdt,
            wbar,
            weight_scale,
            uf,
            twoπ,
            rng,
            (gc, dtT),
            exact_mean,
            weight_total,
        )
    end
    for c = 1:3
        copyto!(ps.v[c], vnew[c])
    end
    return ps
end

# ---------------------------------------------------------------- neutral MCC (elastic)

@noinline function _require_finite_particle_velocities(ps::ParticleSet, context::AbstractString)
    @inbounds for p in eachindex(ps.weight)
        for c = 1:3
            isfinite(ps.v[c][p]) ||
                throw(ArgumentError("$context: particle $p velocity component $c must be finite"))
        end
    end
    return nothing
end

_require_collision_buffer(a::AbstractArray, context) =
    _require_particle_write_buffer(a, context, "collision")

@noinline function _require_collision_outputs(ps, context)
    _require_particle_ordinary_stores(ps, context)
    for v in ps.v
        _require_collision_buffer(v, context)
    end
    _particle_velocities_mightalias(ps) &&
        throw(ArgumentError("$context: particle velocities must not overlap other components"))
    return nothing
end

function _require_nonaliasing_collision_scratch(candidate, candidate_name, work, context)
    (candidate === nothing || work === nothing) && return nothing
    (work isa Tuple && length(work) == 3) || return nothing
    for c = 1:3
        Base.mightalias(candidate, work[c]) &&
            throw(ArgumentError("$context: $candidate_name must not alias work[$c]"))
    end
    return nothing
end

function _collision_selection_work(ps::ParticleSet, selection_work, context::AbstractString)
    N = nparticles(ps)
    if selection_work === nothing
        return falses(N)
    end
    selection_work isa AbstractVector{Bool} ||
        throw(ArgumentError("$context: selection_work must be an AbstractVector{Bool}"))
    axes(selection_work, 1) == Base.OneTo(N) || throw(
        DimensionMismatch(
            "$context: selection_work axes $(axes(selection_work, 1)) do not match particle axes $(Base.OneTo(N))",
        ),
    )
    _mightalias_particle_storage(selection_work, ps) &&
        throw(ArgumentError("$context: selection_work must not alias particle storage"))
    _require_collision_buffer(selection_work, context)
    fill!(selection_work, false)
    return selection_work
end

function _collision_velocity_work(ps::ParticleSet{D,T}, work, context::AbstractString) where {D,T}
    if work === nothing
        return ntuple(c -> copy(ps.v[c]), 3)
    end
    (work isa Tuple && length(work) == 3) ||
        throw(ArgumentError("$context: work must be a 3-tuple of velocity vectors"))
    for c = 1:3
        work[c] isa AbstractVector{T} ||
            throw(ArgumentError("$context: work[$c] must be an AbstractVector{$T}"))
        axes(work[c]) == axes(ps.v[c]) || throw(
            DimensionMismatch(
                "$context: work[$c] axes $(axes(work[c])) do not match particle axes $(axes(ps.v[c]))",
            ),
        )
    end
    for c = 1:3
        _require_collision_buffer(work[c], context)
        _mightalias_particle_storage(work[c], ps) &&
            throw(ArgumentError("$context: work must not alias particle storage"))
        for d = (c+1):3
            Base.mightalias(work[c], work[d]) &&
                throw(ArgumentError("$context: work components must not alias"))
        end
    end
    for c = 1:3
        copyto!(work[c], ps.v[c])
    end
    return work
end

# Keep the exponent separate. At MPFR's range limits, expanding either
# operand to an unscaled rational would require storage proportional to |exp|.
@noinline function _neutral_speed_from_ratio(temperature::T, mass::T) where {T}
    nt, et, _ = Base.decompose(temperature)
    nm, em, _ = Base.decompose(mass)
    ratio = BigInt(nt) // BigInt(nm)
    return _sqrt_from_exact(T, ratio, Int128(et) - em, RoundNearest, false)
end

@inline function _neutral_thermal_speed(temperature::T, mass::T) where {T}
    variance = temperature / mass
    # Preserve ordinary seeded trajectories, including a cold reservoir.
    (iszero(temperature) || floatmin(T) < variance < floatmax(T)) && return sqrt(variance)
    speed = _neutral_speed_from_ratio(temperature, mass)
    isfinite(speed) && speed > zero(T) ||
        throw(ArgumentError("neutral thermal speed exceeds the representable positive range"))
    return speed
end

@inline function _neutral_sample(drift, speed, draw, corrected = nothing)
    v = drift + speed * draw
    # A finite drift may bring an overflowing product back into range.
    !isfinite(v) && isfinite(draw) && return fma(speed, draw, drift)
    # A nearly opposing drift can leave just the rounding error of the
    # thermal contribution. This residual sets the relative speed for a
    # slow primary. Keep the ordinary path away from cancellation.
    if drift isa _IEEEFloat && !iszero(drift) && abs(v) <= 64eps(typeof(drift)) * abs(drift)
        # During replay an empty flag selects the historical two roundings.
        corrected !== nothing && corrected[] === nothing && return v
        resolved = fma(speed, draw, drift)
        corrected === nothing || isequal(resolved, v) || (corrected[] = true)
        return resolved
    end
    return v
end

# Do not silently turn a reaction threshold, rate, temperature or drift into zero.
# Test the original value as well as the stored one, even on a zero-step request.
@inline function _neutral_input(
    name,
    value::Real,
    ::Type{T},
    check = _require_finite_nonnegative_real,
) where {T}
    stored = check(name, value, T)
    if !(value isa T) && _particle_stored_zero(stored) && !_particle_stored_zero(value)
        throw(ArgumentError("nonzero $name must survive conversion to particle precision"))
    end
    return stored
end

# A subnormal mass fraction can lose all its digits even though its product
# with a velocity is normal. In this range 1 + smaller/larger rounds to one.
@inline function _neutral_mass_product(fraction::T, v::T, mass::T, other::T) where {T}
    fraction >= floatmin(T) && return fraction * v
    return _finite_muldiv(mass, v, other)
end

# The velocity change is at most twice the scattering radius. Even at ordinary
# relative speed a light neutral can give a much smaller kick than rounding
# the lab-frame centre. Add that kick directly to the incoming component.
@inline function _neutral_drift_component(
    v::T,
    g,
    speed,
    radius,
    direction,
    μn,
    mn,
    mp,
    ordinary,
) where {T}
    radius <= sqrt(eps(T)) * abs(v) || return ordinary
    if speed > floatmax(T) / 2
        # The unscaled difference can overflow even though the kick is small.
        return v + (radius * direction - _neutral_mass_product(μn, g, mn, mp))
    end
    return v + _neutral_mass_product(μn, speed * direction - g, mn, mp)
end

# The radius can be subnormal even at ordinary relative speed. Normalize
# g and combine its exponent with the mass fraction before evaluating
# μn (|g| n̂ − g). Add the impulse before rounding back to the original scale.
function _neutral_tiny_scatter(v, u, g, μn::T, mn, mp, direction, turn) where {T}
    shift = precision(T)
    _, power = frexp(maximum(abs, g))
    scaled = map(x -> ldexp(x, -power), g)
    speed = hypot(scaled...)
    factor = if μn >= floatmin(T)
        ldexp(μn, power + shift)
    else
        # Here 1 + mn/mp rounds to one, but mn/mp may round to zero.
        a, ea = frexp(mn)
        b, eb = frexp(mp)
        ldexp(a / b, ea - eb + power + shift)
    end
    # Scaling postpones underflow, but a rounded impulse can still land
    # on a subnormal midpoint. Check its neighborhood at the final scale.
    margin = T(64) * eps(T) * abs(factor)
    result = ntuple(Val(3)) do c
        initial = ldexp(v[c], shift)
        # A drift that overflows at this scale cannot move by one ulp.
        isfinite(initial) || return (v[c], false)
        impulse = factor * (speed * direction[c] - scaled[c])
        T <: _IEEEFloat || return ldexp(initial + impulse, -shift), false
        value, tail = _eft_two_sum(initial, impulse)
        rounded = ldexp(value, -shift)
        if abs(rounded) <= floatmin(T)
            error = margin + eps(abs(value))
            return rounded, ldexp(value - error, -shift) != ldexp(value + error, -shift)
        end
        # A normal drift can still be one subnormal unit from its neighbour.
        # Here rescaling is exact, but the addition may be near either midpoint.
        up = (nextfloat(value) - value) / 2
        down = (value - prevfloat(value)) / 2
        return rounded, tail + margin >= up || margin - tail >= down
    end
    any(last, result) && return _neutral_precise_scatter(v, u, direction, turn, mp, mn)
    return map(first, result)
end

# The polar cosine is a represented draw. A pole or an eighth turn
# also gives exact squared transverse components. Use a wider angle
# for a general azimuth near a midpoint or a cancellation.
function _neutral_direction_squares(direction, turn)
    Q = _exact_rational
    axial = Q(direction[3])^2
    radial = 1 - axial
    if iszero(radial) || isinteger(8turn)
        count = !iszero(direction[1]) + !iszero(direction[2])
        component = iszero(count) ? zero(axial) : radial / count
        x = iszero(direction[1]) ? zero(axial) : component
        return (x, radial - x, axial)
    end
    sine, cosine = setprecision(BigFloat, 192) do
        sincospi(2BigFloat(turn))
    end
    # Near an axis the larger factor can round to one, erasing a deflection
    # that survives cancellation with the centre. Retain the smaller square
    # and form the complement exactly.
    if abs(sine) < abs(cosine)
        y = radial * Q(sine)^2
        return (radial - y, y, axial)
    end
    x = radial * Q(cosine)^2
    return (x, radial - x, axial)
end

# The rare oblique correction may involve a single small component.
# Reduce the azimuth to at most pi/4 before summing degrees 28 and 29.
# At this radius both Taylor remainders are below 2^-110. The low part
# of pi has half an ulp of 2^-106, included in the radius below.
@noinline function _neutral_bounded_azimuth(turn)
    p = _BoundedDouble((Float64(pi), 1.2246467991473532e-16), 0x1p-105)
    q = round(Int, 4Float64(turn))
    r = 2Float64(turn) - q / 2
    x = _bounded(r) * p
    y = -(x * x)
    c = t = _bounded(1.0)
    s = u = x
    for i = 1:14
        t = t * y / _bounded(Float64(2i * (2i - 1)))
        u = u * y / _bounded(Float64(2i * (2i + 1)))
        c += t
        s += u
    end
    if !iszero(r)
        c = _bounded_result(c.value, c.error + 0x1p-110)
        s = _bounded_result(s.value, s.error + 0x1p-110)
    end
    q == 1 && return -s, c
    q == 2 && return -c, -s
    q == 3 && return s, -c
    return c, s
end

@noinline function _neutral_bounded_scatter(v, u, z, turn, mp::T, mn::T) where {T}
    axial = _bounded(z)
    cosϕ, sinϕ = _neutral_bounded_azimuth(turn)
    radial = abs(z) == one(T) ? _BOUNDED_ZERO : _bounded_sqrt(_bounded(1.0) - axial * axial)
    direction = (radial * cosϕ, radial * sinϕ, axial)
    fraction = _bounded(mn) / (_bounded(mp) + _bounded(mn))
    g = map(-, map(_bounded, v), map(_bounded, u))
    speed = _bounded_sqrt(_formula_dot(_BoundedNumber(), g, g))
    result = ntuple(Val(3)) do d
        # Keeping the common mass fraction outside the subtraction also
        # preserves grazing kicks when the incoming particle is slow.
        value = _bounded(v[d]) + fraction * (speed * direction[d] - g[d])
        _bounded_round(T, value)
    end
    return all(last, result) ? map(first, result) : nothing
end

# Round the centre and signed radial component together. Rounding
# separately can erase a small speed or change a following birth.
@noinline function _neutral_precise_scatter(v, u, direction, turn, mp::T, mn) where {T}
    if T <: Union{Float32,Float64} && mn isa T && _boris_accuracy_mode()
        # Tiny Float64 velocities can lose their squares even in the bounded
        # calculation. Scale by a power of two and undo it only when that
        # product is exact. A subnormal output needs the direct final rounding.
        tiny = T === Float64 && max(maximum(abs, v), maximum(abs, u)) < sqrt(floatmin(T))
        a, b = tiny ? (v ./ floatmin(T), u ./ floatmin(T)) : (v, u)
        trial = _neutral_bounded_scatter(a, b, direction[3], turn, mp, mn)
        if trial !== nothing
            tiny || return trial
            all(x -> iszero(x) || abs(x) >= 1, trial) && return trial .* floatmin(T)
        end
    end
    return _neutral_exact_scatter(v, u, direction, turn, mp, mn)
end

@noinline function _neutral_exact_scatter(v, u, direction, turn, mp::T, mn) where {T}
    Q = _exact_rational
    fraction = Q(mn) / (Q(mp) + Q(mn))
    relative = map(-, map(Q, v), map(Q, u))
    radius2 = fraction^2 * sum(abs2, relative)
    squares = _neutral_direction_squares(direction, turn)
    try
        return ntuple(Val(3)) do c
            center = Q(v[c]) - fraction * relative[c]
            square = radius2 * squares[c]
            iszero(square) && return _from_exact(T, center)
            # The rounded direction can be a signed zero even when the
            # radius restores a nonzero component.
            signed = signbit(direction[c]) ? -square : square
            # signed / sqrt(square) gives the signed radial component.
            _round_inverse_root_sum(T, center, signed, square, "scattered velocity")
        end
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("collide_neutral_mcc!: scattered velocity must be finite"))
    end
end

"""
    collide_neutral_mcc!(ps::ParticleSet{D,T}, dt; nσ, T_n, m_n=1.0,
                         u_n=(0.0,0.0,0.0), rng=Random.default_rng(),
                         work=nothing) -> ps

One **Monte-Carlo-collision (MCC)** substep of elastic scattering off a background
**neutral gas** — a thermal reservoir at temperature `T_n`, mass `m_n`, bulk drift
`u_n`, and density×cross-section product `nσ = n_n·σ`. For each charged particle
(mass `m_p = ps.m`) a neutral partner velocity `v_n` is drawn from the neutral
Maxwellian; with probability `P = 1 − exp(−nσ·|g|·dt)` (relative speed `|g| = |v−v_n|`)
the pair scatters **elastically and isotropically in the centre-of-mass frame**:

    V = (m_p v + m_n v_n)/(m_p+m_n),   g' = |g| n̂  (n̂ isotropic),   v ← V + (m_n/(m_p+m_n)) g'

In exact arithmetic each binary collision conserves the momentum and energy
of the particle and neutral together. The stored velocity is rounded to the
particle precision. A fresh neutral is sampled and discarded each collision,
so the charged population can exchange momentum and energy with the reservoir.
Its temperature relaxes toward `T_n` and its drift toward `u_n`. At equilibrium
its component thermal speed is `sqrt(T_n / m_p)`.

`nσ ≥ 0`, `T_n ≥ 0`, `dt ≥ 0`, `m_n > 0`. The elastic and ionizing operators
retain a representable thermal speed even if the variance overflows or
underflows. Nonzero rate, temperature and drift inputs must remain nonzero
at particle precision. The update is transactional: invalid sampled or
computed states throw without changing `ps`. By default this uses three temporary
velocity vectors; repeated callers can pass a non-aliasing 3-tuple of particle-length
vectors as `work` to reuse that storage. Returns `ps`.
"""
function collide_neutral_mcc!(
    ps::ParticleSet{D,T},
    dt::Real;
    nσ::Real,
    T_n::Real,
    m_n::Real = 1.0,
    u_n::NTuple{3,<:Real} = (0.0, 0.0, 0.0),
    rng = Random.default_rng(),
    work = nothing,
) where {D,T}
    nσT = _neutral_input("nσ (density×cross-section)", nσ, T)
    dtT = _represented_nonnegative_dt(T, dt; name = "collide_neutral_mcc!")
    TnT = _neutral_input("T_n", T_n, T)
    mnT = _require_finite_positive_real("m_n", m_n, T)
    mp = _require_finite_positive_real("particle mass ps.m", ps.m, T)
    unx = _neutral_input("u_n[1]", u_n[1], T, _require_finite_real)
    uny = _neutral_input("u_n[2]", u_n[2], T, _require_finite_real)
    unz = _neutral_input("u_n[3]", u_n[3], T, _require_finite_real)
    N = _check_particle_storage_axes(ps)
    _require_finite_particle_velocities(ps, "collide_neutral_mcc!")
    (N == 0 || iszero(nσT) || iszero(dtT)) && return ps
    _require_collision_outputs(ps, "collide_neutral_mcc!")
    vthn = _neutral_thermal_speed(TnT, mnT)
    return _neutral_mcc_apply!(nothing, ps, dtT, nσT, vthn, mnT, mp, (unx, uny, unz), rng, work)
end

function _neutral_mcc_apply!(
    receive,
    ps::ParticleSet{D,T},
    dt::T,
    rate,
    vthn::T,
    neutral_mass::T,
    mp::T,
    drift::NTuple{3,T},
    rng,
    work,
    exact_depth = nothing,
) where {D,T}
    vx, vy, vz = ps.v
    unx, uny, unz = drift
    # Form the mass fractions from a ratio ≤ 1. Directly evaluating mp + mnT or
    # mp*v can overflow even when the centre-of-mass velocity is representable.
    if mp >= neutral_mass
        ratio = neutral_mass / mp
        denom = one(T) + ratio
        μp = one(T) / denom
        μn = ratio / denom
    else
        ratio = mp / neutral_mass
        denom = one(T) + ratio
        μp = ratio / denom
        μn = one(T) / denom
    end
    vnew = _collision_velocity_work(ps, work, "collide_neutral_mcc!")
    nvx, nvy, nvz = vnew
    twoπ = 2 * T(π)
    @inbounds for p = 1:nparticles(ps)
        vnx = _neutral_sample(unx, vthn, randn(rng, T))
        vny = _neutral_sample(uny, vthn, randn(rng, T))
        vnz = _neutral_sample(unz, vthn, randn(rng, T))
        (isfinite(vnx) && isfinite(vny) && isfinite(vnz)) ||
            throw(ArgumentError("collide_neutral_mcc!: sampled neutral velocity must be finite"))
        gx = vx[p] - vnx
        gy = vy[p] - vny
        gz = vz[p] - vnz
        (isfinite(gx) && isfinite(gy) && isfinite(gz)) ||
            throw(ArgumentError("collide_neutral_mcc!: relative velocity exceeds numeric range"))
        gmag = hypot(gx, gy, gz)
        isfinite(gmag) ||
            throw(ArgumentError("collide_neutral_mcc!: relative speed exceeds numeric range"))
        gmag > 0 || continue
        initial, partner = (vx[p], vy[p], vz[p]), (vnx, vny, vnz)
        draw, Pcoll = _collision_trial(rate, gmag, dt, (gx, gy, gz), rng, (initial, partner))
        draw < Pcoll || continue
        if exact_depth !== nothing && rate isa T && iszero(vthn) && Pcoll < floatmin(T)
            exact_depth[] |= _collision_new_depth(rate, gmag, dt)
        end
        cosχ = 2 * rand(rng, T) - one(T)            # isotropic elastic scatter in CM
        # Near a pole the rounding of cosχ² alone can dominate the
        # transverse kick. Keep the product remainder in the difference.
        radial = one(T) - cosχ * cosχ
        polar = T <: _IEEEFloat && radial < T(1 / 16384)
        polar && (radial = fma(-cosχ, cosχ, one(T)))
        sinχ = sqrt(max(zero(T), radial))
        turn = rand(rng, T)
        # A quarter turn has an exact zero component. A residual from
        # evaluating cos(π/2) or sin(π) can become a large transverse kick.
        # The same reduction keeps an accurate azimuth on small polar kicks.
        sy, cx = (polar || isinteger(4turn)) ? sincospi(2turn) : sincos(twoπ * turn)
        if T <: Union{Float16,Float32,Float64} &&
           (iszero(sinχ) || (iszero(cosχ) && isinteger(8turn)))
            direction = (sinχ * cx, sinχ * sy, cosχ)
            result = _neutral_precise_scatter(initial, partner, direction, turn, mp, neutral_mass)
            nvx[p], nvy[p], nvz[p] = result
            receive === nothing || receive(p, initial, result)
            continue
        end
        radius = _neutral_mass_product(μn, gmag, neutral_mass, mp)
        if radius < floatmin(T)
            direction = (sinχ * cx, sinχ * sy, cosχ)
            result = _neutral_tiny_scatter(
                initial,
                partner,
                (gx, gy, gz),
                μn,
                neutral_mass,
                mp,
                direction,
                turn,
            )
            nvx[p], nvy[p], nvz[p] = result
            receive === nothing || receive(p, initial, result)
            continue
        end
        # Centre of mass and radius of the scattering sphere.
        Vx =
            _neutral_mass_product(μp, vx[p], mp, neutral_mass) +
            _neutral_mass_product(μn, vnx, neutral_mass, mp)
        Vy =
            _neutral_mass_product(μp, vy[p], mp, neutral_mass) +
            _neutral_mass_product(μn, vny, neutral_mass, mp)
        Vz =
            _neutral_mass_product(μp, vz[p], mp, neutral_mass) +
            _neutral_mass_product(μn, vnz, neutral_mass, mp)
        outx = _neutral_drift_component(
            vx[p],
            gx,
            gmag,
            radius,
            sinχ * cx,
            μn,
            neutral_mass,
            mp,
            Vx + radius * sinχ * cx,
        )
        outy = _neutral_drift_component(
            vy[p],
            gy,
            gmag,
            radius,
            sinχ * sy,
            μn,
            neutral_mass,
            mp,
            Vy + radius * sinχ * sy,
        )
        outz = _neutral_drift_component(
            vz[p],
            gz,
            gmag,
            radius,
            cosχ,
            μn,
            neutral_mass,
            mp,
            Vz + radius * cosχ,
        )
        if polar && iszero(gx) && iszero(gy) && signbit(gz) == signbit(cosχ)
            # Along the axis the increment is radius * (cosχ - sign(gz)).
            # Subtract before multiplying when the two directions agree.
            outz = fma(radius, cosχ - copysign(one(T), gz), vz[p])
        end
        # A moving ionization target can share two large components with
        # the scattered particle. Even a single component lost to roundoff
        # can then decide the reaction. Allow for the angular and centre
        # errors at the scale of the radius, as well as a slow lab velocity.
        # An almost unchanged component can also set the relative speed.
        # For example, when both particles share a velocity along one axis
        # and the outgoing direction is perpendicular to it, summing the
        # two rounded contributions to the centre can add a spurious kick.
        # Near floatmax they can even overflow before a finite inward kick.
        if T <: _IEEEFloat && (
            !isfinite(max(abs(outx), abs(outy), abs(outz))) ||
            max(abs(outx), abs(outy), abs(outz)) <= sqrt(eps(T)) * radius ||
            min(abs(outx), abs(outy), abs(outz)) <= 64eps(T) * radius ||
            min(
                abs(gmag * (sinχ * cx) - gx),
                abs(gmag * (sinχ * sy) - gy),
                abs(gmag * cosχ - gz),
            ) <= 64eps(T) * gmag
        )
            direction = (sinχ * cx, sinχ * sy, cosχ)
            outx, outy, outz =
                _neutral_precise_scatter(initial, partner, direction, turn, mp, neutral_mass)
        end
        (isfinite(outx) && isfinite(outy) && isfinite(outz)) ||
            throw(ArgumentError("collide_neutral_mcc!: scattered velocity must be finite"))
        nvx[p] = outx
        nvy[p] = outy
        nvz[p] = outz
        receive === nothing || receive(p, (vx[p], vy[p], vz[p]), (outx, outy, outz))
    end
    for c = 1:3
        copyto!(ps.v[c], vnew[c])
    end
    return ps
end

# ---------------------------------------------------------------- electron-impact ionization

# Enclose each nonnegative operation with adjacent floats. Most particles can
# then use ordinary arithmetic; uncertain thresholds use their exact stored bits.
@inline _ionization_nonnegative_lower(x::T) where {T} = max(zero(T), prevfloat(x))

@inline function _ionization_energy_bounds(v::NTuple{3,T}, mass::T) where {T}
    x, y, z = v[1] * v[1], v[2] * v[2], v[3] * v[3]
    lower = _ionization_nonnegative_lower(
        _ionization_nonnegative_lower(
            _ionization_nonnegative_lower(x) + _ionization_nonnegative_lower(y),
        ) + _ionization_nonnegative_lower(z),
    )
    upper = nextfloat(nextfloat(nextfloat(x) + nextfloat(y)) + nextfloat(z))
    lower = _ionization_nonnegative_lower(_ionization_nonnegative_lower(mass * lower) / T(2))
    upper = nextfloat(nextfloat(mass * upper) / T(2))
    return lower, upper
end

_ionization_exact_speed_squared(v) = sum(x -> _exact_rational(x)^2, v)
_ionization_exact_energy(v, mass) = _exact_rational(mass) * _ionization_exact_speed_squared(v) / 2

@inline function _ionization_eligible(v, mass, loss, lower, upper)
    iszero(loss) && return any(!iszero, v)
    loss < lower && return true
    loss >= upper && return false
    return _ionization_exact_energy(v, mass) > _exact_rational(loss)
end

function _ionization_exact_cooling(v::NTuple{3,T}, mass::T, loss::T) where {T}
    energy = _ionization_exact_energy(v, mass)
    remaining = (energy - _exact_rational(loss)) / energy
    return ntuple(Val(3)) do c
        copysign(_sqrt_from_exact(T, _exact_rational(v[c])^2 * remaining), v[c])
    end
end

@inline function _ionization_component_certified(
    value::T,
    scale::T,
    low_scale::T,
    high_scale::T,
) where {T}
    iszero(value) && return true
    magnitude = abs(value)
    output = magnitude * scale
    lower = _ionization_nonnegative_lower(magnitude * low_scale)
    upper = nextfloat(magnitude * high_scale)
    (lower > zero(T) && isfinite(upper) && isfinite(output)) || return false
    error = max(nextfloat(abs(output - lower)), nextfloat(abs(upper - output)))
    # Six machine eps bounds the ordinary component's relative error. Tight
    # threshold/subnormal cases use the complete exact component instead.
    tolerance = prevfloat((T(6) * eps(T)) * lower)
    return error <= tolerance
end

@inline function _ionization_cooling(
    v::NTuple{3,T},
    mass::T,
    loss::T,
    lower::T,
    upper::T,
    speed::T,
    threshold::T,
) where {T}
    iszero(loss) && return v
    if lower > loss && isfinite(upper) && isfinite(speed) && isfinite(threshold)
        low_remaining = _ionization_nonnegative_lower(one(T) - nextfloat(loss / lower))
        high_remaining =
            min(one(T), nextfloat(one(T) - _ionization_nonnegative_lower(loss / upper)))
        low_scale = _ionization_nonnegative_lower(sqrt(low_remaining))
        high_scale = nextfloat(sqrt(high_remaining))
        ratio = threshold / speed
        scale = sqrt(max(zero(T), one(T) - ratio * ratio))
        if all(x -> _ionization_component_certified(x, scale, low_scale, high_scale), v)
            return map(x -> x * scale, v)
        end
    end
    return _ionization_exact_cooling(v, mass, loss)
end

function _collision_exact_probability(v::NTuple{3,T}, rate, dt::T, u = nothing) where {T}
    Q = _exact_rational
    speed_squared = if u === nothing
        _ionization_exact_speed_squared(v)
    else
        # Rounding v - u first can put the depth on the wrong side of a midpoint.
        sum(abs2, map(-, map(Q, v), map(Q, u)))
    end
    depth_squared = (Q(rate) * Q(dt))^2 * speed_squared
    return -expm1(-_sqrt_from_exact(T, depth_squared))
end

# Scale all subnormal components by the same power of two. Their squares
# now fit easily in Float64, even for a lone minimum subnormal. Certify
# the rounding of the complete depth before restoring its exponent. A
# subnormal depth needs the exact path to avoid rounding twice.
@noinline function _collision_tiny_probability(v::NTuple{3,T}, rate::T, dt::T) where {T}
    if T <: Union{Float32,Float64} && _boris_accuracy_mode()
        r, er = frexp(rate)
        h, eh = frexp(dt)
        e = exponent(floatmin(T))
        scaled = map(x -> ldexp(Float64(x), -e), v)
        factor = _bounded(r) * _bounded(h)
        square = factor * factor * _formula_dot(_BoundedNumber(), scaled, scaled)
        root = _bounded_root(T, square)
        depth = ldexp(T(root), er + eh + e)
        depth > floatmin(T) && return -expm1(-depth)
    end
    return _collision_exact_probability(v, rate, dt)
end

# A subnormal speed can lose most of its significand before a large
# rate or duration restores the optical depth to the ordinary range.
@inline function _collision_probability(rate::T, speed::T, dt::T, v) where {T}
    if isfinite(speed) && speed >= floatmin(T)
        probability = _collision_probability(rate, speed, dt)
        # A rounded norm or product can move the depth across half of the
        # smallest subnormal. A zero draw then changes the event.
        if T <: _IEEEFloat && probability < floatmin(T)
            return _collision_exact_probability(v, rate, dt)
        end
        return probability
    end
    speed < floatmin(T) && return _collision_tiny_probability(v, rate, dt)
    return _collision_exact_probability(v, rate, dt)
end

# The exact depth may change a subnormal probability. A draw above
# twice the smallest normal cannot fall in that interval. Avoid exact
# arithmetic in that case while taking the same single draw.
@inline function _collision_trial(rate, speed::T, dt::T, v, rng, pair = nothing) where {T}
    draw = rand(rng, T)
    if T <: _IEEEFloat && isfinite(speed) && speed >= floatmin(T)
        if rate isa T
            probability = _collision_probability(rate, speed, dt)
            if draw > 2floatmin(T) || probability >= floatmin(T)
                return draw, probability
            end
        end
        pair === nothing || return draw, _collision_exact_probability(pair[1], rate, dt, pair[2])
        return draw, _collision_exact_probability(v, rate, dt)
    end
    return draw, _collision_probability(rate, speed, dt, v)
end

# Earlier cold files used a rounded norm and a scaled product when
# the speed was normal. Tag a birth or kick that was impossible then.
@inline function _collision_new_depth(rate::T, speed::T, dt::T) where {T}
    return isfinite(speed) &&
           speed >= floatmin(T) &&
           iszero(_collision_probability(rate, speed, dt))
end

# A density times area supplied as an exact product must keep its exponent
# and significand until the whole optical depth is formed.
_collision_probability(rate::Rational{BigInt}, speed, dt::AbstractFloat, v) =
    _collision_exact_probability(v, rate, dt)

@inline function _ionization_candidate_probability(::Nothing, velocity, me, Eiz, rate, dt)
    lower, upper = _ionization_energy_bounds(velocity, me)
    _ionization_eligible(velocity, me, Eiz, lower, upper) || return nothing
    speed = hypot(velocity...)
    return _collision_probability(rate, speed, dt, velocity)
end

@inline function _ionization_primary_after(::Nothing, velocity, me, Eiz, threshold)
    lower, upper = _ionization_energy_bounds(velocity, me)
    return _ionization_cooling(velocity, me, Eiz, lower, upper, hypot(velocity...), threshold)
end

function _ionization_pairs_after(first::UInt64, events::Int)
    first > 0 && events >= 0 && UInt64(events) <= (typemax(UInt64) - first) ÷ 2 ||
        throw(ArgumentError("ionization global pair id space is exhausted"))
    return first + 2UInt64(events)
end

function _reserve_ionization_ids(
    ids::AbstractVector{UInt64},
    nextid::Union{Nothing,Base.RefValue{UInt64}},
    count::Int,
    species::AbstractString,
)
    count > 0 || throw(ArgumentError("ionization id reservation requires a positive count"))
    livemax = isempty(ids) ? zero(UInt64) : maximum(ids)
    livemax < typemax(UInt64) ||
        throw(ArgumentError("ionize_mcc!: $species particle id space is exhausted"))
    livefirst = livemax + one(UInt64)
    requested = nextid === nothing ? livefirst : max(max(nextid[], one(UInt64)), livefirst)
    countU = UInt64(count)
    countU <= typemax(UInt64) - requested ||
        throw(ArgumentError("ionize_mcc!: $species particle id counter is exhausted"))
    return requested, requested + countU
end

"""
    ionize_mcc!(electrons::ParticleSet{D,T}, ions::ParticleSet{D,T}, dt;
                nσ_iz, E_iz, T_n=0.0, m_n=1.0, u_n=(0.0,0.0,0.0),
                rng=Random.default_rng()) -> nionized

One **electron-impact ionization** MCC substep: `e_fast + N → e_primary + e_secondary + N⁺`.
Each electron with kinetic energy `KE = ½ mₑ|v|² > E_iz` ionizes a background neutral with
probability `P = 1 − exp(−nσ_iz·|v|·dt)`. Eligibility uses the strict energy
comparison for the stored finite components, including when intermediate norms overflow.
Uncertain cooling components are evaluated from the complete expression before rounding;
an overflowing norm alone does not saturate a representable optical depth. On ionization:

  * the incident (primary) electron is cooled by the binding energy `E_iz` in
    exact arithmetic. The speed rescaling factor is `√((KE−E_iz)/KE)`. Stored
    velocities carry the rounding of that rescaling.
  * a **secondary electron** and a **positive ion** are created at the incident position, each
    with a velocity drawn from the neutral Maxwellian (temperature `T_n`, mass `m_n`, drift
    `u_n`), inheriting the incident macro-particle weight.

`electrons` and `ions` grow by the number of ionizations (in place, via `append_particles!`),
which is returned. Net charge change per event is zero (`+1 e⁻`, `+1 ion` from a neutral). The
neutral reservoir supplies the secondary/ion energy and absorbs recoil momentum.
With `T_n=0` and zero neutral drift, the newborns are stationary. The target
weighted electron energy loss is `E_iz Σ_{p∈ionized} w_p`.

`nσ_iz ≥ 0`, `E_iz ≥ 0`, `T_n ≥ 0`, `dt ≥ 0`, `m_n > 0`. The electron species must
have finite negative charge and the ion species the exactly opposite positive charge, as required
by the neutral pair-creation model. Each nonzero rate, binding energy,
temperature and drift component must remain nonzero at particle precision.
Elastic-secondary reservoir model (a
differential-cross-section secondary spectrum is the upgrade). Returns the ionization count.

**Particle ids.** Persistent per-species counters `e_nextid` and `i_nextid`
(`Ref{UInt64}`) reserve monotone IDs within each population, including across
deletions when the caller persists the counters. Pass the same reference for
both counters to allocate consecutive pairs above both live maxima, electron
first. Existing IDs must already be distinct for global uniqueness. Omitted
counters start after the largest live ID in each population and can reissue
removed IDs.
"""
function ionize_mcc!(
    electrons::ParticleSet{D,T},
    ions::ParticleSet{D,T},
    dt::Real;
    nσ_iz::Real,
    E_iz::Real,
    T_n::Real = 0.0,
    m_n::Real = 1.0,
    u_n::NTuple{3,<:Real} = (0.0, 0.0, 0.0),
    e_nextid::Union{Nothing,Base.RefValue{UInt64}} = nothing,
    i_nextid::Union{Nothing,Base.RefValue{UInt64}} = nothing,
    rng = Random.default_rng(),
) where {D,T}
    return _ionize_mcc_batch!(
        nothing,
        electrons,
        ions,
        dt,
        _neutral_input("nσ_iz", nσ_iz, T),
        E_iz,
        T_n,
        m_n,
        u_n,
        e_nextid,
        i_nextid,
        rng,
    )
end

@inline _record_ionization_cooling!(::Nothing, before, after, mass, weight, frame) = nothing
_ionization_receipt_frame(receipt, frame, k, drift) = _ionization_event_frame(frame, k)

# The constant law stores nσ in rates. Tabulated laws store n and apply
# the exact cross section for the current primary and target before weighting.
struct _IonizationStreamBatch{T,N,C,B<:_IonizationTargetBounds}
    frames::NTuple{N,NTuple{3,Rational{BigInt}}}
    velocities::NTuple{N,NTuple{3,T}}
    rates::NTuple{N,Rational{BigInt}}
    threshold_speed_squared::Rational{BigInt}
    cross_section::C
    hazards::Vector{Rational{BigInt}}
    targets::Vector{Int}
    bounds::B
end

# One target for all electrons, as the exact rules know it, with its bounds.
struct _IonizationSingleTarget{S,B<:_IonizationTargetBounds}
    source::S
    bounds::B
end

const _IonizationCellWitness{T} = @NamedTuple{primary_id::UInt64, incoming::NTuple{3,T}}

struct _IonizationCellBatch{T,D,C,B<:_IonizationTargetBounds}
    frames::Vector{NTuple{3,Rational{BigInt}}}
    velocities::Vector{NTuple{3,T}}
    rates::Vector{Rational{BigInt}}
    threshold_speed_squared::Rational{BigInt}
    cross_section::C
    targets::Vector{Int}
    position::NTuple{D,Vector{T}}
    dimensions::NTuple{D,Int}
    inverse_cell_length::NTuple{D,Rational{BigInt}}
    witnesses::Vector{_IonizationCellWitness{T}}
    bounds::B
    cell_bounds::NTuple{D,_Enclosure}

    function _IonizationCellBatch(
        frames::Vector{NTuple{3,Rational{BigInt}}},
        velocities::Vector{NTuple{3,T}},
        rates::Vector{Rational{BigInt}},
        threshold_speed_squared::Rational{BigInt},
        cross_section::C,
        targets::Vector{Int},
        position::NTuple{D,Vector{T}},
        dimensions::NTuple{D,Int},
        inverse_cell_length::NTuple{D,Rational{BigInt}},
        witnesses::Vector{_IonizationCellWitness{T}},
        bounds::B,
    ) where {T,D,C,B<:_IonizationTargetBounds}
        return new{T,D,C,B}(
            frames,
            velocities,
            rates,
            threshold_speed_squared,
            cross_section,
            targets,
            position,
            dimensions,
            inverse_cell_length,
            witnesses,
            bounds,
            map(_enclose, inverse_cell_length),
        )
    end
end

struct _IonizationProductCells
    primary::Vector{Int}
    targets::Dict{Int,Vector{Int}}
end

const _IonizationResidenceChange = @NamedTuple{time::Rational{BigInt}, target::Int, entering::Bool}
const _IonizationResidenceSample{T} =
    @NamedTuple{clock_draw::T, donor_draw::Union{Nothing,T}, time::Rational{BigInt}}

# `stays` holds bounds of the times that the targets spend in each cell.
const _IonizationStay = @NamedTuple{target::Int, duration::_Enclosure}

struct _IonizationProductResidence{T}
    primary::Vector{Int}
    changes::Dict{Int,Vector{_IonizationResidenceChange}}
    samples::Vector{_IonizationResidenceSample{T}}
    stays::Dict{Int,Vector{_IonizationStay}}

    function _IonizationProductResidence{T}(
        primary::Vector{Int},
        changes::Dict{Int,Vector{_IonizationResidenceChange}},
        samples::Vector{_IonizationResidenceSample{T}},
        stays::Dict{Int,Vector{_IonizationStay}},
    ) where {T}
        return new{T}(primary, changes, samples, stays)
    end
end

# The electrons react one after another, and each takes its weight from its atom at once. `scale`
# turns the weight of an atom into its rate, and `weights` are those of the electrons.
struct _IonizationProductBatch{T,C,S,B<:_IonizationTargetBounds}
    frames::Vector{NTuple{3,Rational{BigInt}}}
    velocities::Vector{NTuple{3,T}}
    rates::Vector{Rational{BigInt}}
    threshold_speed_squared::Rational{BigInt}
    cross_section::C
    hazards::Vector{Rational{BigInt}}
    targets::Vector{Int}
    products::Vector{Int}
    cells::S
    bounds::B
    scale::Rational{BigInt}
    weights::Vector{T}

    function _IonizationProductBatch(
        frames::Vector{NTuple{3,Rational{BigInt}}},
        velocities::Vector{NTuple{3,T}},
        rates::Vector{Rational{BigInt}},
        threshold_speed_squared::Rational{BigInt},
        cross_section::C,
        hazards::Vector{Rational{BigInt}},
        targets::Vector{Int},
        products::Vector{Int},
        cells::S,
        bounds::B,
        scale::Rational{BigInt},
        weights::Vector{T},
    ) where {
        T,
        C,
        S<:Union{Nothing,_IonizationProductCells,_IonizationProductResidence{T}},
        B<:_IonizationTargetBounds,
    }
        return new{T,C,S,B}(
            frames,
            velocities,
            rates,
            threshold_speed_squared,
            cross_section,
            hazards,
            targets,
            products,
            cells,
            bounds,
            scale,
            weights,
        )
    end
end

const _IonizationVelocityBatch{T} =
    Union{_IonizationStreamBatch{T},_IonizationCellBatch{T},_IonizationProductBatch{T}}

function _ionization_cross_section_at(table, energy)
    knots, areas = table.energy, table.cross_section
    energy < first(knots) && return zero(energy)
    if energy > last(knots)
        return table.above_table === :hold ? last(areas) : zero(energy)
    end
    energy == last(knots) && return last(areas)

    lower, upper = firstindex(knots), lastindex(knots)
    while upper - lower > 1
        middle = lower + (upper - lower) ÷ 2
        if knots[middle] <= energy
            lower = middle
        else
            upper = middle
        end
    end
    fraction = (energy - knots[lower]) / (knots[upper] - knots[lower])
    return areas[lower] + fraction * (areas[upper] - areas[lower])
end

_ionization_target_coefficient(::Nothing, rate, speed_squared) = rate

function _ionization_target_coefficient(table::NamedTuple, density, speed_squared)
    area = _ionization_cross_section_at(table, table.energy_factor * speed_squared)
    return iszero(area) ? nothing : density * area
end

_ionization_has_targets(frame, rate) = !iszero(rate)
_ionization_has_targets(batch::_IonizationVelocityBatch, rate) = any(!iszero, batch.rates)
_ionization_has_targets(target::_IonizationSingleTarget, rate) =
    _ionization_has_targets(target.source, rate)

@inline function _ionization_select_target!(::Nothing, velocity, me, Eiz, rate, dt, rng, p)
    lower, upper = _ionization_energy_bounds(velocity, me)
    _ionization_eligible(velocity, me, Eiz, lower, upper) || return false
    draw, probability = _collision_trial(rate, hypot(velocity...), dt, velocity, rng)
    return draw < probability
end

@inline function _ionization_select_target!(frame, velocity, me, Eiz, rate, dt, rng, p)
    probability = _ionization_candidate_probability(frame, velocity, me, Eiz, rate, dt)
    return probability !== nothing && rand(rng, typeof(dt)) < probability
end

function _ionization_select_target!(
    target::_IonizationSingleTarget,
    velocity,
    me,
    Eiz,
    rate,
    dt::T,
    rng,
    p,
) where {T}
    bounds = target.bounds
    v, frame, density = map(_enclose, velocity), only(bounds.velocities), only(bounds.rates)
    choice = _ionization_choice(T, _bounded_hazard(T, bounds, v, frame, density), dt, rng)
    choice.certain && return choice.reacts
    probability = _ionization_candidate_probability(target.source, velocity, me, Eiz, rate, dt)
    return probability !== nothing && _ionization_draw(choice, rng) < probability
end

_ionization_target_rows(batch::Union{_IonizationStreamBatch,_IonizationProductBatch}, p) =
    eachindex(batch.hazards)
function _ionization_target_rows(
    batch::_IonizationProductBatch{T,C,_IonizationProductCells},
    p,
) where {T,C}
    return get(batch.cells.targets, batch.cells.primary[p], nothing)
end
_ionization_target_group(batch, p) = 1
_ionization_target_group(
    batch::_IonizationProductBatch{T,C,_IonizationProductCells},
    p,
) where {T,C} = batch.cells.primary[p]

function _ionization_velocity_hazard(batch::_IonizationVelocityBatch{T}, velocity, target) where {T}
    rate = batch.rates[target]
    iszero(rate) && return zero(rate)
    speed_squared = sum(abs2, map(-, velocity, batch.frames[target]))
    speed_squared > batch.threshold_speed_squared || return zero(rate)
    coefficient = _ionization_target_coefficient(batch.cross_section, rate, speed_squared)
    coefficient === nothing && return zero(rate)
    return coefficient * _scaled_positive_rational_root(T, speed_squared, RoundNearest)
end

_ionization_hazard_probability(::Type{T}, dt, hazard) where {T} =
    -expm1(-_from_exact(T, _exact_rational(dt) * hazard))

@inline function _ionization_target_cell(
    position,
    dimensions::NTuple{D,Int},
    inverse_cell_length,
    cell_bounds,
    p,
) where {D}
    node = ntuple(Val(D)) do d
        x = position[d][p]
        cell = _certain_cell(x, cell_bounds[d], dimensions[d])
        cell < 0 || return cell + 1
        coordinate = _exact_rational(x) * inverse_cell_length[d]
        0 <= coordinate < dimensions[d] ||
            throw(ArgumentError("cell-stock primaries must be in the represented periodic box"))
        return floor(Int, coordinate) + 1
    end
    return LinearIndices(dimensions)[node...]
end

function _ionization_select_target!(
    batch::_IonizationCellBatch{T,D},
    velocity,
    me,
    Eiz,
    rate,
    dt,
    rng,
    p,
) where {T,D}
    (; position, dimensions, inverse_cell_length, cell_bounds, bounds) = batch
    j = _ionization_target_cell(position, dimensions, inverse_cell_length, cell_bounds, p)
    iszero(batch.rates[j]) && return false
    v = map(_enclose, velocity)
    bound = _bounded_hazard(T, bounds, v, bounds.velocities[j], bounds.rates[j])
    choice = _ionization_choice(T, bound, dt, rng)
    choice.certain && !choice.reacts && return false
    if !choice.certain
        hazard = _ionization_velocity_hazard(batch, map(_exact_rational, velocity), j)
        iszero(hazard) && return false
        probability = _ionization_hazard_probability(T, dt, hazard)
        !iszero(probability) && _ionization_draw(choice, rng) < probability || return false
    end
    push!(batch.targets, j)
    return true
end

# The target of an electron after the exact rules, or 0 if it does not react. `choice` and `second`
# hold the random numbers that the bounds took before they left the decision open.
function _ionization_exact_target!(
    batch::_IonizationVelocityBatch{T},
    rows,
    velocity,
    dt,
    rng,
    choice::_IonizationChoice{T},
    second,
) where {T}
    Q = _exact_rational
    v = map(Q, velocity)
    total = zero(Rational{BigInt})
    first_eligible = 0
    multiple = false
    for j in rows
        hazard = _ionization_velocity_hazard(batch, v, j)
        if !iszero(hazard)
            multiple = first_eligible != 0
            first_eligible = multiple ? first_eligible : j
        end
        batch.hazards[j] = hazard
        total += hazard
    end
    iszero(total) && return 0
    probability = _ionization_hazard_probability(T, dt, total)
    !iszero(probability) && _ionization_draw(choice, rng) < probability || return 0
    multiple || return first_eligible
    draw = Q(second === nothing ? rand(rng, T) : second) * total
    cumulative = zero(total)
    for j in rows
        cumulative += batch.hazards[j]
        draw < cumulative && return j
    end
    return first_eligible
end

function _ionization_select_target!(
    batch::_IonizationVelocityBatch{T},
    velocity,
    me,
    Eiz,
    rate,
    dt,
    rng,
    p,
) where {T}
    rows = _ionization_target_rows(batch, p)
    rows === nothing && return false
    bounds, group = batch.bounds, _ionization_target_group(batch, p)
    choice = _ionization_choice!(T, bounds, rows, group, velocity, dt, rng)
    choice.certain && !choice.reacts && return false
    target, second = 0, nothing
    if choice.certain
        target, second = _ionization_certain_target(T, bounds.hazards, rows, rng)
    end
    if iszero(target)
        target = _ionization_exact_target!(batch, rows, velocity, dt, rng, choice, second)
        iszero(target) && return false
    end
    push!(batch.targets, target)
    _ionization_spend!(batch, target, p)
    return true
end

_ionization_spend!(batch, target, p) = nothing
_ionization_spend!(batch::_IonizationProductBatch, target, p) =
    _ionization_withdraw!(batch, target, _exact_rational(batch.weights[p]))

function _ionization_withdraw!(batch::_IonizationProductBatch, target, weight)
    rest = batch.rates[target] - batch.scale * weight
    rest >= 0 ||
        throw(ArgumentError("ionization batch exceeds the remaining neutral product weight"))
    batch.rates[target] = rest
    batch.bounds.rates[target] = _enclose(rest)
    return nothing
end

_ionization_event_frame(frame, k) = frame
_ionization_event_frame(batch::_IonizationVelocityBatch, k) = batch.frames[batch.targets[k]]
_ionization_event_frame(target::_IonizationSingleTarget, k) =
    _ionization_event_frame(target.source, k)

@inline function _ionization_birth_velocities(frame, k, drift::NTuple{3,T}, vth, rng) where {T}
    # The legacy owner consumes six normal draws, including at zero thermal speed.
    return (
        _neutral_sample(drift[1], vth, randn(rng, T)),
        _neutral_sample(drift[2], vth, randn(rng, T)),
        _neutral_sample(drift[3], vth, randn(rng, T)),
        _neutral_sample(drift[1], vth, randn(rng, T)),
        _neutral_sample(drift[2], vth, randn(rng, T)),
        _neutral_sample(drift[3], vth, randn(rng, T)),
    )
end

function _ionization_birth_velocities(
    batch::_IonizationVelocityBatch,
    k,
    drift::NTuple{3,T},
    vth,
    rng,
) where {T}
    v = batch.velocities[batch.targets[k]]
    return (v..., v...)
end

_ionization_prepare_events(frame, ::Nothing, electrons, selected, me, mi, Eiz, rng) = nothing

function _ionization_prepare_events(
    batch::_IonizationCellBatch,
    ::Nothing,
    electrons,
    selected,
    me,
    mi,
    Eiz,
    rng,
)
    sizehint!(batch.witnesses, length(selected))
    for p in selected
        push!(
            batch.witnesses,
            (primary_id = electrons.id[p], incoming = ntuple(c -> electrons.v[c][p], 3)),
        )
    end
    return nothing
end

function _ionize_mcc_batch!(
    receipt,
    electrons::ParticleSet{D,T},
    ions::ParticleSet{D,T},
    dt,
    nσT,
    E_iz,
    T_n,
    m_n,
    u_n,
    e_nextid,
    i_nextid,
    rng,
    frame = nothing,
    impact_work = nothing,
    exact_depth = nothing,
) where {D,T}
    dtT = _represented_nonnegative_dt(T, dt; name = "ionize_mcc!")
    Eiz = _neutral_input("E_iz", E_iz, T)
    TnT = _neutral_input("T_n", T_n, T)
    mnT = _require_finite_positive_real("m_n", m_n, T)
    me = _require_finite_positive_real("electron mass", electrons.m, T)
    mi = _require_finite_positive_real("ion mass", ions.m, T)
    qe = _require_finite_real("electron charge", electrons.q, T)
    qi = _require_finite_real("ion charge", ions.q, T)
    qe < zero(T) || throw(ArgumentError("ionize_mcc!: electron species charge must be negative"))
    qi > zero(T) || throw(ArgumentError("ionize_mcc!: ion species charge must be positive"))
    qi == -qe || throw(
        ArgumentError("ionize_mcc!: electron and ion species charges must be exactly opposite"),
    )
    _particle_sets_mightalias(electrons, ions) &&
        throw(ArgumentError("ionize_mcc!: electron and ion particle storage must not alias"))
    unx = _neutral_input("u_n[1]", u_n[1], T, _require_finite_real)
    uny = _neutral_input("u_n[2]", u_n[2], T, _require_finite_real)
    unz = _neutral_input("u_n[3]", u_n[3], T, _require_finite_real)
    Ne = _check_particle_storage_axes(electrons)
    _check_particle_storage_axes(ions)
    _require_finite_particle_velocities(electrons, "ionize_mcc!")
    (Ne == 0 || !_ionization_has_targets(frame, nσT) || iszero(dtT)) && return 0

    vthn = _neutral_thermal_speed(TnT, mnT)
    evx, evy, evz = electrons.v
    ex = electrons.x
    ew = electrons.weight
    ionization_speed = frame === nothing ? sqrt(T(2)) * sqrt(Eiz) / sqrt(me) : zero(T)

    born = Int[]                                   # incident electrons that ionized
    @inbounds for p = 1:Ne
        velocity = (evx[p], evy[p], evz[p])
        _ionization_select_target!(frame, velocity, me, Eiz, nσT, dtT, rng, p) || continue
        push!(born, p)
    end
    nb = length(born)
    nb == 0 && return 0
    if exact_depth !== nothing && nb == 1 && frame === nothing && nσT isa T
        p = only(born)
        exact_depth[] = _collision_new_depth(nσT, hypot(evx[p], evy[p], evz[p]), dtT)
    end

    # These fields are copied into newborns. Validate the complete selected batch
    # before reserving ids, cooling a primary, or appending either species.
    @inbounds for p in born
        wp = ew[p]
        (isfinite(wp) && wp >= zero(T)) || throw(
            ArgumentError(
                "ionize_mcc!: ionized electron $p weight must be finite and non-negative",
            ),
        )
        for d = 1:D
            isfinite(ex[d][p]) || throw(
                ArgumentError(
                    "ionize_mcc!: ionized electron $p position component $d must be finite",
                ),
            )
        end
    end

    # Both populations must support the complete birth batch before either changes.
    _validate_particle_growth(electrons, nb, "ionize_mcc!: electron destination")
    _validate_particle_growth(ions, nb, "ionize_mcc!: ion destination")
    _particle_sets_mightalias(electrons, ions, _particle_backing_mightalias) &&
        throw(ArgumentError("ionize_mcc!: electron and ion particle storage must not alias"))

    # Reserve both species' complete id ranges before cooling a primary or appending a
    # newborn. This keeps id exhaustion an exception-safe input error instead of leaving
    # cooled primaries, duplicate ids, or a wrapped monotonic counter.
    first_e, next_e = _reserve_ionization_ids(electrons.id, e_nextid, nb, "electron")
    first_i, next_i = _reserve_ionization_ids(ions.id, i_nextid, nb, "ion")
    shared_ids = e_nextid !== nothing && e_nextid === i_nextid
    if shared_ids
        first_e = max(first_e, first_i)
        next_e = _ionization_pairs_after(first_e, nb)
        first_i = first_e + one(UInt64)
    end
    stride = shared_ids ? UInt64(2) : one(UInt64)
    outcomes = _ionization_prepare_events(frame, impact_work, electrons, born, me, mi, Eiz, rng)

    # Build newborn secondary electrons + ions off-state (batched: one append each).
    new_e = ParticleSet{D,T}(nb; q = electrons.q, m = electrons.m)
    new_i = ParticleSet{D,T}(nb; q = ions.q, m = ions.m)
    @inbounds for (k, p) in enumerate(born)
        for d = 1:D
            new_e.x[d][k] = ex[d][p]               # born at the incident position
            new_i.x[d][k] = ex[d][p]
        end
        ev1, ev2, ev3, iv1, iv2, iv3 = if outcomes === nothing
            _ionization_birth_velocities(frame, k, (unx, uny, unz), vthn, rng)
        else
            row = outcomes[k]
            (row.secondary..., row.ion...)
        end
        (
            isfinite(ev1) &&
            isfinite(ev2) &&
            isfinite(ev3) &&
            isfinite(iv1) &&
            isfinite(iv2) &&
            isfinite(iv3)
        ) || throw(ArgumentError("ionize_mcc!: sampled newborn velocities must be finite"))
        new_e.v[1][k] = ev1
        new_e.v[2][k] = ev2
        new_e.v[3][k] = ev3
        new_i.v[1][k] = iv1
        new_i.v[2][k] = iv2
        new_i.v[3][k] = iv3
        new_e.weight[k] = ew[p]                    # inherit the incident macro-particle weight
        new_i.weight[k] = ew[p]
        offset = stride * UInt64(k - 1)
        new_e.id[k] = first_e + offset
        new_i.id[k] = first_i + offset
    end
    @inbounds for (k, p) in enumerate(born)
        velocity = (evx[p], evy[p], evz[p])
        target_frame = _ionization_event_frame(frame, k)
        cooled =
            outcomes === nothing ?
            _ionization_primary_after(target_frame, velocity, me, Eiz, ionization_speed) :
            outcomes[k].primary
        reference = _ionization_receipt_frame(receipt, frame, k, (unx, uny, unz))
        _record_ionization_cooling!(receipt, velocity, cooled, me, ew[p], reference)
        evx[p], evy[p], evz[p] = cooled
    end
    append_particles!(electrons, new_e)
    append_particles!(ions, new_i)
    e_nextid === nothing || (e_nextid[] = next_e)
    if !shared_ids && i_nextid !== nothing
        i_nextid[] = next_i
    end
    return nb
end

# These checks depend only on the particle storage. Keep their native code in
# the package image, so that a new process does not compile them again inside
# each collision or stepping method that calls them.
for T in (Float32, Float64)
    for D = 1:3
        host = ParticleSet{D,T,Vector{T},Vector{T},Vector{T},Vector{UInt64},Vector{UInt32}}
        precompile(_check_particle_storage_axes, (host,))
        precompile(_require_finite_particle_velocities, (host, String))
        precompile(_require_collision_outputs, (host, String))
    end
    precompile(_neutral_speed_from_ratio, (T, T))
end
