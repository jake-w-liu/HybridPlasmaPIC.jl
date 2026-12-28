# full_pic.jl — full electromagnetic PIC models, SEPARATE from the hybrid loop.
# `EMPIC1D` is the specialized 1D3V leapfrog/subcycling solver below; `EMPIC`
# is the dimension-parametric periodic 1D/2D/3D solver later in this file. Both
# use mobile kinetic electrons (q=−1, m=1). The positive species can be EITHER a
# uniform immobile ion background (+n0, the default) OR a second mobile kinetic
# ion species (q=+1, mass mi, default mi=1836·me). ε0=1, so the electron plasma
# frequency is ω_pe = √(n0) and ω_pe = 1 at n0 = 1. Speed of light c is a free
# parameter (default 5).
#
# Fields live on the collocated periodic Fourier grid; spatial derivatives are
# spectral (∂x ↔ ik with the Nyquist mode zeroed, supplied by FourierGrid{1}).
#
# Field components carried:
#   transverse EM  : Ey, Bz   with   ∂tEy = −c²∂xBz − Jy/ε0 ,  ∂tBz = −∂xEy
#   longitudinal   : Ex        with   ∂tEx = −Jx/ε0           (Ampère, ε0=1)
# (Bx, By, Ez are identically zero for a 1D problem with this polarization split
# and are never stored.)
#
# ---- Time levels (Yee-style leapfrog; E and B staggered by dt/2) -------------
#   particle position x : integer  n        (→ n+1)
#   particle velocity v : half     n−1/2    (→ n+1/2)
#   electric field  Ex,Ey : integer n       (→ n+1)
#   magnetic field  Bz    : half   n−1/2    (→ n+1/2)
# For changing timesteps, the half levels lie dt_previous/2 behind and dt/2
# ahead of the integer time. Velocity and B kicks span their sum, while position
# drifts, continuity, and the electric-field update use the new dt.
#
# A single field/electron substep advances all of these by one dt (the cycle is
# documented in _substep_em!):
#   1. B half-advance to n:  Bz^n = Bz^{n−1/2} − (dt/2) ∂xEy^n  (stored separately
#      as a time-centered B for the particle push; the canonical Bz stays at the
#      half level and is advanced a full dt below).
#   2. Gather (Ex^n,Ey^n,Bz^n) to particles; Boris push v^{n−1/2}→v^{n+1/2} and
#      drift x^n→x^{n+1}; record the midpoint x^{n+1/2}; wrap to the periodic box.
#   3. Charge-conserving longitudinal current Jx^{n+1/2} from ρ^n (x^n) and ρ^{n+1}
#      (x^{n+1}) via the exact spectral continuity solve  ik·Ĵx = −(ρ̂^{n+1}−ρ̂^n)/dt
#      (so ∂tρ + ∂xJx = 0 to roundoff). Transverse Jy^{n+1/2} = Σ q w v_y S at the
#      midpoint positions x^{n+1/2} (CIC). Both species contribute when mobile.
#   4. Bz: full leapfrog advance  Bz^{n+1/2} = Bz^{n−1/2} − dt ∂xEy^n.
#   5. Ey: Ey^{n+1} = Ey^n − dt(c²∂xBz^{n+1/2} + Jy^{n+1/2}).
#      Ex: Ex^{n+1} = Ex^n − dt·Jx^{n+1/2}.
#
# 2nd-order accuracy (verified 2026-07, deep-debug): the seeded initial state is physical (v^0 and
# Bz^0), but the leapfrog carries v and Bz at the HALF level, so the FIRST step primes both once
# (see the priming block in step_empic!): (a) velocity v^{-1/2} = v^0 − h·a^0 for BOTH species
# (h = dt_e/2 electrons, dt_ion/2 ions — electrons alone is not enough when ions are mobile), and
# (b) field Bz^{-1/2} = Bz^0 + (dt_e/2)∂xEy^0. Without either, the integer-level fields (Ex, Ey)
# are only 1st-order in dt; with both, cold-deterministic self-convergence gives rate → 2.0 for
# the longitudinal Langmuir Ex and the transverse Ey. (The stored Bz stays at the half level, so a
# diagnostic reading es.Bz as "Bz at the integer time" sees the inherent O(dt) Yee stagger — use
# the time-centered Bz from step 1 if an integer-level Bz is needed.)
#
# ---- Mobile ions -------------------------------------------------------------
# When `mobile=true`, a second kinetic species (the ions passed to init/step)
# is pushed alongside the electrons. Ions are heavy (mi≫me) so they respond
# slowly; both species deposit charge ρ = ρ_ion + ρ_electron = (q_i n_i + q_e n_e)
# and current J = J_ion + J_electron. The longitudinal Jx is still built from the
# TOTAL ρ snapshots via the exact continuity solve, so charge conservation holds
# for the combined system to roundoff.
#
# ---- Electron subcycling -----------------------------------------------------
# `n_sub` (default 1) splits each ion step `dt` into n_sub electron substeps of
# dt_e = dt/n_sub. The fields and electrons are advanced on the FAST substep
# (electrons resolve ω_pe and the EM CFL). The heavy ion VELOCITY is kicked once
# per ion step (over dt_ion = n_sub·dt_e) on the FIRST substep, but its POSITION
# is drifted dt_e on EVERY substep with the post-kick velocity, so the ion's
# charge/current is deposited at the time-consistent position on each substep.
# n_sub=1 reproduces the single-rate scheme exactly (and bit-for-bit reproduces
# the legacy immobile-ion run). This drift-splitting makes the mobile scheme
# 2nd-order in dt for ANY n_sub (verified 2026-07, deep-debug: cold self-
# convergence rate → 2.0 for n_sub=1..4, both light and heavy ions) while keeping
# exact Esirkepov charge conservation (per-substep residual ~1e-13). [Kicking on
# the middle substep with the whole-dt_ion drift lumped the ion current into one
# substep and left the others time-inconsistent → the earlier 1st-order behavior.]
#
# Tests: test/models/empic.jl compares a light wave with its exact discrete dispersion relation
# and one step of scattered particles with the discrete equations, with and without mobile ions.
# test/models/full_pic.jl checks the field equations with numbers of every size.

mutable struct _EMPICSpeciesSchedule{T}
    stride::Vector{Int}
    last_species_dt::Vector{T}
    new_species_dt::Vector{T}
    previous_species_dt::Vector{T}
end

struct _EMPICCollectionWork{D,T,P<:ParticleSet{D,T},S,R}
    neutrality::Symbol
    charge_rtol::T
    mobile::BitVector
    owners::Vector{P}
    staged::Vector{_ElectrostaticHostParticle{D,T}}
    midpoints::Vector{NTuple{D,Vector{T}}}
    stage::S
    initialized::Base.RefValue{Bool}
    schedule::R
end

"""
    EMPIC1D(g, Nparticles; n0=1.0, c=5.0, shape=CIC(), relativistic=false,
            mobile=false, mi=1836.0, n_sub=1)

State for a full electromagnetic 1D3V PIC on the periodic grid `g`
(`FourierGrid{1}`). Mobile electrons (charge `−1`, mass `1`) move on a positive
species that is, by default, a uniform immobile ion background of density `n0`
(background charge `+n0`); set `mobile=true` to instead push a second kinetic
ion species (charge `+1`, mass `mi`, default `mi=1836`) supplied to
[`init_empic!`](@ref)/[`step_empic!`](@ref). `ε0 = 1`, so `ω_pe = √n0`. `c` is
the speed of light; `shape` the deposition/gather kernel. Set
`relativistic=true` to use the relativistic Boris push (γ factor) for both
species. `n_sub` (≥1) is the electron subcycling factor: each ion step `dt` is
split into `n_sub` electron/field substeps of `dt/n_sub`.

Fields: `Ex, Ey, Bz` (length-`n` grid arrays), plus internal scratch. The
canonical `Bz` is held at the half time level `n−1/2`.
"""
mutable struct EMPIC1D{T,G,SH<:ShapeFunction,W<:Union{Nothing,_EMPICCollectionWork{1,T}}}
    g::G
    n0::T
    c::T
    shape::SH
    relativistic::Bool
    mobile::Bool           # true ⇒ ions are a second kinetic species
    mi::T                  # ion mass (electron mass = 1)
    n_sub::Int             # electron subcycling factor (≥1)
    # fields
    Ex::Vector{T}          # longitudinal E, integer level n
    Ey::Vector{T}          # transverse E,  integer level n
    Bz::Vector{T}          # transverse B,  half level n−1/2
    Bzc::Vector{T}         # time-centered Bz^n for the particle push (scratch)
    # currents at n+1/2 (TOTAL over species)
    Jx::Vector{T}
    Jy::Vector{T}
    # density snapshots (TOTAL charge density)
    rho_n::Vector{T}       # ρ^n   (charge density at x^n)
    rho_np1::Vector{T}     # ρ^{n+1}
    ne::Vector{T}          # per-species number-density scratch
    # real-space derivative scratch
    dEy::Vector{T}
    dBz::Vector{T}
    # electron gather buffers
    Exp::Vector{T}
    Eyp::Vector{T}
    Bzp::Vector{T}
    work::Vector{T}
    # ion gather / scratch buffers (sized lazily on first mobile step)
    Exi::Vector{T}
    Eyi::Vector{T}
    Bzi::Vector{T}
    worki::Vector{T}
    time::Base.RefValue{T}
    step::Base.RefValue{Int}
    last_dt::Base.RefValue{T}       # preceding full ion drift interval
    last_sub_dt::Base.RefValue{T}   # preceding electron/field drift interval
    transaction::Union{Nothing,_EMPICTransaction{1,T}}
    collection::W
end

function EMPIC1D(
    g::FourierGrid{1,T},
    Nparticles::Integer;
    n0 = 1.0,
    c = 5.0,
    shape::ShapeFunction = CIC(),
    relativistic::Bool = false,
    mobile::Bool = false,
    mi = 1836.0,
    n_sub::Integer = 1,
) where {T}
    n_sub >= 1 || throw(ArgumentError("n_sub must be ≥ 1"))
    Np = _particle_length(Nparticles)
    n0T = _require_finite_nonnegative_real("n0", n0, T)
    cT = _require_finite_positive_real("c", c, T)
    miT = _require_finite_positive_real("mi", mi, T)
    return _new_empic1d_state(g, Np, n0T, cT, shape, relativistic, mobile, miT, Int(n_sub), nothing)
end

function _new_empic1d_state(
    g::FourierGrid{1,T},
    Np,
    n0T,
    cT,
    shape,
    relativistic,
    mobile,
    miT,
    ns,
    collection::W,
) where {T,W<:Union{Nothing,_EMPICCollectionWork{1,T}}}
    n = g.n[1]
    z() = zeros(T, n)
    vz() = zeros(T, Np)
    EMPIC1D{T,typeof(g),typeof(shape),W}(
        g,
        n0T,
        cT,
        shape,
        relativistic,
        mobile,
        miT,
        ns,
        z(),       # Ex
        z(),       # Ey
        z(),       # Bz
        z(),       # Bzc
        z(),       # Jx
        z(),       # Jy
        z(),       # rho_n
        z(),       # rho_np1
        z(),       # ne
        z(),       # dEy
        z(),       # dBz
        vz(),      # Exp
        vz(),      # Eyp
        vz(),      # Bzp
        vz(),      # work
        T[],       # Exi  (sized lazily)
        T[],       # Eyi
        T[],       # Bzi
        T[],       # worki
        Ref(zero(T)),
        Ref(0),
        Ref(zero(T)),
        Ref(zero(T)),
        nothing,
        collection,
    )
end

# Ensure the ion gather buffers are sized to the ion particle count.
@inline function _ensure_ion_buffers!(es::EMPIC1D{T}, ni::Integer) where {T}
    if length(es.Exi) != ni
        resize!(es.Exi, ni)
        resize!(es.Eyi, ni)
        resize!(es.Bzi, ni)
        resize!(es.worki, ni)
    end
    return es
end

# Electron gather buffers (also reused as position scratch in _substep_em!) are sized to Np at
# construction; re-size to the current electron count each step so a growing electron population
# (e.g. ionize_mcc! secondaries) composes with the push, symmetric with the ion buffers above.
@inline function _ensure_electron_buffers!(es::EMPIC1D{T}, ne::Integer) where {T}
    if length(es.Exp) != ne
        resize!(es.Exp, ne)
        resize!(es.Eyp, ne)
        resize!(es.Bzp, ne)
        resize!(es.work, ne)
    end
    return es
end

@inline function _require_empic_electrons(e::ParticleSet{D,T}) where {D,T}
    q = _require_finite_real("electron charge q", e.q, T)
    m = _require_finite_real("electron mass m", e.m, T)
    q == -one(T) ||
        throw(ArgumentError("electromagnetic PIC requires electron ParticleSet with q = -1"))
    m == one(T) ||
        throw(ArgumentError("electromagnetic PIC requires electron ParticleSet with m = 1"))
    return nothing
end

@inline function _require_empic_ions(ions::ParticleSet{D,T}, mi::T) where {D,T}
    q = _require_finite_real("ion charge q", ions.q, T)
    m = _require_finite_real("ion mass m", ions.m, T)
    q == one(T) || throw(ArgumentError("electromagnetic PIC requires ion ParticleSet with q = 1"))
    m > zero(T) || throw(ArgumentError("electromagnetic PIC requires ion ParticleSet with m > 0"))
    # the dynamics use the ParticleSet's per-particle mass; require it to match the constructor
    # `mi` so a user following the docstring cannot silently get a different ion mass.
    m == mi || throw(
        ArgumentError(
            "ion ParticleSet mass m=$m must equal the EMPIC constructor mi=$mi (the ion mass)",
        ),
    )
    return nothing
end

# ---------------------------------------------------------------- charge density

# Range status must survive per-species normalization: even a correctly rounded
# density can lose a contribution that the total charge can represent.
function _empic_raw_charge_density!(
    rho::Array{T,D},
    ne::Array{T,D},
    es,
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}},
) where {D,T}
    mobile = es.mobile && ions !== nothing
    if mobile
        return _charge_density_sum!(rho, ne, (ions, e), es.g, es.shape)
    end
    # The electron population has unit negative charge. Use the same
    # cancellation and range treatment for a uniform positive background.
    return _charge_density_sum!(rho, ne, (e,), es.g, es.shape; background = es.n0)
end

function _empic_charge_shift_bounds(
    ::Type{T},
    shift::Rational{BigInt},
) where {T<:Union{Float32,Float64}}
    denominator(shift) > 0 || throw(ArgumentError("uniform shift must be finite"))
    rounded = _from_exact(T, shift)
    if isinf(rounded)
        return rounded > 0 ? (floatmax(T), rounded) : (rounded, -floatmax(T))
    end
    represented = _exact_rational(rounded)
    represented == shift && return (rounded, rounded)
    return represented < shift ? (rounded, nextfloat(rounded)) : (prevfloat(rounded), rounded)
end

# Monotonicity certifies a cell when both bracketing shifts round to the same
# result. Otherwise round the complete difference, including overflowing shifts.
function _empic_complete_charge_shift!(
    cells::AbstractArray{T},
    shift::Rational{BigInt},
) where {T<:Union{Float32,Float64}}
    lower, upper = _empic_charge_shift_bounds(T, shift)
    all(isfinite, cells) || throw(ArgumentError("uniform shift requires finite input cells"))
    for I in eachindex(cells)
        value = cells[I]
        lower_result, upper_result = value - upper, value - lower
        if isequal(lower_result, upper_result)
            cells[I] = lower_result
        else
            cells[I] = _from_exact(T, _exact_rational(value) - shift)
        end
    end
    return cells
end

# The target uses actual stored particle weights and the complete width product.
# After the uniform correction, the total error is exactly the sum of the final
# cell-rounding errors; a non-dyadic target need not be attained exactly.
function _empic_reconcile_charge!(rho, es, e, ions)
    volume = prod(_exact_rational.(es.g.dx))
    if es.mobile && ions !== nothing
        particles =
            _exact_rational(e.q) * _exact_float_sum(e.weight) +
            _exact_rational(ions.q) * _exact_float_sum(ions.weight)
        target = particles / volume
    else
        target = length(rho) * _exact_rational(es.n0) - _exact_float_sum(e.weight) / volume
    end
    shift = (_exact_float_sum(rho) - target) / length(rho)
    _empic_complete_charge_shift!(rho, shift)
    return rho
end

# Capture reconciles built-in partition shapes after the raw arithmetic succeeds.
# Custom stencils retain their represented coefficients and nonfinite data retain
# the raw propagation. Neither the density scratch nor particle storage is changed.
function _empic_charge_density!(
    rho::Array{T,D},
    ne::Array{T,D},
    es,
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}},
) where {D,T}
    state = _empic_raw_charge_density!(rho, ne, es, e, ions)
    if state.eligible && es.shape isa Union{NGP,CIC,TSC,PCS} && all(isfinite, rho)
        _empic_reconcile_charge!(rho, es, e, ions)
    end
    return rho
end

# Total charge density at current positions: ions plus electrons when mobile,
# or the uniform positive background minus electron number density otherwise.
function _charge_density!(
    rho::Vector{T},
    ne::Vector{T},
    es::EMPIC1D{T},
    e::ParticleSet{1,T},
    ions::Union{Nothing,ParticleSet{1,T}},
) where {T}
    return _empic_charge_density!(rho, ne, es, e, ions)
end

# ---------------------------------------------------------------- Esirkepov-exact
# 1-D charge-conserving longitudinal current. Continuity ∂tρ + ∂xJx = 0 in
# spectral form is  (ρ̂^{n+1}−ρ̂^n)/dt + ik_m Ĵx_m = 0, so
#   Ĵx_m = −(ρ̂^{n+1}−ρ̂^n)/(dt·ik_m)   for k_m ≠ 0.
# The k=0 mode of continuity is automatically satisfied (total charge conserved
# ⇒ ρ̂_0 constant), and is not constrained by it; the physical net current
# (k=0) is set from the directly deposited current mean (summed over species).
# Because the SAME ik as every other spectral operator is used (Nyquist zeroed),
# the discrete identity ∂tρ + ∂xJx = 0 holds to roundoff for every represented
# mode of the TOTAL charge density.
function _esirkepov_Jx!(
    es::EMPIC1D{T},
    e::ParticleSet{1,T},
    ions::Union{Nothing,ParticleSet{1,T}},
    dt::T,
) where {T}
    g = es.g
    n = g.n[1]
    cb = g.cbuf
    tb = g.tbuf
    # direct-deposit current mean (k=0 physical net current): Jx0 = Σ_species q Σ w v_x / L
    Jx0 = _combined_Jx0(es, e, ions)
    return _esirkepov_Jx!(es, g, n, cb, tb, Jx0, dt)
end

function _esirkepov_Jx!(es::EMPIC1D{T}, Jx0::T, dt::T, meter = nothing) where {T}
    g = es.g
    return _esirkepov_Jx!(es, g, g.n[1], g.cbuf, g.tbuf, Jx0, dt, meter)
end

function _empic1d_inverse_current_modes!(
    out::Vector{Complex{T}},
    source::Vector{Complex{T}},
    ik::Vector{Complex{T}},
    n::Int,
    dt::T,
) where {T}
    @inbounds for m = 1:n
        ikm = ik[m]
        out[m] = if ikm == 0
            zero(Complex{T})
        else
            _spectral_longitudinal_current(source[m], imag(ikm), dt)
        end
    end
    return out
end

function _esirkepov_Jx!(es::EMPIC1D{T}, g, n, cb, tb, Jx0::T, dt::T, meter = nothing) where {T}
    recover_range = _empic_extended_range(meter)
    bounds = _em_density_transform_bounds(T, n)
    forward_sensitive = recover_range && _em_density_transform_lost_range(Jx0, bounds)
    @inbounds for i = 1:n
        opening, following = es.rho_n[i], es.rho_np1[i]
        difference = following - opening
        cb[i] = Complex{T}(difference)
        forward_sensitive |=
            recover_range &&
            _em_density_difference_sensitive(opening, following, difference, bounds)
    end
    if forward_sensitive
        recovered = _empic1d_range_current(es.rho_n, es.rho_np1, g, Jx0, dt, meter)
        recovered === nothing || return copyto!(es.Jx, recovered)
    end
    _empic_fft_charge!(meter, 1)
    g.plan * cb
    _empic1d_inverse_current_modes!(tb, cb, g.ik[1], n, dt)
    if recover_range && !forward_sensitive
        @inbounds for i = 1:n
            iszero(g.ik[1][i]) && continue
            if _em_longitudinal_transform_sensitive(cb[i], tb[i], bounds)
                recovered = _empic1d_range_current(es.rho_n, es.rho_np1, g, Jx0, dt, meter)
                recovered === nothing || return copyto!(es.Jx, recovered)
                break
            end
        end
    end
    _empic_fft_charge!(meter, 1)
    g.iplan * tb
    @inbounds for i = 1:n
        es.Jx[i] = real(tb[i]) + Jx0          # add back the k=0 net current
    end
    return es.Jx
end

@inline function _species_Jx0_with_range(s::ParticleSet{1,T}, L::T) where {T}
    vx = s.v[1]
    w = s.weight
    acc = zero(T)
    finite = isfinite(s.q) && isfinite(L) && L > zero(T)
    lost = false
    @inbounds for p in eachindex(w)
        product = w[p] * vx[p]
        finite &= isfinite(w[p]) && isfinite(vx[p])
        lost |= _deposition_product_lost(w[p], vx[p], product)
        acc += product
        lost |= _deposition_range_lost(acc)
    end
    numerator = s.q * acc
    value = numerator / L
    lost |=
        _deposition_product_lost(s.q, acc, numerator) ||
        _deposition_range_lost(value) ||
        (iszero(value) && !iszero(numerator))
    if finite && lost
        value = _from_exact(T, _exact_species_Jx0(s, L))
    end
    return (; value, eligible = finite, lost)
end

function _exact_species_Jx0(s, L)
    exact = zero(Rational{BigInt})
    for p in eachindex(s.weight)
        exact += _exact_rational(s.weight[p]) * _exact_rational(s.v[1][p])
    end
    return exact * _exact_rational(s.q) / _exact_rational(L)
end

function _combined_Jx0(es::EMPIC1D{T}, e, ions) where {T}
    if T <: _IEEEFloat
        work = if es.mobile && ions !== nothing
            (staged = (e, ions), mobile = (true, true))
        else
            (staged = (e,), mobile = (true,))
        end
        return _empic_screened_Jx0(es, work)
    end
    electron = _species_Jx0_with_range(e, es.g.L[1])
    if es.mobile && ions !== nothing
        ion = _species_Jx0_with_range(ions, es.g.L[1])
        value = electron.value + ion.value
        if electron.eligible &&
           ion.eligible &&
           (electron.lost || ion.lost || _deposition_range_lost(value))
            value = _from_exact(
                T,
                _exact_species_Jx0(e, es.g.L[1]) + _exact_species_Jx0(ions, es.g.L[1]),
            )
        end
        return value
    end
    return electron.value
end

# The ordinary species passes restore their positions before this cold replay.
# Borrow each species' own midpoint buffer only while its exact stencil is read.
function _exact_midpoint_current(s, mid, g, shape, component)
    _swap_positions_with_midpoints!(s, mid)
    try
        return _exact_moment(s, (s.weight, s.v[component]), g, shape, s.q)
    finally
        _swap_positions_with_midpoints!(s, mid)
    end
end

function _combine_midpoint_current!(
    out::Array{T},
    es,
    e,
    ions,
    emid,
    imid,
    component,
    electron,
    ion,
) where {T}
    if electron.eligible &&
       ion.eligible &&
       (electron.lost || ion.lost || any(_deposition_range_lost, out))
        exact_e = _exact_midpoint_current(e, emid, es.g, es.shape, component)
        exact_i = _exact_midpoint_current(ions, imid, es.g, es.shape, component)
        for I in eachindex(out)
            out[I] = _from_exact(T, exact_e[I] + exact_i[I])
        end
    end
    return out
end

# Transverse current Jy^{n+1/2} = Σ_species q Σ w v_y S(x^{n+1/2}) (CIC). For each
# species the deposit must happen at its OWN midpoint positions; the caller parks
# the midpoint positions in the species' x array before calling and restores
# x^{n+1} afterwards. `accumulate` selects whether to zero Jy first.
function _add_transverse_Jy!(
    es::EMPIC1D{T},
    s::ParticleSet{1,T},
    work::Vector{T},
    scratch::Vector{T},
    accumulate::Bool,
) where {T}
    @inbounds @. work = s.weight * s.v[2]
    _validate_deposition_inputs(scratch, s, work, es.g)
    factors = (s.weight, s.v[2])
    state = _deposit_scalar_kernel!(scratch, s, factors, es.g, es.shape, Val(true))
    return _finish_moment!(
        es.Jy,
        scratch,
        s,
        factors,
        es.g,
        es.shape,
        s.q,
        state,
        Val(:prescale),
        accumulate,
    )
end

# Remove the Nyquist DFT mode of a real grid vector in place (no-op for odd n):
# f_i -= (-1)^(i-1) · (1/n) Σ_j (-1)^(j-1) f_j. The spectral ∂x zeroes the
# Nyquist multiplier, so ∂xBz has no Nyquist content and Ey's Nyquist mode would
# otherwise integrate the raw deposition noise of Jy with no restoring term —
# the same undamped random walk _esirkepov_Jx! excludes from the longitudinal
# channel, and the transverse twin of EMPIC's continuity correction, which
# zeroes every current component on the pure-Nyquist modes.
function _zero_nyquist_mode!(f::Vector{T}) where {T}
    n = length(f)
    iseven(n) || return f
    acc = zero(T)
    s = one(T)
    eligible = T <: Union{Float32,Float64}
    lost = false
    largest = zero(T)
    @inbounds for i = 1:n
        value = f[i]
        if T <: Union{Float32,Float64}
            eligible &= isfinite(value)
            largest = max(largest, abs(value))
        end
        acc += s * value
        lost |= _deposition_range_lost(acc)
        s = -s
    end
    total = acc
    acc /= n
    lost |= _deposition_range_lost(acc) || (iszero(acc) && !iszero(total))
    if eligible && n > 0 && (lost || largest > floatmax(T) - abs(acc))
        # Keep the original alternating sum and its divided mean complete until
        # each final cell is rounded. The two views are disjoint.
        odd = view(f, 1:2:n)
        even = view(f, 2:2:n)
        mean = (_exact_float_sum(odd) - _exact_float_sum(even)) / n
        _empic_complete_charge_shift!(odd, mean)
        _empic_complete_charge_shift!(even, -mean)
        return f
    end
    s = one(T)
    @inbounds for i = 1:n
        f[i] -= s * acc
        s = -s
    end
    return f
end

# ---------------------------------------------------------------- relativistic push

# Momentum part of the relativistic Boris push, u = γv → v⁺, in the historical
# operation order. Shared by the native push and its wide repair.
@inline function _boris_rel_momentum(
    ux::T,
    uy::T,
    uz::T,
    Ex::T,
    Ey::T,
    Ez::T,
    Bx::T,
    By::T,
    Bz::T,
    qm::T,
    dt::T,
    c2::T,
) where {T}
    h = qm * dt / 2
    hEx = h * Ex
    hEy = h * Ey
    hEz = h * Ez
    umx = ux + hEx
    umy = uy + hEy
    umz = uz + hEz
    γm = sqrt(one(T) + (umx * umx + umy * umy + umz * umz) / c2)
    tx = h * Bx / γm
    ty = h * By / γm
    tz = h * Bz / γm
    t2 = tx * tx + ty * ty + tz * tz
    f = 2 / (1 + t2)
    sx = f * tx
    sy = f * ty
    sz = f * tz
    upx = umx + (umy * tz - umz * ty)
    upy = umy + (umz * tx - umx * tz)
    upz = umz + (umx * ty - umy * tx)
    unx = umx + (upy * sz - upz * sy)
    uny = umy + (upz * sx - upx * sz)
    unz = umz + (upx * sy - upy * sx)
    ux2 = unx + hEx
    uy2 = uny + hEy
    uz2 = unz + hEz
    γf = sqrt(one(T) + (ux2 * ux2 + uy2 * uy2 + uz2 * uz2) / c2)
    out = (ux2 / γf, uy2 / γf, uz2 / γf)
    return out, (h, hEx, hEy, hEz, γm, tx, ty, tz, t2, f, γf)
end

# The nonrelativistic guard on momentum, plus c² normal and finite Lorentz
# factors: an overflowing |u|²/c² would make γ infinite and silently drop the
# rotation and the velocity. Underflow of |u|²/c² only moves γ within floatmin
# of one. S uses the momentum scale max(|γv|, |h E|); dividing by γf >= 1 does
# not amplify the absolute error.
@inline function _boris_rel_in_range(
    out::NTuple{3,T},
    parts,
    u,
    qm::T,
    dt::T,
    c2::T,
    gap_resolved::Bool,
) where {T}
    h, hEx, hEy, hEz, γm, tx, ty, tz, t2, f, γf = parts
    S = max(abs(u[1]), abs(u[2]), abs(u[3]), abs(hEx), abs(hEy), abs(hEz))
    tau = max(abs(tx), abs(ty), abs(tz))
    return gap_resolved &
           isfinite(c2) &
           (c2 >= floatmin(T)) &
           _kinematics_product_in_range(h, qm, dt) &
           isfinite(γm) &
           isfinite(t2) &
           (f >= floatmin(T)) &
           isfinite(γf) &
           isfinite(out[1]) &
           isfinite(out[2]) &
           isfinite(out[3]) &
           (iszero(S) | (S >= floatmin(T) * T(256) * (one(T) + tau)))
end

# Relativistic Boris push for a single particle (Birdsall & Langdon / Vay-free
# classic Boris): works in momentum u = γv. Returns updated (vx,vy,vz). c is the
# speed of light. Reduces to the non-relativistic boris_kick as c→∞. Ordinary
# inputs keep the native operation order. IEEE range/accuracy admission uses
# first-order errors; the double-double and extreme replays are separate tiers.
@inline function _boris_rel_parts(
    vx::T,
    vy::T,
    vz::T,
    Ex::T,
    Ey::T,
    Ez::T,
    Bx::T,
    By::T,
    Bz::T,
    qm::T,
    dt::T,
    c::T,
) where {T}
    c2 = c * c
    βx = vx / c
    βy = vy / c
    βz = vz / c
    β2 = βx * βx + βy * βy + βz * βz
    _subluminal_velocity_supported((vx, vy, vz), c, β2) || throw(
        ArgumentError(
            "_boris_rel: input velocity must be finite and satisfy the supported subluminal range",
        ),
    )
    ginit, gap_resolved = _conditioned_lorentz_factor((vx, vy, vz), c, β2)
    # to momentum u = γ v
    ux = ginit * vx
    uy = ginit * vy
    uz = ginit * vz
    out, parts = _boris_rel_momentum(ux, uy, uz, Ex, Ey, Ez, Bx, By, Bz, qm, dt, c2)
    return out, parts, (ux, uy, uz), c2, gap_resolved, ginit
end

@inline function _boris_rel(
    vx::T,
    vy::T,
    vz::T,
    Ex::T,
    Ey::T,
    Ez::T,
    Bx::T,
    By::T,
    Bz::T,
    factor,
    dt::T,
    c::T,
) where {T}
    qm = _boris_native_factor(factor)
    out, parts, u, c2, gap_resolved, ginit =
        _boris_rel_parts(vx, vy, vz, Ex, Ey, Ez, Bx, By, Bz, qm, dt, c)
    if T <: _RangeGuardedFloat
        if _euler_factor_in_range(factor, T) &&
           _boris_rel_in_range(out, parts, u, qm, dt, c2, gap_resolved) &&
           _boris_rel_first_order_accurate(
               ginit,
               (vx, vy, vz),
               (Ex, Ey, Ez),
               (Bx, By, Bz),
               factor,
               dt,
               c,
           ) &&
           _supported_relativistic_output(out, c)
            return out
        end
        out = _boris_rel_repair(out, vx, vy, vz, Ex, Ey, Ez, Bx, By, Bz, factor, dt, c)
    end
    return _publish_relativistic_velocity(
        out,
        c,
        "_boris_rel",
        (vx, vy, vz, Ex, Ey, Ez, Bx, By, Bz, _boris_factor_operands(factor)..., dt, c),
    )
end

# Try the bounded residual-certified DD owner before the inherited 256-bit
# replay. That replay forms the original Lorentz gap exactly, rejecting an
# exactly superluminal input even if its rounded gap appeared positive. It also
# retains original rational q/m; explicit scalar qm keeps its existing meaning.
# Extreme (|u|/c)² can exceed the next IEEE format, so unresolved cases use
# BigFloat. Fixed replay precision alone is not a general accuracy certificate.
@noinline function _boris_rel_repair(
    out::NTuple{3,T},
    vx::T,
    vy::T,
    vz::T,
    Ex::T,
    Ey::T,
    Ez::T,
    Bx::T,
    By::T,
    Bz::T,
    factor,
    dt::T,
    c::T,
) where {T}
    all(isfinite, (vx, vy, vz, Ex, Ey, Ez, Bx, By, Bz, _boris_factor_operands(factor)..., dt, c)) ||
        return out
    certified, accepted =
        _boris_rel_dd_attempt(out, (vx, vy, vz), (Ex, Ey, Ez), (Bx, By, Bz), factor, dt, c)
    accepted && return certified
    gap = _exact_lorentz_gap(vx, vy, vz, c)
    gap > 0 || throw(ArgumentError("_boris_rel: input velocity must be finite and satisfy |v| < c"))
    wide = _kinematics_bigfloat() do
        W = BigFloat
        ginit = inv(sqrt(W(gap)))
        fields = map(W, (Ex, Ey, Ez, Bx, By, Bz))
        u = (ginit * W(vx), ginit * W(vy), ginit * W(vz))
        coefficient =
            factor isa _BorisSpeciesFactors ? W(_boris_exact_factor(factor)) : W(factor)
        first(_boris_rel_momentum(u..., fields..., coefficient, W(dt), W(c)^2))
    end
    return map(x -> _kinematics_round(T, x), wide)
end

# Push one species' velocities (in place) given per-particle gathered fields.
# Ez,Bx,By ≡ 0 for the 1D polarization split.
@inline function _push_velocities!(
    es::EMPIC1D{T},
    s::ParticleSet{1,T},
    Exp::Vector{T},
    Eyp::Vector{T},
    Bzp::Vector{T},
    dt::T,
) where {T}
    factor = _validated_boris_factor(s)
    E, B = (Exp, Eyp, nothing), (nothing, nothing, Bzp)
    es.relativistic && return _empic_kicks!(s, E, B, factor, dt, es.c, Val(true), Val(true))
    z = zero(T)
    h = _boris_native_factor(factor) * dt / 2
    scales = _boris_batch_scales(s.v, (Exp, Eyp, z), (z, z, Bzp), h, eachindex(s.weight))
    certified = first(_boris_batch_admission(s, h, factor, dt, scales...))
    certified ? _empic_kicks!(s, E, B, factor, dt, es.c, Val(false), Val(false)) :
    _empic_kicks!(s, E, B, factor, dt, es.c, Val(false), Val(true))
    return s
end

# Field sample of an EMPIC kick: `nothing` marks a component that is identically
# zero in the 1D polarization split.
@inline _empic_sample(a::AbstractVector, p, ::Type{T}) where {T} = @inbounds a[p]
@inline _empic_sample(::Nothing, p, ::Type{T}) where {T} = zero(T)

# One species' kicks: `rel` selects the relativistic push, which is always
# guarded, and `guard` the guarded (true) or native (false) nonrelativistic one.
function _empic_kicks!(
    s::ParticleSet{D,T},
    E,
    B,
    factor,
    dt::T,
    c::T,
    ::Val{rel},
    guard::Val,
) where {D,T,rel}
    vx, vy, vz = s.v
    @inbounds for p in eachindex(s.weight)
        ex, ey, ez = _empic_sample(E[1], p, T), _empic_sample(E[2], p, T), _empic_sample(E[3], p, T)
        bx, by, bz = _empic_sample(B[1], p, T), _empic_sample(B[2], p, T), _empic_sample(B[3], p, T)
        nx, ny, nz = if rel
            _boris_rel(vx[p], vy[p], vz[p], ex, ey, ez, bx, by, bz, factor, dt, c)
        else
            _kick_eval(guard, vx[p], vy[p], vz[p], ex, ey, ez, bx, by, bz, factor, dt)
        end
        vx[p] = nx
        vy[p] = ny
        vz[p] = nz
    end
    return s
end

# Drift one species x^n → x^{n+1}; record the wrapped midpoint x^{n+1/2} into
# `mid`. Caller wraps x afterwards with apply_periodic!. Coordinates follow the
# normwise range contract of _particle_coordinate.
@inline function _drift_record_mid!(s::ParticleSet{1,T}, mid::Vector{T}, dt::T, L::T) where {T}
    indices = eachindex(s.x[1])
    xmax = _coordinate_batch_max(s.x, T)
    vmax = _coordinate_batch_max((s.v[1],), T)
    if _coordinate_batch_certified(s, xmax, dt, vmax)
        _drift_record_mid_loop!(s.x[1], s.v[1], mid, dt, L, Val(false))
    else
        _drift_record_mid_loop!(s.x[1], s.v[1], mid, dt, L, Val(true))
    end
    return s
end

@inline function _drift_record_mid_loop!(xx, vx, mid, dt, L, guard::Val)
    @inbounds for p in eachindex(xx)
        xmid = _coordinate_eval(guard, xx[p], vx[p], dt / 2)
        xx[p] = _coordinate_eval(guard, xx[p], vx[p], dt)
        mid[p] = mod(xmid, L)
    end
    return xx
end

# ---------------------------------------------------------------- init

"""
    init_empic!(es, electrons[, ions])

Initialize the run: deposit ρ^n from the loaded species and solve the initial
longitudinal field Ex from Poisson (−∂²φ = ρ/ε0, E = −∂φ; spectrally
Êx_m = −iρ̂_m/(ε0 k_m), Êx_0 = 0). The transverse fields Ey, Bz keep whatever
seed the caller has placed in `es.Ey`, `es.Bz`. Pass `ions` (a second
`ParticleSet{1}` with `q=+1`) when `es.mobile`; omit it for the immobile-ion
background. Call once after loading.
"""
function init_empic!(
    es::EMPIC1D{T},
    e::ParticleSet{1,T},
    ions::Union{Nothing,ParticleSet{1,T}} = nothing,
) where {T}
    _require_scalar_empic(es)
    _require_empic_electrons(e)
    if es.mobile
        ions === nothing &&
            throw(ArgumentError("mobile=true requires an ion ParticleSet in init_empic!"))
        _require_empic_ions(ions, es.mi)
    end
    if es.relativistic
        _require_subluminal_velocities(e, es.c, "init_empic!")
        es.mobile && _require_subluminal_velocities(ions, es.c, "init_empic! ion species")
    end
    _ensure_electron_buffers!(es, nparticles(e))
    es.mobile && _ensure_ion_buffers!(es, nparticles(ions))
    _charge_density!(es.rho_n, es.ne, es, e, ions)
    _empic1d_gauss!(es)
    es.time[] = zero(T)                 # (re)start at t=0; step==0 triggers leapfrog priming
    es.step[] = 0
    es.last_dt[] = zero(T)
    es.last_sub_dt[] = zero(T)
    return es
end

function _empic1d_gauss!(es::EMPIC1D, meter = nothing; null_modes = nothing)
    _em_1d_poisson!(es.Ex, es.rho_n, es.g, meter; null_modes)
    return nothing
end

# With `negate` the source is a density of electrons, whose charge has the other sign.
function _em_1d_poisson!(
    out,
    source,
    g::FourierGrid{1,T},
    meter = nothing;
    negate = false,
    null_modes = nothing,
) where {T}
    n, cb = only(g.n), g.cbuf
    bounds = _em_density_transform_bounds(T, n)
    recover_range = _empic_extended_range(meter)
    sensitive = if negate
        _em_poisson_background_input!(cb, source, bounds)
    elseif recover_range
        _em_projection_input!(cb, source, bounds)
    else
        cb .= source
        false
    end
    if sensitive
        recovered = _em_range_poisson(source, g, meter; negate, null_modes)
        recovered === nothing || return copyto!(out, only(recovered))
    end
    _empic_fft_charge!(meter, 1)
    g.plan * cb
    k = only(g.kvec)
    inverse_sensitive = false
    @inbounds for m = 1:n
        km = k[m]
        if iszero(km)
            cb[m] = zero(Complex{T})
        else
            mode = cb[m]
            field = (-im * mode) / km
            inverse_sensitive |=
                recover_range && _em_longitudinal_transform_sensitive(mode, field, bounds)
            cb[m] = field
        end
    end
    if inverse_sensitive && !sensitive
        recovered = _em_range_poisson(source, g, meter; negate, null_modes)
        recovered === nothing || return copyto!(out, only(recovered))
    end
    _empic_fft_charge!(meter, 1)
    g.iplan * cb
    @inbounds for i = 1:n
        value = real(cb[i])
        out[i] = if null_modes === nothing || !isfinite(value)
            value
        else
            _from_exact(T, _exact_rational(value) + null_modes[mod1(i, length(null_modes))])
        end
    end
    return out
end

# ---------------------------------------------------------------- substep

# Keep the ordinary Maxwell operation order, but detect intermediate range loss
# before accepting its result. A subnormal product can lose bits which a later
# large factor restores to a normal, representable electric-field update.
@inline function _em_increment_lost_range(forcing::T, increment::T, candidate::T) where {T}
    return !isfinite(forcing) ||
           !isfinite(increment) ||
           (!iszero(forcing) && abs(increment) < floatmin(T)) ||
           !isfinite(candidate)
end

@inline function _em_update_lost_range(
    c2::T,
    derivative::T,
    magnetic::T,
    forcing::T,
    increment::T,
    candidate::T,
) where {T}
    smallest_normal = floatmin(T)
    return !isfinite(c2) ||
           c2 < smallest_normal ||
           !isfinite(magnetic) ||
           (!iszero(derivative) && abs(magnetic) < smallest_normal) ||
           _em_increment_lost_range(forcing, increment, candidate)
end

_empic_fft_charge!(::Nothing, count::Int) = nothing
_empic_extended_range(::Nothing) = true
_empic_stable_projection(::Nothing) = true
_empic_integer_range(::Nothing) = true
_empic_continuity_observe!(::Nothing, absolute, scale) = nothing

function _em_exact_update_coefficients(c, dt)
    exact_dt = _exact_rational(dt)
    exact_c = _exact_rational(c)
    return exact_dt, exact_dt * exact_c * exact_c
end

function _em_exact_electric_update(
    E::T,
    curlB::Union{T,Rational{BigInt}},
    J::T,
    coefficients,
) where {T}
    return _from_exact(T, _em_electric_value(E, curlB, J, coefficients))
end

function _em_electric_value(E, curlB, J, coefficients)
    exact_dt, exact_dtc2 = coefficients
    return _exact_rational(E) + exact_dtc2 * _exact_rational(curlB) - exact_dt * _exact_rational(J)
end

# The public spectral operators retain their input validation and ordinary FFT
# arithmetic. Only a range-sensitive result is recomputed as separately scaled
# scalar derivatives. These are still FFTW-precision derivatives, not exact DFTs.
function _em_field_exponents(field::AbstractArray{T}) where {T}
    smallest, largest = T(Inf), zero(T)
    @inbounds @simd for i in eachindex(field)
        magnitude = abs(field[i])
        largest = max(largest, magnitude)
        smallest = min(smallest, ifelse(iszero(magnitude), T(Inf), magnitude))
    end
    isfinite(largest) || throw(ArgumentError("spectral operator input values must be finite"))
    iszero(largest) && return typemax(Int), typemin(Int)
    return frexp(smallest)[2], frexp(largest)[2]
end

@inline function _em_scale_bounds(::Type{T}, lo, hi, klo, khi, n) where {T}
    (lo == typemax(Int) || klo == typemax(Int)) && return 0, 0, false
    emin = frexp(floatmin(T))[2]
    emax = frexp(floatmax(T))[2]
    ceil_log_n = 8sizeof(Int) - leading_zeros(n - 1)
    # Match the canonical operator's 8N multiplier headroom with two additional
    # binary places, and keep both the input and its smallest k product normal.
    lower = hi + max(0, khi) - (emax - ceil_log_n - 5)
    upper = lo + min(0, klo) - (emin + 2)
    return lower, upper, !(lower <= 0 <= upper)
end

function _em_power_of_two(shift::Int)
    return shift >= 0 ? (BigInt(1) << shift) // BigInt(1) : BigInt(1) // (BigInt(1) << -shift)
end

function _em_dyadic_bit_range(value::Rational{BigInt})
    iszero(value) && return nothing
    n, d = abs(numerator(value)), denominator(value)
    ispow2(d) || throw(ArgumentError("normalized EM transform requires dyadic inputs"))
    shift = ndigits(d; base = 2) - 1
    return trailing_zeros(n) - shift, ndigits(n; base = 2) - 1 - shift
end

@inline function _em_dyadic_band_width(::Type{T}, n::Int) where {T}
    ceil_log_n = 8sizeof(Int) - leading_zeros(n - 1)
    # Reserve integer-sum headroom as well as overflow headroom. When the grid
    # exceeds the mantissa's integer capacity even a one-bit band can round.
    return max(1, precision(T) - ceil_log_n - 2)
end

# Exact signed digits preserve low bits such as those in floatmax(T)-tiny.
# FFTW still rounds each transform; this is range protection, not an exact DFT.
# Stream the occupied bands instead of retaining one array for every exponent.
function _em_dyadic_transform(
    values::Array{Complex{Rational{BigInt}},D},
    g::FourierGrid{D,T},
    inverse::Bool = false,
    meter = nothing,
) where {D,T}
    width = _em_dyadic_band_width(T, length(values))
    lowest, highest = typemax(Int), typemin(Int)
    for value in values, component in (real(value), imag(value))
        bits = _em_dyadic_bit_range(component)
        bits === nothing && continue
        lowest = min(lowest, bits[1])
        highest = max(highest, bits[2])
    end
    result = fill(zero(Complex{Rational{BigInt}}), size(values))
    lowest == typemax(Int) && return result
    work = similar(g.cbuf)
    mask = (BigInt(1) << width) - 1
    # The finite input/product bit ranges bound this loop and the integer
    # widths. Empty bands consume no FFT and no additional retained array.
    for band = fld(lowest, width):fld(highest, width)
        occupied = false
        @inbounds for I in eachindex(values)
            digits = map((real(values[I]), imag(values[I]))) do component
                iszero(component) && return zero(T)
                # A left shift by the full band width makes every masked bit
                # zero. Skip expanding a BigInt for those lower bands.
                offset = trailing_zeros(denominator(component)) + band * width
                normalized = if offset <= -width
                    zero(T)
                else
                    digit = (abs(numerator(component)) >> offset) & mask
                    ldexp(T(digit), -width)
                end
                signbit(component) ? -normalized : normalized
            end
            work[I] = complex(digits...)
            occupied |= !iszero(work[I])
        end
        occupied || continue
        scale = _em_power_of_two(band * width + width)
        _empic_fft_charge!(meter, 1)
        inverse ? (g.iplan * work) : (g.plan * work)
        @inbounds for I in eachindex(work)
            coefficient = _spectral_exact_complex(work[I])::Complex{Rational{BigInt}}
            result[I] += scale * coefficient
        end
    end
    return result
end

@inline function _em_density_transform_bounds(::Type{T}, n::Int) where {T}
    ceil_log_n = 8sizeof(Int) - leading_zeros(n - 1)
    # Leave headroom for forward coefficients and the unnormalized inverse
    # butterfly sums, before the inverse plan applies its factor 1/N.
    headroom = 2ceil_log_n + 5
    return ldexp(floatmin(T), headroom), ldexp(floatmax(T), -headroom)
end

@inline function _em_density_transform_lost_range(value, bounds)
    magnitude = abs(value)
    return !isfinite(value) || (!iszero(value) && !(bounds[1] <= magnitude <= bounds[2]))
end

function _em_continuity_scaled(
    g::FourierGrid{D,T},
    rho_n,
    rho_np1,
    J,
    dt::T,
    meter = nothing,
) where {D,T}
    delta = map(rho_np1, rho_n) do following, preceding
        complex(_exact_rational(following) - _exact_rational(preceding), zero(Rational{BigInt}))
    end
    if _em_wide_grid(g, meter)
        return _em_wide_continuity(g, delta, J, dt, meter)
    end
    density_hat = _em_dyadic_transform(delta, g, false, meter)
    current_hat = [
        _em_dyadic_transform(map(value -> complex(_exact_rational(value)), field), g, false, meter) for field in Iterators.take(J, D)
    ]
    residual_hat = similar(density_hat)
    exact_dt = _exact_rational(dt)
    dc = first(CartesianIndices(density_hat))
    @inbounds for I in CartesianIndices(density_hat)
        k = _spectral_wavevector(g, I)
        I != dc && _spectral_mode_is_null(k) && (density_hat[I] = zero(eltype(density_hat)))
        divergence = zero(eltype(density_hat))
        for d = 1:D
            divergence += im * _exact_rational(k[d]) * current_hat[d][I]
        end
        residual_hat[I] = density_hat[I] + exact_dt * divergence
    end
    density = _em_dyadic_transform(density_hat, g, true, meter)
    residual = _em_dyadic_transform(residual_hat, g, true, meter)
    rmax, scale = zero(Rational{BigInt}), zero(Rational{BigInt})
    @inbounds for I in eachindex(density)
        rmax = max(rmax, abs(real(residual[I])))
        scale = max(scale, abs(real(density[I])))
    end
    _empic_continuity_observe!(meter, rmax, scale)
    return _from_exact(T, rmax / (iszero(scale) ? one(scale) : scale))
end

@inline function _em_continuity_finish(
    g::FourierGrid{D,T},
    rho_n,
    rho_np1,
    J,
    dt::T,
    density,
    divergence,
    lost::Bool,
    meter = nothing,
) where {D,T}
    rmax, scale = zero(T), zero(T)
    @inbounds for I in eachindex(density)
        delta = real(density[I])
        increment = dt * divergence[I]
        residual = delta + increment
        lost |= _spectral_product_lost_range(dt, divergence[I], increment) || !isfinite(residual)
        rmax = max(rmax, abs(residual))
        scale = max(scale, abs(delta))
    end
    if !lost
        # Canonical divergence uses a common FFT scale across components.
        # Include every field/axis pair when checking that shared scaling.
        wave_exponents = map(_em_field_exponents, g.kvec)
        for field in Iterators.take(J, D)
            field_exponents = _em_field_exponents(field)
            for wave_exponent in wave_exponents
                lost |=
                    _em_scale_bounds(T, field_exponents..., wave_exponent..., length(density))[3]
            end
        end
    end
    if lost && isfinite(dt) && all(isfinite, rho_n) && all(isfinite, rho_np1)
        return _em_continuity_scaled(g, rho_n, rho_np1, J, dt, meter)
    end
    _empic_continuity_observe!(meter, rmax, scale)
    return rmax / (scale > 0 ? scale : one(T))
end

function _em_normalized_derivative_parts(
    field::Array{T,D},
    g,
    axis,
    exponents,
    kexponents,
    meter = nothing,
) where {T,D}
    parts = Tuple{Array{T,D},Rational{BigInt}}[]
    lo, hi = exponents
    klo, khi = kexponents
    (lo == typemax(Int) || klo == typemax(Int)) && return parts
    lower, upper, needed = _em_scale_bounds(T, lo, hi, klo, khi, length(field))
    if !needed
        part = similar(field)
        _empic_fft_charge!(meter, 2)
        deriv!(part, field, g, axis)
        push!(parts, (part, BigInt(1) // BigInt(1)))
        return parts
    end

    base_lower, base_upper, _ = _em_scale_bounds(T, 0, 0, klo, khi, length(field))
    width = base_upper - base_lower
    width >= 0 || throw(ArgumentError("spectral multiplier range leaves no normal input band"))
    work = similar(field)
    band_hi = hi
    # Each nonzero datum belongs to exactly one disjoint band. At most
    # cld(hi - lo + 1, width + 1) arrays survive this loop; hi - lo is bounded
    # by the hardware exponent range. Empty bands allocate no output array.
    while band_hi >= lo
        band_lo = max(lo, band_hi - width)
        lower, upper, _ = _em_scale_bounds(T, band_lo, band_hi, klo, khi, length(field))
        shift = clamp(band_hi + fld(khi, 2), lower, upper)
        nonzero = false
        @inbounds for i in eachindex(field)
            value = field[i]
            exponent = iszero(value) ? typemin(Int) : frexp(abs(value))[2]
            selected = band_lo <= exponent <= band_hi
            work[i] = selected ? ldexp(value, -shift) : zero(T)
            nonzero |= selected
        end
        if nonzero
            part = similar(field)
            _empic_fft_charge!(meter, 2)
            deriv!(part, work, g, axis)
            push!(parts, (part, _em_power_of_two(shift)))
        end
        band_hi = band_lo - 1
    end
    return parts
end

function _em_derivative_parts!(out, field, g, axis, meter = nothing)
    _empic_fft_charge!(meter, 2)
    deriv!(out, field, g, axis)
    exponents = _em_field_exponents(field)
    kexponents = _em_field_exponents(g.kvec[axis])
    _em_scale_bounds(eltype(field), exponents..., kexponents..., length(field))[3] || return nothing
    return _em_normalized_derivative_parts(field, g, axis, exponents, kexponents, meter)
end

function _em_curl_parts!(out, fields, g::FourierGrid{D,T}, meter = nothing) where {D,T}
    _empic_fft_charge!(meter, D == 1 ? 4 : 6)
    curl!(out, fields, g)
    # Every component contributes to the canonical curl's common FFT scale,
    # including longitudinal components and diagonal field/axis pairs.
    exponents = map(_em_field_exponents, fields)
    kexponents = map(_em_field_exponents, g.kvec)
    needed = false
    for c = 1:3, axis = 1:D
        needed |= _em_scale_bounds(T, exponents[c]..., kexponents[axis]..., length(fields[c]))[3]
    end
    needed || return nothing
    # Keep all three curl slots addressable. Missing spatial axes never
    # contribute a derivative or consume an FFT charge.
    axes = (kexponents..., ntuple(_ -> nothing, Val(3 - D))...)
    return ntuple(Val(3)) do c
        plus, minus = mod1(c + 1, 3), mod1(c + 2, 3)
        kplus, kminus = axes[plus], axes[minus]
        parts = Tuple{Array{T,D},Rational{BigInt}}[]
        if kplus !== nothing
            append!(
                parts,
                _em_normalized_derivative_parts(
                    fields[minus],
                    g,
                    plus,
                    exponents[minus],
                    kplus,
                    meter,
                ),
            )
        end
        if kminus !== nothing
            negative = _em_normalized_derivative_parts(
                fields[plus],
                g,
                minus,
                exponents[plus],
                kminus,
                meter,
            )
            for (part, scale) in negative
                push!(parts, (part, -scale))
            end
        end
        parts
    end
end

function _em_exact_derivative(parts, i)
    result = BigInt(0) // BigInt(1)
    for (part, scale) in parts
        result += scale * _exact_rational(part[i])
    end
    return result
end

# One complete magnetic scalar row, shared by staggered and full-time callers.
function _em_exact_magnetic_row(
    value::T,
    exact_increment::Rational{BigInt},
    backward::Bool = false,
) where {T}
    return _from_exact(T, _em_magnetic_value(value, exact_increment, backward))
end

function _em_magnetic_value(value, increment, backward)
    return backward ? _exact_rational(value) + increment : _exact_rational(value) - increment
end

# Weighted derivatives retain their actual native parts and original Q scales.
# The packet owns each part once; these temporary recipes borrow those operands.
function _empic_weighted_derivative(stages, weights, role, component)
    length(stages) == length(weights) &&
        !isempty(stages) &&
        all(w -> w isa Rational{BigInt} && denominator(w) > 0 && w >= 0, weights) &&
        sum(weights) == 1 ||
        throw(ArgumentError("full-time Maxwell derivative weights are invalid"))
    return [
        (array, weight * scale) for (stage, weight) in zip(stages, weights) for
        (array, scale) in getproperty(stage, role)[component]
    ]
end
function _empic_full_time_field_update!(
    out,
    origin::NamedTuple,
    stages::Tuple,
    weights::Tuple,
    h::T,
) where {T}
    coefficients = _em_exact_update_coefficients(out.c, h)
    H = first(coefficients)
    E = out isa EMPIC ? out.E : (out.Ex, out.Ey)
    B = out isa EMPIC ? out.B : (out.Bz,)
    # Dispatch the source inventory on the model so the coupled union split
    # never reads the other model's field names.
    oldE = _empic_event_field_E(out, origin)
    oldB = _empic_event_field_B(out, origin)
    J = out isa EMPIC ? out.J : (out.Jx, out.Jy)
    # Keep the represented minus ideal value at the rounding site. Reconstructing it
    # later would evaluate every weighted curl a second time. A nonfinite output
    # rejects the trial in the caller, before any partial receipt can escape.
    etaB = map(b -> similar(b, Rational{BigInt}), B)
    etaE = map(e -> similar(e, Rational{BigInt}), E)
    for c in eachindex(B)
        parts = _empic_weighted_derivative(stages, weights, :electric, c)
        for i in eachindex(B[c])
            ideal = _em_magnetic_value(oldB[c][i], H * _em_exact_derivative(parts, i), false)
            B[c][i] = _from_exact(T, ideal)
            isfinite(B[c][i]) || return nothing
            etaB[c][i] = _exact_rational(B[c][i]) - ideal
        end
    end
    for c in eachindex(E)
        parts = _empic_weighted_derivative(stages, weights, :magnetic, c)
        for i in eachindex(E[c])
            curl = _em_exact_derivative(parts, i)
            ideal = _em_electric_value(oldE[c][i], curl, J[c][i], coefficients)
            E[c][i] = _from_exact(T, ideal)
            isfinite(E[c][i]) || return nothing
            etaE[c][i] = _exact_rational(E[c][i]) - ideal
        end
    end
    return (electric = etaE, magnetic = etaB)
end

function _em_magnetic_update!(
    out,
    old,
    derivative,
    parts,
    preceding::T,
    following::T,
    backward::Bool = false,
) where {T}
    before, after = preceding / 2, following / 2
    interval = before + after
    half_lost_range =
        (!iszero(preceding) && abs(before) < floatmin(T)) ||
        (!iszero(following) && abs(after) < floatmin(T))
    exact_interval = nothing
    @inbounds for i in eachindex(out)
        value, slope = old[i], derivative[i]
        increment = interval * slope
        candidate = backward ? value + increment : value - increment
        if (
               parts !== nothing ||
               half_lost_range ||
               _em_increment_lost_range(slope, increment, candidate)
           ) &&
           isfinite(value) &&
           (parts !== nothing || isfinite(slope))
            if exact_interval === nothing
                exact_interval = (_exact_rational(preceding) + _exact_rational(following)) / 2
            end
            exact_slope =
                parts === nothing ? _exact_rational(slope) : _em_exact_derivative(parts, i)
            exact_increment = exact_interval * exact_slope
            candidate = _em_exact_magnetic_row(value, exact_increment, backward)
        end
        out[i] = candidate
    end
    return out
end

# One field+electron substep of size dt. Pushes the electrons `e` always; pushes
# the ions `ions` only on the first substep of the full step (heavy ions are pushed
# once per full ion step). When mobile, the ions
# always contribute their charge (rho snapshots) and current to the field solve.
function _substep_em!(
    es::EMPIC1D{T},
    e::ParticleSet{1,T},
    ions::Union{Nothing,ParticleSet{1,T}},
    dt::T,
    first_substep::Bool,
    dt_previous::T,
    dt_ion_push::T,
) where {T}
    g = es.g
    n = g.n[1]
    L = g.L[1]
    c2 = es.c * es.c
    z = zero(T)
    kick_dt = dt_previous / 2 + dt / 2

    # snapshot ρ^n (from x^n) for the charge-conserving current
    _opening_charge_density!(es, e, ions, first_substep)

    # (1) center B using the preceding substep's half interval, which is where
    # the stored field lies relative to the current integer time.
    electric_parts = _empic1d_center_magnetic!(es, g, dt_previous, z)

    # (2) gather fields at time n and push electrons
    gather_scalar!(es.Exp, es.Ex, e, g, es.shape)
    gather_scalar!(es.Eyp, es.Ey, e, g, es.shape)
    gather_scalar!(es.Bzp, es.Bzc, e, g, es.shape)
    _push_velocities!(es, e, es.Exp, es.Eyp, es.Bzp, kick_dt)
    _drift_record_mid!(e, es.work, dt, L)
    apply_periodic!(e, (z,), (L,))

    # The ion kick spans its preceding and next half levels, once on the first
    # substep; each electron substep below drifts with that new ion velocity.
    if es.mobile && ions !== nothing && first_substep
        gather_scalar!(es.Exi, es.Ex, ions, g, es.shape)
        gather_scalar!(es.Eyi, es.Ey, ions, g, es.shape)
        gather_scalar!(es.Bzi, es.Bzc, ions, g, es.shape)
        _push_velocities!(es, ions, es.Exi, es.Eyi, es.Bzi, dt_ion_push)
    end
    # ion POSITION drift: EVERY substep by dt (with the current ion velocity), so the ion charge and
    # current deposited on each substep sit at the time-consistent position. Drifting the whole
    # dt_ion at once on the straddling substep lumped the ion current into one substep → 1st-order;
    # splitting it makes the n_sub≥2 mobile scheme 2nd-order (n_sub=1 is unchanged: dt = dt_ion).
    if es.mobile && ions !== nothing
        _drift_record_mid!(ions, es.worki, dt, L)
        apply_periodic!(ions, (z,), (L,))
    end

    # (3) currents at n+1/2
    #   transverse Jy from midpoint positions: swap x^{n+1} ↔ x^{n+1/2} per species
    _deposit_Jy_at_midpoints!(es, e, ions)
    #   longitudinal Jx from total ρ^n, ρ^{n+1} (charge-conserving)
    _charge_density!(es.rho_np1, es.ne, es, e, ions)
    _esirkepov_Jx!(es, e, ions, dt)

    _empic1d_update_fields!(es, g, n, c2, electric_parts, dt_previous, dt)

    return es
end

function _empic1d_center_magnetic!(es::EMPIC1D{T}, g, dt_previous, z) where {T}
    electric_parts = _em_derivative_parts!(es.dEy, es.Ey, g, 1)
    _em_magnetic_update!(es.Bzc, es.Bz, es.dEy, electric_parts, dt_previous, z)
    return electric_parts
end

function _empic1d_update_fields!(
    es::EMPIC1D{T},
    g,
    n,
    c2,
    electric_parts,
    dt_previous,
    dt,
) where {T}
    # (4) Advance B between its preceding and next half levels.
    _em_magnetic_update!(es.Bz, es.Bz, es.dEy, electric_parts, dt_previous, dt)

    # (5) E advance:
    #   Ey^{n+1} = Ey^n − dt(c²∂xBz^{n+1/2} + Jy)
    magnetic_parts = _em_derivative_parts!(es.dBz, es.Bz, g, 1)
    exact_coefficients = nothing
    @inbounds for i = 1:n
        old_E, derivative, current = es.Ey[i], es.dBz[i], es.Jy[i]
        magnetic = c2 * derivative
        forcing = magnetic + current
        increment = dt * forcing
        candidate = old_E - increment
        if (
               magnetic_parts !== nothing ||
               _em_update_lost_range(c2, derivative, magnetic, forcing, increment, candidate)
           ) &&
           isfinite(old_E) &&
           (magnetic_parts !== nothing || isfinite(derivative)) &&
           isfinite(current)
            if exact_coefficients === nothing
                exact_coefficients = _em_exact_update_coefficients(es.c, dt)
            end
            exact_derivative =
                magnetic_parts === nothing ? _exact_rational(derivative) :
                _em_exact_derivative(magnetic_parts, i)
            candidate =
                _em_exact_electric_update(old_E, -exact_derivative, current, exact_coefficients)
        end
        es.Ey[i] = candidate
    end
    #   Ex^{n+1} = Ex^n − dt·Jx
    @inbounds for i = 1:n
        old_E, current = es.Ex[i], es.Jx[i]
        increment = dt * current
        candidate = old_E - increment
        if _em_increment_lost_range(current, increment, candidate) &&
           isfinite(old_E) &&
           isfinite(current)
            if exact_coefficients === nothing
                exact_coefficients = _em_exact_update_coefficients(es.c, dt)
            end
            candidate = _em_exact_electric_update(old_E, zero(T), current, exact_coefficients)
        end
        es.Ex[i] = candidate
    end

    return es
end

# The scalar interface needs the same cancellation checks as a collection.
# Borrow the drift buffers to deposit at the stored midpoints. User-defined
# stencils retain the general scalar deposition below.
function _empic_scalar_midpoints(es, e, ions, emid, imid)
    first = _empic_midpoint_row(e, emid)
    es.mobile && ions !== nothing || return (first,)
    return (first, _empic_midpoint_row(ions, imid))
end

function _deposit_Jy_at_midpoints!(
    es::EMPIC1D{T},
    e::ParticleSet{1,T},
    ions::Union{Nothing,ParticleSet{1,T}},
) where {T}
    if T <: _IEEEFloat && es.shape isa Union{NGP,CIC,TSC,PCS}
        species = _empic_scalar_midpoints(es, e, ions, (es.work,), (es.worki,))
        _empic_signed_current!((es.Jy,), (es.dBz,), (es.Jx,), species, es.g, es.shape, (2,))
        _zero_nyquist_mode!(es.Jy)
        return es.Jy
    end
    # electrons: park x^{n+1} in Bzp (unused now), use midpoint for deposit
    xe = e.x[1]
    @inbounds for p in eachindex(xe)
        es.Bzp[p] = xe[p]
        xe[p] = es.work[p]
    end
    # Eyp (per-particle) = work buffer; dBz (grid-sized, free until the Ey update
    # below) = deposit scratch. (Using the per-particle Exp here was a latent OOB
    # when the species count < grid size.)
    electron = try
        _add_transverse_Jy!(es, e, es.Eyp, es.dBz, false)
    finally
        @inbounds for p in eachindex(xe)
            xe[p] = es.Bzp[p]
        end
    end
    if es.mobile && ions !== nothing
        xi = ions.x[1]
        @inbounds for p in eachindex(xi)
            es.Bzi[p] = xi[p]
            xi[p] = es.worki[p]
        end
        ion = try
            # dBz is free grid scratch; accumulate onto the electron current.
            _add_transverse_Jy!(es, ions, es.Eyi, es.dBz, true)
        finally
            @inbounds for p in eachindex(xi)
                xi[p] = es.Bzi[p]
            end
        end
        _combine_midpoint_current!(es.Jy, es, e, ions, (es.work,), (es.worki,), 2, electron, ion)
    end
    _zero_nyquist_mode!(es.Jy)     # drop the unrepresentable Nyquist mode (see helper)
    return es.Jy
end

# ---------------------------------------------------------------- step

# One-time leapfrog priming for EMPIC1D. The loaded velocity is the physical v^0, but the Boris
# push expects v^{-1/2}; back it up a half step v^{-1/2} = v^0 − h·a^0, a^0 = qm(E + v×B) with
# B = (0,0,Bz). `h` is the species' half-step (dt_e/2 for electrons, dt_ion/2 for ions). Restores
# 2nd-order temporal accuracy (verified: rate 1 → 2 for both species). Ordinary inputs keep the
# native order when admitted; unresolved nonrelativistic IEEE back-ups use exact replay and
# retain valid native bits. Overflowing backed-up velocity throws (kinematics_range.jl).
@inline function _prime_empic1d!(v, Exp, Eyp, Bzp, factor, h, np, rel::Bool, c)
    T = typeof(h)
    z = zero(T)
    qm = _boris_native_factor(factor)
    if rel
        _prime_empic1d_loop!(v, Exp, Eyp, Bzp, factor, h, np, c, Val(true), Val(true))
    else
        hq = h * qm
        # The planar back-up reads and writes only u_x and u_y.
        storage_safe =
            !(T <: _RangeGuardedFloat) ||
            _euler_batch_storage_safe((v[1], v[2]), (v[1], v[2], z), (Exp, Eyp, z), (z, z, Bzp))
        scales = _euler_batch_scales((v[1], v[2], z), (Exp, Eyp, z), (z, z, Bzp), hq, 1:np, T)
        if storage_safe && _euler_batch_certificate(h, factor, hq, scales...)
            _prime_empic1d_loop!(v, Exp, Eyp, Bzp, factor, h, np, c, Val(false), Val(false))
        else
            _prime_empic1d_loop!(v, Exp, Eyp, Bzp, factor, h, np, c, Val(false), Val(true))
        end
    end
    return v
end

function _prime_empic1d_loop!(
    v,
    Exp,
    Eyp,
    Bzp,
    factor,
    h,
    np,
    c,
    ::Val{rel},
    ::Val{guard},
) where {rel,guard}
    vx, vy, vz = v
    T = eltype(vx)
    qm = _boris_native_factor(factor)
    if rel # Always guarded.
        # Cache the coefficient equality only if a particle needs cold priming.
        exact_coefficient = nothing
        # the relativistic Boris push works in momentum u=γv, so back up MOMENTUM:
        # u^{-1/2}=γ^0 v^0 − h·qm(E+v^0×B^0), then v^{-1/2}=u^{-1/2}/γ(u^{-1/2}). Backing up v
        # directly (below) leaves an O(dt) momentum error ∝ the bulk drift → 1st order.
        c2 = c * c
        o = one(c)
        z = zero(c)
        @inbounds for p = 1:np
            bz = Bzp[p]
            ex, ey = Exp[p], Eyp[p]
            v0x = vx[p]
            v0y = vy[p]
            v0z = vz[p]
            βx = v0x / c
            βy = v0y / c
            βz = v0z / c
            β2 = βx * βx + βy * βy + βz * βz
            _subluminal_velocity_supported((v0x, v0y, v0z), c, β2) || throw(
                ArgumentError(
                    "_prime_empic1d!: input velocity must be finite and satisfy the supported subluminal range",
                ),
            )
            g0, gap_resolved = _conditioned_lorentz_factor((v0x, v0y, v0z), c, β2)
            ax = qm * (ex + v0y * bz)                     # a = qm(E + v×B), B=(0,0,B_z)
            ay = qm * (ey - v0x * bz)
            gx = g0 * v0x
            gy = g0 * v0y
            kx = h * ax
            ky = h * ay
            umx = gx - kx
            umy = gy - ky
            umz = g0 * v0z
            gm = sqrt(o + (umx * umx + umy * umy + umz * umz) / c2)
            primed = (umx / gm, umy / gm, umz / gm)
            if !_rel_prime_in_range(
                primed,
                (gx, gy, umz),
                (kx, ky, z),
                gm,
                h,
                factor,
                c2,
                gap_resolved,
            ) || !_supported_relativistic_output(primed, c)
                if T <: _RangeGuardedFloat
                    exact_coefficient === nothing &&
                        (exact_coefficient = _rel_prime_exact_coefficient(factor))
                    primed = _rel_prime_repair(
                        primed,
                        (v0x, v0y, v0z),
                        (ex, ey, z),
                        (z, z, bz),
                        factor,
                        h,
                        c,
                        exact_coefficient,
                    )
                end
            end
            primed = _publish_relativistic_velocity(
                primed,
                c,
                "_prime_empic1d!",
                (v0x, v0y, v0z, ex, ey, bz, _boris_factor_operands(factor)..., h, c),
                p,
            )
            vx[p], vy[p], vz[p] = primed
        end
    else
        hq = h * qm
        z = zero(hq)
        @inbounds for p = 1:np
            bz = Bzp[p]
            ex, ey = Exp[p], Eyp[p]
            ux, uy = vx[p], vy[p]
            ax = ex + uy * bz                             # a_x = qm(Ex + v_y B_z)/qm
            ay = ey - ux * bz                             # a_y = qm(Ey − v_x B_z)/qm
            kx = hq * ax
            ky = hq * ay
            primed = (ux - kx, uy - ky, z)
            if guard
                range =
                    _euler_kick_in_range(primed, (ax, ay, z, kx, ky, z), (ux, uy, z), h, factor, hq)
                # The planar back-up is the 3-D one with u_z = E_z = B_x = B_y = 0.
                if !(
                    range && _euler_accuracy_scalar(
                        primed,
                        (ux, uy, z),
                        (ex, ey, z),
                        (z, z, bz),
                        h,
                        factor,
                        hq,
                    )
                )
                    primed = _euler_kick_repair(
                        primed,
                        (ux, uy, z),
                        (ex, ey, z),
                        (z, z, bz),
                        h,
                        factor,
                        Val(:prime),
                        range,
                    )
                end
            end
            vx[p] = primed[1]
            vy[p] = primed[2]
        end
    end
    return v
end
function _empic1d_prime_magnetic!(es::EMPIC1D{T}, g0, dt_e) where {T}
    electric_parts = _em_derivative_parts!(es.dEy, es.Ey, g0, 1)
    _em_magnetic_update!(es.Bz, es.Bz, es.dEy, electric_parts, dt_e, zero(T), true)
    return es
end

"""
    step_empic!(es, electrons[, ions], dt)

Advance the electromagnetic 1D PIC one full ion step `dt`. With `es.n_sub > 1`
the electrons and fields are advanced in `n_sub` substeps of `dt/n_sub`; the ions
(when `es.mobile`) receive one kick between their ion half levels. Time levels follow the
header of `full_pic.jl`. Changes in `dt` or `n_sub` retain the electron, ion,
and magnetic-field half levels from the preceding step; zero timesteps leave
this staggering unchanged. Returns `es`.

A nonzero `dt` or substep `dt/n_sub` below `2*floatmin(T)` throws an
`ArgumentError` before any state changes. Particle kicks, priming and drifts
follow the normwise range contract of [`boris_kick`](@ref). Relativistic output
velocities must stay in the supported stored subluminal domain; otherwise an
`ArgumentError` is raised. A relativistic advance uses a lazy reusable undo
workspace and restores the enumerated particles, fields, gathers, FFT scratch
and clock on error for standard writable arrays/views. The workspace itself is
scratch and may be created or resized on a rejected advance.
"""
function step_empic!(
    es::EMPIC1D{T},
    e::ParticleSet{1,T},
    ions::Union{Nothing,ParticleSet{1,T}},
    dt::Real,
) where {T}
    _require_scalar_empic(es)
    _require_empic_electrons(e)
    if es.mobile
        ions === nothing &&
            throw(ArgumentError("mobile=true requires an ion ParticleSet in step_empic!"))
        _require_empic_ions(ions, es.mi)
    end
    dtT = _require_resolved_dt(
        "step_empic!",
        _validated_nonnegative_dt(T, dt; name = "step_empic!"),
        dt,
    )
    ns = es.n_sub
    ns >= 1 || throw(ArgumentError("n_sub must be ≥ 1"))
    iszero(dtT) && return es            # dt=0 no-op: do not consume the one-time priming
    _validate_empic_clock_phase(es.time[], es.step[], es.last_dt[], es.last_sub_dt[])
    dt_e = dtT / ns
    dt_e > zero(T) || throw(ArgumentError("dt/n_sub must be representable and positive"))
    _require_resolved_dt("step_empic! substep dt/n_sub", dt_e)
    next_time, next_step = _validated_step_clock(es.time[], es.step[], dt_e, ns)
    if es.relativistic
        _require_subluminal_velocities(e, es.c, "step_empic!")
        es.mobile && _require_subluminal_velocities(ions, es.c, "step_empic! ion species")
    end
    if es.relativistic
        return _empic_step_transaction!(es, e, ions, dtT, dt_e, ns, next_time, next_step)
    end
    return _advance_empic_step!(es, e, ions, dtT, dt_e, ns, next_time, next_step)
end

function _advance_empic_step!(
    es::EMPIC1D{T},
    e::ParticleSet{1,T},
    ions::Union{Nothing,ParticleSet{1,T}},
    dtT::T,
    dt_e::T,
    ns::Int,
    next_time::T,
    next_step::Int,
) where {T}
    _ensure_electron_buffers!(es, nparticles(e))
    if es.mobile
        _ensure_ion_buffers!(es, nparticles(ions))
    end
    dt_previous = es.step[] == 0 ? dt_e : es.last_sub_dt[]
    dt_ion_push = es.step[] == 0 ? dtT : es.last_dt[] / 2 + dtT / 2
    # prime the leapfrog once (both species): loaded v is physical v^0 → v^{-1/2} for 2nd order.
    if es.step[] == 0
        g0 = es.g
        gather_scalar!(es.Exp, es.Ex, e, g0, es.shape)
        gather_scalar!(es.Eyp, es.Ey, e, g0, es.shape)
        gather_scalar!(es.Bzp, es.Bz, e, g0, es.shape)
        _prime_empic1d!(
            e.v,
            es.Exp,
            es.Eyp,
            es.Bzp,
            _validated_boris_factor(e),
            dt_e / 2,
            nparticles(e),
            es.relativistic,
            es.c,
        )
        if es.mobile && ions !== nothing
            gather_scalar!(es.Exi, es.Ex, ions, g0, es.shape)
            gather_scalar!(es.Eyi, es.Ey, ions, g0, es.shape)
            gather_scalar!(es.Bzi, es.Bz, ions, g0, es.shape)
            # ions leapfrog at the full ion step dt_ion = ns·dt_e
            _prime_empic1d!(
                ions.v,
                es.Exi,
                es.Eyi,
                es.Bzi,
                _validated_boris_factor(ions),
                dtT / 2,
                nparticles(ions),
                es.relativistic,
                es.c,
            )
        end
        # field priming: the seeded Bz is the physical Bz^0, but the Yee leapfrog carries Bz at
        # the half level Bz^{-1/2}. Back it up a half step: Bz^{-1/2} = Bz^0 + (dt_e/2) ∂xEy^0
        # (∂tBz = −∂xEy). Without this the integer-level fields (Ex, Ey) are only 1st-order in dt.
        _empic1d_prime_magnetic!(es, g0, dt_e)
    end
    # The heavy ion is kicked ONCE (on the first substep) so that every substep drifts it with the
    # SAME post-kick velocity v^{n+1/2}; combined with the per-substep ion drift in _substep_em!,
    # its charge/current is then time-consistent on every substep — the whole mobile scheme is
    # 2nd-order for any n_sub. (Kicking on the middle substep instead left the pre-kick substeps
    # drifting with the stale v^{n−1/2}, an O(dt) current error → 1st-order for n_sub≥3.) The ion
    # drift now fills es.worki on every substep before the Jy deposit reads it, so no seed is needed.
    @inbounds for s = 1:ns
        _substep_em!(es, e, ions, dt_e, s == 1, dt_previous, dt_ion_push)
        dt_previous = dt_e
    end
    es.time[] = next_time
    es.step[] = next_step
    es.last_dt[] = dtT
    es.last_sub_dt[] = dt_e
    return es
end

# Convenience 3-arg method: immobile-ion background (no ion species). Preserves
# the legacy call signature step_empic!(es, e, dt) bit-for-bit when n_sub=1.
step_empic!(es::EMPIC1D{T}, e::ParticleSet{1,T}, dt::Real) where {T} =
    step_empic!(es, e, nothing, dt)

# ---------------------------------------------------------------- diagnostics

function _field_square_sum_exact(fields)
    result = zero(Rational{BigInt})
    for component in fields, value in component
        iszero(value) && continue
        result += _exact_rational(value)^2
    end
    return result
end

function _field_square_bin_sum(bins, carries = nothing)
    total = BigInt(0)
    previous = length(bins)
    @inbounds for index = length(bins):-1:1
        low = bins[index]
        high = carries === nothing ? zero(UInt128) : carries[index]
        iszero(low) && iszero(high) && continue
        # Each skipped binary exponent increases the square weight by four.
        # Combine the skipped shifts before adding the next occupied bin.
        total = (total << (2 * (previous - index))) + low
        iszero(high) || (total += BigInt(high) << 128)
        previous = index
    end
    return iszero(total) ? total : total << (2 * (previous - 1))
end

function _field_square_sum_exact(
    fields::Tuple{AbstractArray{Float32},Vararg{AbstractArray{Float32}}},
)
    # Finite binary32 values have at most 24 significand bits. Their squares
    # occupy 254 scales, -298:2:208; subnormals share the first scale. Each
    # square is below 2^48, so three Int64-sized arrays need fewer than 113
    # bits per bin. Check the general count bound before accumulating.
    maximum_square = ((UInt128(1) << 24) - 1)^2
    capacity = typemax(UInt128) ÷ maximum_square
    count = UInt128(0)
    for component in fields
        count += UInt128(length(component))
    end
    count <= capacity || throw(OverflowError("exact Float32 field square sum exceeds bin capacity"))
    bins = zeros(UInt128, 254)
    @inbounds for component in fields, value in component
        bits = reinterpret(UInt32, value) & 0x7fffffff
        scale = Int(bits >> 23)
        # Preserve the existing exact owner's behavior for nonfinite inputs.
        scale == 255 && return invoke(_field_square_sum_exact, Tuple{Any}, fields)
        significand = UInt128(bits & 0x007fffff)
        if scale != 0
            significand |= UInt128(1) << 23
        else
            scale = 1
        end
        bins[scale] += significand^2
    end
    total = _field_square_bin_sum(bins)
    return total // (BigInt(1) << 298)
end

function _field_square_sum_exact(
    fields::Tuple{AbstractArray{Float64},Vararg{AbstractArray{Float64}}},
)
    # A finite binary64 significand square fits in 106 bits. The number of
    # terms is at most typemax(Int)^2 (length of the tuple times the maximum
    # length of an array), so a second UInt128 limb suffices for each bin.
    # Allocate it only when a bin first overflows.
    minexp, maxexp, nonzero = 2047, 0, UInt128(0)
    for component in fields, value in component
        bits = reinterpret(UInt64, value) & 0x7fffffffffffffff
        iszero(bits) && continue
        exponent = Int(bits >> 52)
        exponent == 2047 && return invoke(_field_square_sum_exact, Tuple{Any}, fields)
        exponent == 0 && (exponent = 1)
        minexp = min(minexp, exponent)
        maxexp = max(maxexp, exponent)
        nonzero += one(UInt128)
    end
    minexp > maxexp && return zero(Rational{BigInt})
    span = maxexp - minexp + 1
    # Sparse represented fields can use fewer objects in the exact scalar
    # accumulator than in a dense table spanning many empty exponent bins.
    nonzero < UInt128(cld(span, 8)) && return invoke(_field_square_sum_exact, Tuple{Any}, fields)
    bins = zeros(UInt128, span)
    carries = nothing
    @inbounds for component in fields, value in component
        bits = reinterpret(UInt64, value) & 0x7fffffffffffffff
        iszero(bits) && continue
        exponent = Int(bits >> 52)
        significand = UInt128(bits & 0x000fffffffffffff)
        if exponent == 0
            exponent = 1
        else
            significand |= UInt128(1) << 52
        end
        index = exponent - minexp + 1
        previous = bins[index]
        updated = previous + significand^2
        if updated < previous
            carries === nothing && (carries = zeros(UInt128, length(bins)))
            carries[index] += one(UInt128)
        end
        bins[index] = updated
    end
    total = _field_square_bin_sum(bins, carries)
    shift = 2150 - 2minexp
    return shift >= 0 ? total // (BigInt(1) << shift) : total * (BigInt(1) << -shift)
end

function _field_energy_rational(E, B, coefficient::Rational{BigInt}, dx)
    electric = _field_square_sum_exact(E)
    magnetic = _field_square_sum_exact(B)
    volume = prod(_exact_rational, dx)
    return (electric + coefficient * magnetic) * volume / 2
end
function _field_energy_exact(E, B, coefficient::Rational{BigInt}, dx, ::Type{T}) where {T}
    return _from_exact(T, _field_energy_rational(E, B, coefficient, dx))
end
function _em_field_energy_exact(E, B, c::T, dx) where {T}
    return _field_energy_exact(E, B, _exact_rational(c)^2, dx, T)
end

@inline function _field_square_sum_wide(fields)
    isempty(fields) && return (0.0, Int128(0))
    total = 0.0
    count = Int128(length(first(fields))) * length(fields)
    @inbounds @simd for index in eachindex(fields...)
        # A binary32 square has at most 48 bits and is exact in binary64.
        total += sum(component -> Float64(component[index])^2, fields)
    end
    return total, count
end

@inline _field_nonnegative_lower(value::Float64) = max(0.0, prevfloat(value))

function _field_roundoff_bounds(total::Float64, count::Int128)
    iszero(total) && return (0.0, 0.0)
    # With u=eps(Float64)/2 and n*u<1/4, the n-addition bound (also
    # valid for the reassociated nonnegative SIMD reduction)
    # gamma_n=n*u/(1-n*u) implies |exact-total| <= n*eps(Float64)*total.
    # Outward operations also cover rounding of the count and error bound.
    relative = nextfloat(Float64(count)) * eps(Float64)
    relative < 0.5 || return nothing
    error = nextfloat(relative * total)
    return _field_nonnegative_lower(total - error), nextfloat(total + error)
end

@inline function _field_energy_float32(E, B, coefficient::Float64, dx)
    # Public spacings and coefficients are nonnegative. Other private inputs,
    # including signed zeros, retain the established arithmetic below callers.
    (isfinite(coefficient) && !signbit(coefficient) && all(x -> isfinite(x) && x > 0, dx)) ||
        return nothing
    electric, electric_count = _field_square_sum_wide(E)
    magnetic, magnetic_count = _field_square_sum_wide(B)
    (isfinite(electric) && isfinite(magnetic)) || return nothing
    # Positive finite spacings and a nonnegative coefficient make exact zero
    # positive, including volumes whose ordinary product overflows.
    iszero(electric) && iszero(magnetic) && return 0.0f0
    weighted = coefficient * magnetic
    lost = _spectral_product_lost_range(coefficient, magnetic, weighted)
    combined = electric + weighted
    value = 0.5 * combined
    lost |= _spectral_product_lost_range(0.5, combined, value)
    for spacing in dx
        next = value * Float64(spacing)
        lost |= _spectral_product_lost_range(value, Float64(spacing), next)
        value = next
    end
    # Every positive contribution traverses at most the reduction additions,
    # coefficient product, E+B addition, half and spacing products. With normal
    # intermediates (or exact zeros), the same relative bound encloses this
    # complete expression, independent of its nonnegative reduction order.
    operations = electric_count + magnetic_count + length(dx) + 3
    bounds = lost ? nothing : _field_roundoff_bounds(value, operations)
    if bounds !== nothing
        low_result, high_result = Float32(bounds[1]), Float32(bounds[2])
        low_result == high_result && return low_result
    end
    return _field_energy_exact(E, B, _exact_rational(coefficient), dx, Float32)
end

# After normal-product checks, each exact contribution is at most eight times
# its rounded value (three operations for c²B²). The nonnegative rounded sum
# bounds every rounded contribution, so the exact sum is at most 8*count*sum.
# Powers of two bound that sum, the cell volume and the final factor of 1/2.
function _field_energy_upper_exponent(E, B, sum_squares, dx)
    count = Int128(0)
    for component in E
        count += length(component)
    end
    for component in B
        count += length(component)
    end
    count_exponent = 128 - leading_zeros(count - 1)
    upper = Int128(exponent(sum_squares)) + 3 + count_exponent
    for spacing in dx
        upper += Int128(exponent(abs(spacing))) + 1
    end
    return upper
end

function _em_field_energy_finish(E, B, c::T, dx, sum_squares, minimum_e2, minimum_b2) where {T}
    c2 = c * c
    lost = _spectral_product_lost_range(c, c, c2)
    # Contributions are nonnegative: the smallest square of a nonzero field
    # detects square underflow, and c² times the smallest magnetic square detects
    # magnetic-product underflow. Overflow remains visible in the total below.
    # Zero fields use an Inf sentinel and do not require exact arithmetic.
    lost |= minimum_e2 < floatmin(T) || minimum_b2 < floatmin(T)
    if isfinite(minimum_b2)
        lost |= _spectral_product_lost_range(c2, minimum_b2, c2 * minimum_b2)
    end
    volume = prod(dx)
    half = T(0.5) * sum_squares
    result = half * volume
    # Untouched minima and a zero sum certify zero inputs. If coefficient
    # arithmetic produced NaN (for example c² overflow times zero B²), inspect
    # the fields directly; a nonzero square that overflowed has the same sentinel.
    if isinf(minimum_e2) && isinf(minimum_b2) && isfinite(c) && all(isfinite, dx)
        if iszero(sum_squares) || (all(a -> all(iszero, a), E) && all(a -> all(iszero, a), B))
            return iszero(result) ? result : zero(T)
        end
    end
    lost |=
        _spectral_product_lost_range(T(0.5), sum_squares, half) ||
        _spectral_product_lost_range(half, volume, result)
    # A spacing product can lose range and later return to normal range. Check
    # every contiguous subproduct: these cover either association in D <= 3.
    for first = 1:length(dx)
        partial = one(T)
        for last = first:length(dx)
            next = partial * dx[last]
            lost |= _spectral_product_lost_range(partial, dx[last], next)
            partial = next
        end
    end
    if T <: Union{Float16,Float32,Float64} && !lost && !iszero(sum_squares) && !iszero(volume)
        lost = _field_energy_upper_exponent(E, B, sum_squares, dx) > exponent(floatmax(T))
    end
    if lost &&
       isfinite(c) &&
       all(isfinite, dx) &&
       all(a -> all(isfinite, a), E) &&
       all(a -> all(isfinite, a), B)

        return _em_field_energy_exact(E, B, c, dx)
    end
    return result
end

"""
    em_field_energy(es)

Total electromagnetic field energy ∫ ½(ε0|E|² + |B|²/μ0) dx in normalized units
(ε0 = 1, μ0 = 1/c²): ½ Σ_i (Ex² + Ey² + c²Bz²) dx. The c² on Bz is the 1/μ0
factor (μ0 = 1/c² so that the wave speed is c).
Finite Float32 inputs retain the complete integral before rounding, using wide
accumulation certified by outward bounds and exact completion when needed.
Other precisions retain their ordinary summation order and range repair.
"""
function em_field_energy(es::EMPIC1D{T}) where {T}
    if T === Float32
        value = _field_energy_float32((es.Ex, es.Ey), (es.Bz,), Float64(es.c)^2, es.g.dx)
        value === nothing || return value
    end
    c2 = es.c * es.c
    minimum_e2 = minimum_b2 = T(Inf)
    s = zero(T)
    @inbounds for i in eachindex(es.Ex)
        ex, ey, bz = es.Ex[i], es.Ey[i], es.Bz[i]
        ex2, ey2, bz2 = ex^2, ey^2, bz^2
        magnetic = c2 * bz2
        minimum_e2 =
            min(minimum_e2, ifelse(iszero(ex), T(Inf), ex2), ifelse(iszero(ey), T(Inf), ey2))
        minimum_b2 = min(minimum_b2, ifelse(iszero(bz), T(Inf), bz2))
        s += ex2 + ey2 + magnetic
    end
    return _em_field_energy_finish(
        (es.Ex, es.Ey),
        (es.Bz,),
        es.c,
        es.g.dx,
        s,
        minimum_e2,
        minimum_b2,
    )
end

"""
    charge_conservation_residual(es, dt) -> Real

Discrete continuity residual `max|ρ^{n+1} − ρ^n + dt ∂xJx| / scale` from the most
recent substep, evaluated on the spectrum the field solver actually evolves. Here
ρ is the TOTAL charge density (ions + electrons) and `dt` is the SUBSTEP size
`dt_full/n_sub` used by the last `step_empic!`.

The longitudinal current is built so that `ik·Ĵx = −(ρ̂^{n+1}−ρ̂^n)/dt` exactly,
which makes `∂tρ + ∂xJx = 0` hold to roundoff for every represented Fourier mode.
On an even grid the spectral first-derivative multiplier `ik` zeros the Nyquist
mode by construction (it has no representable sine partner — see `spectral.jl`),
so `∂xJx` carries no Nyquist content and that single mode of `Δρ` is structurally
outside the operator's range. The residual is therefore measured on the
representable (non-Nyquist) spectrum — the exact space on which the discrete
conservation law is defined — by forming `Δρ + dt ∂xJx` after dropping the
Nyquist mode of `Δρ` (`∂xJx` already has none). `scale = max(|Δρ_repr|)` or 1.
Call after `step_empic!`.

Range-sensitive inputs retain the complete density and timestep-weighted
current expression. Spectral input validation and FFT accuracy limits still
apply, including loss of relative accuracy for ill-conditioned cancellations.
"""
function charge_conservation_residual(es::EMPIC1D{T}, dt::Real, meter = nothing) where {T}
    _empic_fft_charge!(meter, 4)
    return _empic1d_continuity(es.g, es.rho_n, es.rho_np1, es.Jx, T(dt), meter)
end

function _empic1d_continuity(g, before, after, Jx, dt::T, meter) where {T}
    n = g.n[1]
    # Δρ projected onto the representable spectrum: fft, zero Nyquist, ifft.
    cb = similar(Jx, Complex{T})
    bounds = _em_density_transform_bounds(T, n)
    lost = false
    @inbounds for i = 1:n
        delta = after[i] - before[i]
        cb[i] = Complex{T}(delta)
        lost |= _em_density_transform_lost_range(delta, bounds)
    end
    g.plan * cb
    if iseven(n)
        cb[n÷2+1] = zero(Complex{T})        # drop the unrepresentable Nyquist mode
    end
    g.iplan * cb
    dJx = similar(Jx)
    deriv!(dJx, Jx, g, 1)                     # already Nyquist-free
    return _em_continuity_finish(g, before, after, (Jx,), dt, cb, dJx, lost, meter)
end

# A charge transfer has no physical duration. The planar inverse takes its
# unit-divisor form and produces an integrated current instead of a rate.
function _empic1d_jump_transform(
    values::Vector{Complex{Rational{BigInt}}},
    g::FourierGrid{1,T},
    inverse::Bool,
    meter,
) where {T}
    work = similar(g.cbuf)
    bounds = _em_density_transform_bounds(T, length(values))
    for i in eachindex(values)
        value = values[i]
        native = complex(_from_exact(T, real(value)), _from_exact(T, imag(value)))
        if _em_density_transform_lost_range(real(native), bounds) ||
           _em_density_transform_lost_range(imag(native), bounds) ||
           _spectral_exact_complex(native) != value
            return _em_dyadic_transform(values, g, inverse, meter)
        end
        work[i] = native
    end
    _empic_fft_charge!(meter, 1)
    inverse ? (g.iplan * work) : (g.plan * work)
    all(isfinite, work) || throw(ArgumentError("longitudinal jump transform is not finite"))
    return map(_spectral_exact_complex, work)
end

function _empic1d_jump_spectrum(values::Vector{Rational{BigInt}}, g::FourierGrid{1}, meter)
    n = length(values)
    nyquist = n ÷ 2 + 1
    alternating = iseven(n) && iszero(g.ik[1][nyquist])
    odd = first(values)
    even = alternating ? values[2] : odd
    # A pure null input needs no FFT. Its range modes are exactly zero, even
    # when the transform would leak a large constant or alternating component.
    pure_null = all(i -> values[i] == (isodd(i) ? odd : even), eachindex(values))
    spectrum = if pure_null
        fill(zero(Complex{Rational{BigInt}}), n)
    else
        _empic1d_jump_transform(map(complex, values), g, false, meter)
    end
    spectrum[1] = complex(sum(values))
    if alternating
        spectrum[nyquist] = complex(sum(i -> isodd(i) ? values[i] : -values[i], eachindex(values)))
    end
    return spectrum
end

@inline _empic1d_jump_magnitude(value) = max(abs(real(value)), abs(imag(value)))

function _empic1d_jump_admit(residual, scale, atol, rtol, what)
    bound = atol + rtol * scale
    residual <= bound || throw(ArgumentError("longitudinal charge jump failed $what admission"))
    return (; residual, scale, bound)
end

function _empic1d_jump_range(
    ik::Vector{Complex{T}},
    charge::Vector{Complex{Rational{BigInt}}},
    field::Vector{Complex{Rational{BigInt}}},
    sign::Int,
    atol::Rational{BigInt},
    rtol::Rational{BigInt},
    what::AbstractString,
) where {T}
    residual = scale = zero(Rational{BigInt})
    for i in eachindex(ik, charge, field)
        iszero(ik[i]) && continue
        divergence = sign * _spectral_exact_complex(ik[i]) * field[i]
        residual = max(residual, _empic1d_jump_magnitude(charge[i] - divergence))
        scale = max(scale, _empic1d_jump_magnitude(charge[i]), _empic1d_jump_magnitude(divergence))
    end
    n = length(ik)
    return _empic1d_jump_admit(residual / n, scale / n, atol, rtol, what)
end

function _empic1d_jump_null(
    ik::Vector{Complex{T}},
    delta::Vector{Complex{Rational{BigInt}}},
    before::Vector{Complex{Rational{BigInt}}},
    after::Vector{Complex{Rational{BigInt}}},
    impulse::Vector{Complex{Rational{BigInt}}},
    atol::Rational{BigInt},
    rtol::Rational{BigInt},
) where {T}
    current_residual = field_residual = current_scale = field_scale = zero(Rational{BigInt})
    n = length(ik)
    modes = NamedTuple[]
    for i in eachindex(ik, delta, before, after, impulse)
        current_scale = max(current_scale, _empic1d_jump_magnitude(impulse[i]))
        field_scale =
            max(field_scale, _empic1d_jump_magnitude(before[i]), _empic1d_jump_magnitude(after[i]))
        iszero(ik[i]) || continue
        change = after[i] - before[i]
        current_residual = max(current_residual, _empic1d_jump_magnitude(impulse[i]))
        field_residual = max(field_residual, _empic1d_jump_magnitude(change))
        push!(
            modes,
            (
                index = i,
                charge_delta = delta[i] / n,
                field_delta = change / n,
                impulse = impulse[i] / n,
            ),
        )
    end
    return (
        modes = modes,
        impulse = _empic1d_jump_admit(
            current_residual / n,
            current_scale / n,
            atol,
            rtol,
            "null current",
        ),
        field = _empic1d_jump_admit(field_residual / n, field_scale / n, atol, rtol, "null field"),
    )
end

"""
    empic1d_charge_jump(g, electric_before, charge_before, charge_after;
                        charge_atol=0, field_atol=0, rtol=64eps(T))

Build the zero-duration longitudinal candidate for a represented charge
transfer on a planar periodic Fourier grid. The input vectors hold the
longitudinal field and total densities in grid precision `T`. The returned
`impulse` has prescribed zero DC and excluded Fourier coefficients before
physical-space materialization. The outgoing
field is the once-rounded difference `electric_before - impulse`.

Return detached inputs and candidate arrays, range-mode continuity and Gauss
receipts, DC and excluded-mode observations, and exact signed field work and
row materialization defects. The charge and field absolute tolerances have
their respective physical units. Relative tolerance is applied to the largest
represented component in the corresponding inventory. The function does not
change input data or advance a clock. The grid's native FFT plans are used
under the same execution policy as the planar solver.
"""
function empic1d_charge_jump(
    g::FourierGrid{1,T},
    electric_before::AbstractVector{T},
    charge_before::AbstractVector{T},
    charge_after::AbstractVector{T};
    charge_atol::Real = zero(T),
    field_atol::Real = zero(T),
    rtol::Real = 64eps(T),
) where {T<:Union{Float32,Float64}}
    return _empic1d_charge_jump(
        g,
        electric_before,
        charge_before,
        charge_after,
        charge_atol,
        field_atol,
        rtol,
        nothing,
    )
end

function _empic1d_charge_jump(
    g::FourierGrid{1,T},
    electric_before::AbstractVector{T},
    charge_before::AbstractVector{T},
    charge_after::AbstractVector{T},
    charge_atol::Real,
    field_atol::Real,
    rtol::Real,
    meter,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || throw(
        ArgumentError("longitudinal charge jump requires nearest rounding and gradual underflow"),
    )
    n = only(g.n)
    dx = only(g.dx)
    ik = only(g.ik)
    n > 0 &&
        axes(ik, 1) == Base.OneTo(n) &&
        axes(g.cbuf, 1) == Base.OneTo(n) &&
        all(k -> isfinite(k) && iszero(real(k)), ik) &&
        iszero(first(ik)) &&
        isfinite(dx) &&
        dx > zero(T) ||
        throw(ArgumentError("longitudinal charge jump requires a finite planar Fourier operator"))
    inputs = (electric_before, charge_before, charge_after)
    all(a -> axes(a, 1) == Base.OneTo(n), inputs) ||
        throw(DimensionMismatch("longitudinal charge jump arrays must match the planar grid"))
    all(a -> all(isfinite, a), inputs) ||
        throw(ArgumentError("longitudinal charge jump inputs must be finite"))
    Q = _exact_rational
    tolerances = map((charge_atol, field_atol, rtol)) do tolerance
        value = _require_finite_nonnegative_real("longitudinal jump tolerance", tolerance, T)
        isfinite(tolerance) &&
            _stored_nonnegative(tolerance) &&
            (iszero(tolerance) || !iszero(value)) ||
            throw(ArgumentError("longitudinal jump tolerances must remain represented"))
        Q(value)
    end
    charge_tol, field_tol, relative = tolerances
    relative < 1 || throw(ArgumentError("longitudinal jump rtol must be below one"))

    Ex0, rho0, rho1 = map(a -> copyto!(Vector{T}(undef, n), a), inputs)
    delta = map((left, right) -> Q(right) - Q(left), rho0, rho1)
    dc_change = sum(delta) / n
    dc_scale = max(maximum(x -> abs(Q(x)), rho0), maximum(x -> abs(Q(x)), rho1))
    dc = _empic1d_jump_admit(abs(dc_change), dc_scale, charge_tol, relative, "DC charge")
    delta_hat = _empic1d_jump_spectrum(delta, g, meter)
    density = map(eachindex(ik)) do i
        iszero(ik[i]) && return zero(Complex{T})
        mode = delta_hat[i]
        value = complex(_from_exact(T, real(mode)), _from_exact(T, imag(mode)))
        isfinite(value) ||
            throw(ArgumentError("longitudinal jump charge spectrum cannot be stored"))
        return value
    end
    ideal_impulse_hat = similar(density)
    _empic1d_inverse_current_modes!(ideal_impulse_hat, density, ik, n, one(T))
    all(isfinite, ideal_impulse_hat) ||
        throw(ArgumentError("longitudinal jump impulse spectrum cannot be stored"))
    inverse =
        _empic1d_jump_transform(map(_spectral_exact_complex, ideal_impulse_hat), g, true, meter)
    realness = _empic1d_jump_admit(
        maximum(x -> abs(imag(x)), inverse),
        maximum(x -> abs(real(x)), inverse),
        field_tol,
        relative,
        "real impulse",
    )
    impulse = map(x -> _from_exact(T, real(x)), inverse)
    all(isfinite, impulse) || throw(ArgumentError("longitudinal jump impulse cannot be stored"))
    Ex1 = map(Ex0, impulse) do field, jump
        return iszero(jump) ? field : _from_exact(T, Q(field) - Q(jump))
    end
    all(isfinite, Ex1) || throw(ArgumentError("longitudinal jump field cannot be stored"))

    spectrum(a) = _empic1d_jump_spectrum(map(Q, a), g, meter)
    I_hat, E0_hat, E1_hat = spectrum(impulse), spectrum(Ex0), spectrum(Ex1)
    continuity =
        _empic1d_jump_range(ik, delta_hat, I_hat, -1, charge_tol, relative, "range continuity")
    gauss_before = _empic1d_jump_range(
        ik,
        spectrum(rho0),
        E0_hat,
        1,
        charge_tol,
        relative,
        "incoming electric Gauss",
    )
    gauss_after = _empic1d_jump_range(
        ik,
        spectrum(rho1),
        E1_hat,
        1,
        charge_tol,
        relative,
        "outgoing electric Gauss",
    )
    excluded = _empic1d_jump_null(ik, delta_hat, E0_hat, E1_hat, I_hat, field_tol, relative)

    row_defect = map((left, right, jump) -> Q(right) - Q(left) + Q(jump), Ex0, Ex1, impulse)
    midpoint = map((left, right) -> (Q(left) + Q(right)) / 2, Ex0, Ex1)
    d = Q(dx)
    used = d * sum(i -> Q(impulse[i]) * midpoint[i], eachindex(impulse))
    field_before = d * _field_square_sum_exact((Ex0,)) / 2
    field_after = d * _field_square_sum_exact((Ex1,)) / 2
    field_change = field_after - field_before
    field_defect = field_change + used
    field_defect == d * sum(i -> row_defect[i] * midpoint[i], eachindex(row_defect)) ||
        error("longitudinal jump work and electric materialization differ")
    work = (; used, field_before, field_after, field_change, field_defect)
    return (
        electric_before = Ex0,
        electric_after = Ex1,
        charge_before = rho0,
        charge_after = rho1,
        charge_delta = delta,
        impulse,
        continuity,
        gauss = (before = gauss_before, after = gauss_after),
        dc_charge = (change = dc_change, admission = dc),
        excluded,
        realness,
        row_defect,
        work,
    )
end

function _empic1d_ngp_node_sides(x::T, spacing, period::T, n::Int) where {T}
    isfinite(x) && zero(T) <= x < period ||
        throw(ArgumentError("planar NGP event positions must lie in the periodic half-open box"))
    coordinate = _exact_rational(x) / spacing
    left = floor(Int, coordinate)
    fraction = 2 * (coordinate - left)
    lower, upper = left + 1, mod(left + 1, n) + 1
    fraction == 1 && return lower, upper
    owner = fraction < 1 ? lower : upper
    return owner, owner
end

function _empic1d_ngp_inventory(
    species::AbstractVector{<:ParticleSet{1,T}},
    owners::Union{Nothing,AbstractVector{<:AbstractVector{Int}}},
    grid::FourierGrid{1,T},
    background::T,
) where {T}
    _espic_validate_collection_type(species, grid)
    n = only(grid.n)
    d, L = only(grid.dx), only(grid.L)
    n >= 2 && isfinite(d) && d > zero(T) && isfinite(L) && L > zero(T) ||
        throw(ArgumentError("planar NGP event transfer needs at least two finite periodic cells"))
    Q = _exact_rational
    spacing = Q(d)
    frexp(d)[1] == T(0.5) && Q(L) == n * spacing || throw(
        ArgumentError("planar NGP event transfer needs an exact power-of-two periodic spacing"),
    )
    owners === nothing ||
        axes(owners, 1) == axes(species, 1) ||
        throw(DimensionMismatch("planar NGP owner populations differ from the particle inventory"))

    nodes = Vector{Vector{Int}}(undef, length(species))
    charge = fill(Q(background), n)
    for (s, ps) in enumerate(species)
        _check_particle_storage_axes(ps)
        isfinite(ps.q) || throw(ArgumentError("planar NGP event charges must be finite"))
        coefficient = Q(ps.q) / spacing
        row = Vector{Int}(undef, nparticles(ps))
        supplied = owners === nothing ? nothing : owners[s]
        supplied === nothing ||
            axes(supplied, 1) == axes(row, 1) ||
            throw(DimensionMismatch("planar NGP owner rows differ from the particle inventory"))
        for p in eachindex(row)
            lower, upper = _empic1d_ngp_node_sides(ps.x[1][p], spacing, L, n)
            owner = supplied === nothing ? upper : supplied[p]
            (owner == lower || owner == upper) ||
                throw(ArgumentError("planar NGP owner does not touch its represented position"))
            weight = ps.weight[p]
            isfinite(weight) && _stored_nonnegative(weight) ||
                throw(ArgumentError("planar NGP event weights must be finite and nonnegative"))
            row[p] = owner
            charge[owner] += coefficient * Q(weight)
        end
        nodes[s] = row
    end
    return (; nodes, charge, spacing)
end

const _EMPIC1DNGPTransition =
    @NamedTuple{population::Int, particle::Int, id::UInt64, direction::Int}
const _EMPIC1DNGPCrossing =
    @NamedTuple{population::Int, particle::Int, id::UInt64, direction::Int, from::Int, to::Int}

function _empic1d_ngp_crossing!(
    desired::Vector{Vector{Int}},
    delta::Vector{Rational{BigInt}},
    moved::Set{Tuple{Int,Int}},
    record,
    species::AbstractVector{<:ParticleSet{1,T}},
    mobile::AbstractVector{Bool},
    grid::FourierGrid{1,T},
    spacing::Rational{BigInt},
) where {T}
    record isa _EMPIC1DNGPTransition && record.direction in (-1, 1) || throw(
        ArgumentError("planar NGP crossings require a population, row, ID and signed direction"),
    )
    s, p, id, direction = record
    checkbounds(Bool, desired, s) && checkbounds(Bool, desired[s], p) && mobile[s] ||
        throw(ArgumentError("planar NGP crossing does not select a mobile particle"))
    (s, p) in moved && throw(ArgumentError("planar NGP crossing repeats a particle in one event"))
    ps = species[s]
    ps.id[p] == id || throw(ArgumentError("planar NGP crossing particle identity differs"))
    position, velocity = ps.x[1][p], ps.v[1][p]
    left, right = _empic1d_ngp_node_sides(position, spacing, only(grid.L), only(grid.n))
    left != right && isfinite(velocity) && direction * velocity > 0 ||
        throw(ArgumentError("planar NGP crossing requires an exact cut and outgoing velocity"))
    from, to = direction == 1 ? (left, right) : (right, left)
    desired[s][p] == from ||
        throw(ArgumentError("planar NGP crossing direction disagrees with the incoming owner"))

    weight = _exact_rational(ps.q) * _exact_rational(ps.weight[p]) / spacing
    delta[from] -= weight
    delta[to] += weight
    desired[s][p] = to
    push!(moved, (s, p))
    return (population = s, particle = p, id = id, direction = direction, from = from, to = to)
end

function _empic1d_ngp_materialize(::Type{T}, charge, target) where {T}
    correction = (sum(charge) - target) / length(charge)
    values = map(x -> _from_exact(T, x - correction), charge)
    all(isfinite, values) || throw(ArgumentError("planar NGP event density cannot be stored"))
    shift = (_exact_float_sum(values) - target) / length(values)
    _empic_complete_charge_shift!(values, shift)
    all(isfinite, values) ||
        throw(ArgumentError("planar NGP reconciled event density cannot be stored"))
    return values
end

"""
    empic1d_charge_jump(grid, electric_before, species, owners, crossings;
                        mobile=trues(length(species)), background_charge=0,
                        neutralize=false, charge_atol=0, field_atol=0, rtol=64eps(T))

Apply a supplied group of planar NGP node transitions to a zero-duration
candidate. Each crossing is `(population, particle, id, direction)` in that
field order, with one-based rows, the stored UInt64 ID and direction ±1.
Crossing positions must be exactly on a representable half-node cut, with
a nonzero outgoing longitudinal velocity and the certified incoming side.
The operation does not locate crossing times or change any particle data.

Pass the incoming nested one-based node owners from the preceding phase.
Supply `nothing` only to initialize owners by ordinary NGP's upward ties.
Retain `owners_after` for the next phase, including negative crossings whose
pinned coordinate still has an upward ordinary tie. The exact nodal
`ideal_charge_delta` is separate from the represented field jump's density
delta. Both snapshots use the same charge target. With `neutralize=true`
they use a zero total, otherwise they include the prescribed background.
"""
function empic1d_charge_jump(
    g::FourierGrid{1,T},
    electric_before::AbstractVector{T},
    species::AbstractVector{<:ParticleSet{1,T}},
    owners::Union{Nothing,AbstractVector{<:AbstractVector{Int}}},
    crossings::AbstractVector;
    mobile::AbstractVector{Bool} = trues(length(species)),
    background_charge::Real = zero(T),
    neutralize::Bool = false,
    charge_atol::Real = zero(T),
    field_atol::Real = zero(T),
    rtol::Real = 64eps(T),
) where {T<:Union{Float32,Float64}}
    return _empic1d_ngp_charge_jump(
        g,
        electric_before,
        species,
        owners,
        crossings,
        mobile,
        background_charge,
        neutralize,
        charge_atol,
        field_atol,
        rtol,
        nothing,
    )
end

_empic1d_ngp_charge_visits!(::Nothing, species, crossings::Int = 0) = nothing

function _empic1d_ngp_charge_jump(
    g::FourierGrid{1,T},
    electric_before::AbstractVector{T},
    species::AbstractVector{<:ParticleSet{1,T}},
    owners,
    crossings,
    mobile,
    background_charge,
    neutralize,
    charge_atol,
    field_atol,
    rtol,
    meter,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() ||
        throw(ArgumentError("planar NGP events require nearest rounding and gradual underflow"))
    axes(mobile, 1) == Base.OneTo(length(species)) ||
        throw(DimensionMismatch("planar NGP mobility rows differ from the particle inventory"))
    background = _require_finite_real("planar NGP event background", background_charge, T)
    _empic1d_ngp_charge_visits!(meter, species, length(crossings))
    inventory = _empic1d_ngp_inventory(species, owners, g, background)
    following = map(copy, inventory.nodes)
    delta = fill(zero(Rational{BigInt}), only(g.n))
    moved = Set{Tuple{Int,Int}}()
    events = _EMPIC1DNGPCrossing[]
    for row in crossings
        crossing = _empic1d_ngp_crossing!(
            following,
            delta,
            moved,
            row,
            species,
            mobile,
            g,
            inventory.spacing,
        )
        push!(events, crossing)
    end
    sort!(events; by = row -> (row.population, row.particle))
    iszero(sum(delta)) || error("planar NGP event changed ideal total charge")
    target = neutralize ? zero(Rational{BigInt}) : sum(inventory.charge)
    rho0 = _empic1d_ngp_materialize(T, inventory.charge, target)
    rho1 = _empic1d_ngp_materialize(T, inventory.charge + delta, target)
    jump =
        _empic1d_charge_jump(g, electric_before, rho0, rho1, charge_atol, field_atol, rtol, meter)
    return merge(
        jump,
        (
            owners_before = inventory.nodes,
            owners_after = following,
            crossings = events,
            ideal_charge_delta = delta,
        ),
    )
end

include("empic_ngp_localization.jl")

# ---------------------------------------------------------------- dimension-parametric EM PIC




"""
    EMPIC(g, Nparticles; n0=1.0, c=5.0, shape=CIC(), relativistic=false,
          mobile=false, mi=1836.0, n_sub=1)

Dimension-parametric periodic electromagnetic PIC on `FourierGrid{D}` for
`D = 1, 2, 3`. Electrons are kinetic (`q=-1`, `m=1`) with either a uniform
immobile positive background of density `n0` or, when `mobile=true`, a second
kinetic ion species (`q=+1`) supplied to [`init_empic!`](@ref) and
[`step_empic!`](@ref). Fields are collocated spectral arrays with `E` and `B`
stored as 3-component tuples. `n_sub` (≥1) splits each full step into electron
and Maxwell substeps of `dt/n_sub`. Mobile ions receive one velocity kick per
full step and drift during every electron substep, contributing charge and
current at each substep's actual positions and midpoints.

The mover uses a leapfrog Maxwell update (here `dt` is the electron substep):
`B^{n} = B^{n-1/2} - (dt/2) curl(E^n)` for the particle push,
`B^{n+1/2} = B^{n-1/2} - dt curl(E^n)`, and
`E^{n+1} = E^n + dt(c^2 curl(B^{n+1/2}) - J^{n+1/2})`.
The midpoint particle current is spectrally corrected only in its longitudinal
component so that `Δρ/dt + div(J) = 0` holds to roundoff on the represented
Fourier modes; the pure-Nyquist mode combinations (`k² = 0` but not DC), which
are outside the spectral operators' range, are zeroed in all components.
"""
mutable struct EMPIC{D,T,G,SH<:ShapeFunction,W<:Union{Nothing,_EMPICCollectionWork{D,T}}}
    g::G
    n0::T
    c::T
    shape::SH
    relativistic::Bool
    mobile::Bool
    mi::T
    n_sub::Int
    E::NTuple{3,Array{T,D}}
    B::NTuple{3,Array{T,D}}
    Bc::NTuple{3,Array{T,D}}
    J::NTuple{3,Array{T,D}}
    Jraw::NTuple{3,Array{T,D}}
    rho_n::Array{T,D}
    rho_np1::Array{T,D}
    ne::Array{T,D}
    curlE::NTuple{3,Array{T,D}}
    curlB::NTuple{3,Array{T,D}}
    Ep::NTuple{3,Vector{T}}
    Bp::NTuple{3,Vector{T}}
    mide::NTuple{D,Vector{T}}
    worke::Vector{T}
    Epi::NTuple{3,Vector{T}}
    Bpi::NTuple{3,Vector{T}}
    midi::NTuple{D,Vector{T}}
    worki::Vector{T}
    time::Base.RefValue{T}
    step::Base.RefValue{Int}
    last_dt::Base.RefValue{T}       # preceding full external step (legacy ion drift interval)
    last_sub_dt::Base.RefValue{T}   # preceding fast field/mobile-collection interval
    transaction::Union{Nothing,_EMPICTransaction{D,T}}
    collection::W
end

function EMPIC(
    g::FourierGrid{D,T},
    Nparticles::Integer;
    n0 = 1.0,
    c = 5.0,
    shape::ShapeFunction = CIC(),
    relativistic::Bool = false,
    mobile::Bool = false,
    mi = 1836.0,
    n_sub::Integer = 1,
) where {D,T}
    1 <= D <= 3 || throw(ArgumentError("EMPIC supports D = 1, 2, or 3"))
    n_sub >= 1 || throw(ArgumentError("n_sub must be ≥ 1"))
    Np = _particle_length(Nparticles)
    n0T = _require_finite_nonnegative_real("n0", n0, T)
    cT = _require_finite_positive_real("c", c, T)
    miT = _require_finite_positive_real("mi", mi, T)
    return _new_empic_state(g, Np, n0T, cT, shape, relativistic, mobile, miT, Int(n_sub), nothing)
end

function _new_empic_state(
    g::FourierGrid{D,T},
    Np,
    n0T,
    cT,
    shape,
    relativistic,
    mobile,
    miT,
    n_sub,
    collection::W,
) where {D,T,W<:Union{Nothing,_EMPICCollectionWork{D,T}}}
    grid_tuple() = ntuple(_ -> zeros(T, g.n), 3)
    particle_tuple() = ntuple(_ -> zeros(T, Np), 3)
    midpoint_tuple() = ntuple(_ -> zeros(T, Np), D)
    return EMPIC{D,T,typeof(g),typeof(shape),W}(
        g,
        n0T,
        cT,
        shape,
        relativistic,
        mobile,
        miT,
        Int(n_sub),
        grid_tuple(),
        grid_tuple(),
        grid_tuple(),
        grid_tuple(),
        grid_tuple(),
        zeros(T, g.n),
        zeros(T, g.n),
        zeros(T, g.n),
        grid_tuple(),
        grid_tuple(),
        particle_tuple(),
        particle_tuple(),
        midpoint_tuple(),
        zeros(T, Np),
        ntuple(_ -> T[], 3),
        ntuple(_ -> T[], 3),
        ntuple(_ -> T[], D),
        T[],
        Ref(zero(T)),
        Ref(0),
        Ref(zero(T)),
        Ref(zero(T)),
        nothing,
        collection,
    )
end

@inline function _ensure_empic_ion_buffers!(es::EMPIC{D,T}, ni::Integer) where {D,T}
    ni >= 0 || throw(ArgumentError("ion particle count must be nonnegative"))
    for c = 1:3
        resize!(es.Epi[c], ni)
        resize!(es.Bpi[c], ni)
    end
    for d = 1:D
        resize!(es.midi[d], ni)
    end
    resize!(es.worki, ni)
    return es
end

# Electron gather buffers are sized to Np at construction; re-size them to the current electron
# count each step so a growing electron population (e.g. ionize_mcc! secondaries) composes with
# the push, symmetric with the ion buffers above. resize! to the same length is a no-op.
@inline function _ensure_empic_electron_buffers!(es::EMPIC{D,T}, ne::Integer) where {D,T}
    ne >= 0 || throw(ArgumentError("electron particle count must be nonnegative"))
    for c = 1:3
        resize!(es.Ep[c], ne)
        resize!(es.Bp[c], ne)
    end
    for d = 1:D
        resize!(es.mide[d], ne)
    end
    resize!(es.worke, ne)
    return es
end

function _enforce_gauss!(es::EMPIC, meter = nothing)
    return _empic_gauss!(es.E, es.rho_n, es.g, meter)
end

function _em_projection_input!(work, input, bounds)
    axes(input) == axes(work) || throw(DimensionMismatch("EMPIC projection grid axes differ"))
    sensitive = false
    @inbounds for I in eachindex(work)
        value = input[I]
        work[I] = value
        sensitive |= _em_density_transform_lost_range(value, bounds)
    end
    return sensitive
end

# Repair a lost uniform mode after longitudinal projection. A correction
# of size d shifts every cell by d/N. Each retained coefficient divided
# by N is bounded by the largest physical component. Keep ordinary FFT
# rounding if this change is within one epsilon of that lower bound.
function _empic_restore_dc!(wave, dc, value::T) where {T}
    difference = abs(real(wave[dc]) - value)
    iszero(difference) && return nothing
    for mode in wave
        difference <= eps(T) * max(abs(real(mode)), abs(imag(mode))) && return nothing
    end
    wave[dc] = value
    return nothing
end

# Subtract only in FFT scratch. Keep both the deposited current and the
# original inputs of the range-recovery path intact.
function _empic_projection_input!(buffer, raw, d, projection)
    shift = projection[d].shift
    isempty(shift) && return raw
    for I in CartesianIndices(raw)
        buffer[I] = raw[I] - shift[I[d]]
    end
    return buffer
end

function _spectral_divergence_project!(
    F::NTuple{3,Array{T,D}},
    source,
    g::FourierGrid{D,T},
    meter = nothing;
    projection = nothing,
) where {D,T}
    srchat = g.sbuf
    bounds = _em_density_transform_bounds(T, length(srchat))
    recover_range = _empic_extended_range(meter)
    components = recover_range ? D : 3
    forward_sensitive = if source === nothing
        fill!(srchat, zero(Complex{T}))
        false
    elseif recover_range
        _em_projection_input!(srchat, source, bounds)
    else
        srchat .= source
        false
    end
    buffers = (g.cbuf, g.tbuf, g.abuf)
    for d = 1:components
        if recover_range
            forward_sensitive |= _em_projection_input!(buffers[d], F[d], bounds)
        else
            buffers[d] .= F[d]
        end
    end
    if forward_sensitive
        recovered = _em_range_projected_fields(F, source, g, meter)
        if recovered !== nothing
            foreach(copyto!, ntuple(d -> F[d], Val(D)), recovered)
            return F
        end
    end
    if source !== nothing
        _empic_fft_charge!(meter, 1)
        g.plan * srchat
    end
    for d = 1:components
        projection === nothing || _empic_projection_input!(buffers[d], F[d], d, projection)
        _empic_fft_charge!(meter, 1)
        g.plan * buffers[d]
    end
    inverse_sensitive = false
    stable = _empic_stable_projection(meter) ? Val(true) : Val(false)
    @inbounds for I in CartesianIndices(srchat)
        k = _spectral_wavevector(g, I)
        if !_spectral_mode_is_null(k)
            inverse_sensitive |= recover_range && _em_transform_sensitive(srchat[I], bounds)
            original = ntuple(d -> buffers[d][I], Val(D))
            corrected = _spectral_project_mode(original, k, srchat[I], one(T), stable)
            for d = 1:D
                buffers[d][I] = corrected[d]
            end
        end
        if recover_range
            for d = 1:D
                inverse_sensitive |= _em_transform_sensitive(buffers[d][I], bounds)
            end
        end
    end
    if inverse_sensitive && !forward_sensitive
        recovered = _em_range_projected_fields(F, source, g, meter)
        if recovered !== nothing
            foreach(copyto!, ntuple(d -> F[d], Val(D)), recovered)
            return F
        end
    end
    for d = 1:components
        _empic_fft_charge!(meter, 1)
        projection === nothing ||
            _empic_restore_dc!(buffers[d], 1, _from_exact(T, projection[d].dc))
        g.iplan * buffers[d]
        F[d] .= real.(buffers[d])
    end
    return F
end

_empic_gauss!(E, rho_n, g::FourierGrid, meter = nothing) =
    _spectral_divergence_project!(E, rho_n, g, meter)

function _charge_density!(
    rho::Array{T,D},
    ne::Array{T,D},
    es::EMPIC{D,T},
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}},
) where {D,T}
    return _empic_charge_density!(rho, ne, es, e, ions)
end

function _add_species_current!(
    J::NTuple{3,Array{T,D}},
    es::EMPIC{D,T},
    s::ParticleSet{D,T},
    work::Vector{T},
    scratch::Array{T,D},
    accumulate::Bool,
) where {D,T}
    return _empic_add_species_current!(J, s, work, scratch, es.g, es.shape, accumulate)
end

function _empic_add_species_current!(
    J::NTuple{3,Array{T,D}},
    s::ParticleSet{D,T},
    work::Vector{T},
    scratch::Array{T,D},
    g::FourierGrid{D,T},
    shape,
    accumulate::Bool,
) where {D,T}
    length(work) == nparticles(s) ||
        throw(DimensionMismatch("current work length must equal particle count"))
    return ntuple(Val(3)) do c
        @. work = s.weight * s.v[c]
        _validate_deposition_inputs(scratch, s, work, g)
        factors = (s.weight, s.v[c])
        state = _deposit_scalar_kernel!(scratch, s, factors, g, shape, Val(true))
        return _finish_moment!(
            J[c],
            scratch,
            s,
            factors,
            g,
            shape,
            s.q,
            state,
            Val(:prescale),
            accumulate,
        )
    end
end

@inline function _swap_positions_with_midpoints!(
    s::ParticleSet{D,T},
    mid::NTuple{D,Vector{T}},
) where {D,T}
    for d = 1:D
        length(mid[d]) == length(s.x[d]) ||
            throw(DimensionMismatch("midpoint buffer length must equal particle count"))
    end
    @inbounds for d = 1:D
        x = s.x[d]
        xm = mid[d]
        for p in eachindex(x)
            tmp = x[p]
            x[p] = xm[p]
            xm[p] = tmp
        end
    end
    return s
end

function _deposit_current_at_midpoints!(
    es::EMPIC{D,T},
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}},
) where {D,T}
    if T <: _IEEEFloat && es.shape isa Union{NGP,CIC,TSC,PCS}
        species = _empic_scalar_midpoints(es, e, ions, es.mide, es.midi)
        return _empic_signed_current!(es.Jraw, es.J, es.curlB, species, es.g, es.shape, (1, 2, 3))
    end
    _swap_positions_with_midpoints!(e, es.mide)
    electron = try
        _add_species_current!(es.Jraw, es, e, es.worke, es.ne, false)
    finally
        _swap_positions_with_midpoints!(e, es.mide)
    end
    if es.mobile && ions !== nothing
        _swap_positions_with_midpoints!(ions, es.midi)
        ion = try
            _add_species_current!(es.Jraw, es, ions, es.worki, es.ne, true)
        finally
            _swap_positions_with_midpoints!(ions, es.midi)
        end
        for c = 1:3
            _combine_midpoint_current!(
                es.Jraw[c],
                es,
                e,
                ions,
                es.mide,
                es.midi,
                c,
                electron[c],
                ion[c],
            )
        end
    end
    return es.Jraw
end

@inline _empic_current_projection(original, k, source, dt, stable) =
    _spectral_project_mode(original, k, source, dt, stable)

@inline function _empic_current_projection(original, k, source, dt::Rational{BigInt}, stable)
    return _spectral_exact_projected_coefficients(original, map(_exact_rational, k), source, dt)
end

# Current projection and all-zero effective-wavevector policy share one owner.
function _empic_current_mode!(buffers, k, delta, dt, I, dc, stable = Val(true))
    D = length(k)
    if !_spectral_mode_is_null(k)
        original = ntuple(d -> buffers[d][I], Val(D))
        corrected = _empic_current_projection(original, k, -delta[I], dt, stable)
        for d = 1:D
            buffers[d][I] = corrected[d]
        end
        return true
    elseif I != dc
        # All-zero k covers the true DC mode AND every pure DC/Nyquist index
        # combination (kvec zeros the per-axis Nyquist entry). Only DC is
        # physical (net current, kept from the raw deposit). The Nyquist
        # combinations are structurally outside the spectral operators'
        # range: every derivative vanishes there, so raw deposition noise
        # would integrate into E as an undamped random walk (a growing
        # grid-Nyquist sawtooth felt by particles through the gather).
        # Zero ALL current components there, exactly as _esirkepov_Jx!
        # (longitudinal) and _deposit_Jy_at_midpoints! (transverse) do in
        # EMPIC1D. Mixed modes (e.g. Nyquist in x with k_y ≠ 0)
        # are deliberately left alone: the axis-Nyquist J component there
        # is transverse to the effective wavevector — raw, like every
        # transverse current — and the curl coupling on the remaining axes
        # gives E a restoring term, so it stays bounded (verified in 2D:
        # no secular (Nyq_x,k_y) growth over 500 steps, unlike the
        # pre-fix pure-Nyquist modes, which grew without bound).
        for c = 1:3
            buffers[c][I] = zero(eltype(buffers[c]))
        end
    end
    return false
end

function _correct_current_continuity!(es::EMPIC{D,T}, dt::T) where {D,T}
    return _empic_correct_current!(es.J, es.Jraw, es.rho_n, es.rho_np1, es.g, dt)
end

@inline _em_transform_sensitive(value::Complex, bounds) =
    _em_density_transform_lost_range(real(value), bounds) ||
    _em_density_transform_lost_range(imag(value), bounds)

@inline function _em_longitudinal_transform_sensitive(source, result, bounds)
    return _em_transform_sensitive(source, bounds) ||
           _em_transform_sensitive(result, bounds) ||
           _em_longitudinal_zero_lost(source, result)
end

@inline function _em_longitudinal_zero_lost(source, result)
    return (iszero(real(result)) && !iszero(imag(source))) ||
           (iszero(imag(result)) && !iszero(real(source)))
end

@inline function _em_density_difference_sensitive(opening, following, difference, bounds)
    return _em_density_transform_lost_range(difference, bounds) || (
        !iszero(difference) && (
            _em_density_transform_lost_range(opening, bounds) ||
            _em_density_transform_lost_range(following, bounds)
        )
    )
end

@inline function _empic_current_odd_denominator(value::Rational{BigInt})
    divisor = denominator(value)
    return divisor >> trailing_zeros(divisor)
end

function _empic_current_inverse_factor(modes, width::Int)
    largest = BigInt(1)
    for mode in modes, value in (real(mode), imag(mode))
        factor = _empic_current_odd_denominator(value)
        factor > largest && (largest = factor)
    end
    isone(largest) && return largest
    common = largest
    limit = nothing
    for mode in modes, value in (real(mode), imag(mode))
        factor = _empic_current_odd_denominator(value)
        iszero(rem(common, factor)) && continue
        # Odd scaling preserves the least binary place. This bound adds at
        # most one band to the exponent window of scaling by the largest.
        if limit === nothing
            limit = largest << width
        end
        multiplier = div(factor, gcd(common, factor))
        common <= div(limit, multiplier) || return nothing
        common *= multiplier
    end
    return common
end

function _em_null_periods(g)
    return map(g.n, g.kvec) do n, wavevector
        iseven(n) && iszero(wavevector[n÷2+1]) ? 2 : 1
    end
end

@inline _em_null_index(I, periods) = CartesianIndex(map(mod1, Tuple(I), periods))

function _em_center_null_modes!(values, periods)
    # One anchor per parity class spans the excluded DC/Nyquist subspace.
    # The componentwise midrange minimizes the largest centered magnitude
    # in its class. All coefficients remain dyadic.
    lower = map(I -> values[I], CartesianIndices(periods))
    upper = copy(lower)
    @inbounds for I in CartesianIndices(values)
        index = _em_null_index(I, periods)
        value = values[I]
        lo, hi = lower[index], upper[index]
        lower[index] = complex(min(real(value), real(lo)), min(imag(value), imag(lo)))
        upper[index] = complex(max(real(value), real(hi)), max(imag(value), imag(hi)))
    end
    midrange = map((lo, hi) -> (lo + hi) / 2, lower, upper)
    if any(!iszero, midrange)
        @inbounds for I in CartesianIndices(values)
            values[I] -= midrange[_em_null_index(I, periods)]
        end
    end
    return values
end

function _em_range_forward!(
    values::Array{Complex{Rational{BigInt}},D},
    g::FourierGrid{D,T},
    meter,
    divisor = one(T),
) where {D,T}
    # The caller owns the excluded coefficients. Centering keeps a large
    # background out of the FFT butterflies without changing the active
    # modes. The older metered route retains its original forward inputs.
    periods = _em_null_periods(g)
    for I in CartesianIndices(values)
        if values[I] != values[_em_null_index(I, periods)]
            _empic_extended_range(meter) && _em_center_null_modes!(values, periods)
            if _em_wide_grid(g, meter)
                gain = divisor === nothing ? 0 : _em_transform_gain(g, divisor, true)
                return _em_wide_transform(values, T, gain, false, meter)
            end
            return _em_dyadic_transform(values, g, false, meter)
        end
    end
    return fill!(values, zero(eltype(values)))
end

function _em_null_means(values, g)
    periods = _em_null_periods(g)
    totals = fill(zero(Rational{BigInt}), periods)
    @inbounds for I in CartesianIndices(values)
        totals[_em_null_index(I, periods)] += real(values[I])
    end
    count = div(length(values), length(totals))
    return map(total -> total / count, totals)
end

function _em_range_inverse!(modes, g::FourierGrid{D,T}, meter, null = nothing) where {D,T}
    count = length(modes)
    indices = CartesianIndices(modes)
    dc = first(indices)
    if all(I -> I == dc || iszero(modes[I]), indices)
        mean = real(modes[dc]) / count
        null === nothing && return fill(_from_exact(T, mean), size(modes))
        return map(I -> _from_exact(T, mean + null[_em_null_index(I, size(null))]), indices)
    end
    if _em_wide_grid(g, meter)
        spatial = _em_wide_transform(modes, T, 0, true, meter)
        return map(indices) do I
            value = real(spatial[I])
            null === nothing || (value += null[_em_null_index(I, size(null))])
            _from_exact(T, value)
        end
    end

    common = _empic_current_inverse_factor(modes, _em_dyadic_band_width(T, count))
    normalizer = BigInt(count)
    if common === nothing
        # An unbounded odd LCM can grow with the number of modes. Cut each
        # component on a dyadic lattice instead. The normalized inverse is
        # an average of unit-magnitude rotations, so the cutoff contributes
        # less than sqrt(2)/8 of the smallest subnormal to every output.
        quantum = _exact_rational(nextfloat(zero(T))) / 8
        @inbounds for I in eachindex(modes)
            value = conj(modes[I])
            digits = map((real(value), imag(value))) do component
                scaled = component / quantum
                div(numerator(scaled), denominator(scaled)) * quantum
            end
            modes[I] = complex(digits...)
        end
    else
        if isone(common)
            @inbounds for I in eachindex(modes)
                modes[I] = conj(modes[I])
            end
        else
            @inbounds for I in eachindex(modes)
                modes[I] = common * conj(modes[I])
            end
        end
        normalizer *= common
    end
    # A forward transform of the conjugate gives the unnormalized inverse
    # up to output conjugation. Round only after the accumulated real sum
    # has been normalized.
    spatial = _em_dyadic_transform(modes, g, false, meter)
    if null === nothing
        return map(value -> _from_exact(T, real(value) / normalizer), spatial)
    end
    return map(indices) do I
        offset = null[_em_null_index(I, size(null))]
        _from_exact(T, offset + real(spatial[I]) / normalizer)
    end
end

function _em_range_poisson(
    source,
    g::FourierGrid{D},
    meter;
    negate::Bool = false,
    null_modes = nothing,
) where {D}
    all(isfinite, source) && all(k -> all(isfinite, k), g.kvec) || return nothing
    # A uniform background belongs to DC. On the scaled path, omit it before
    # the transform and set DC to zero with the other excluded modes.
    input = map(value -> complex(_exact_rational(negate ? -value : value)), source)
    modes = _em_range_forward!(input, g, meter)
    field = ntuple(_ -> similar(modes), Val(D))
    zero_mode = ntuple(_ -> zero(eltype(modes)), Val(D))
    unit = one(Rational{BigInt})
    @inbounds for I in CartesianIndices(modes)
        k = _spectral_wavevector(g, I)
        corrected = if _spectral_mode_is_null(k)
            zero_mode
        else
            _spectral_exact_projected_coefficients(zero_mode, map(_exact_rational, k), modes[I], unit)
        end
        for d = 1:D
            field[d][I] = corrected[d]
        end
    end
    return map(a -> _em_range_inverse!(a, g, meter, null_modes), field)
end

function _em_range_projected_fields(F, source, g::FourierGrid{D}, meter) where {D}
    (source === nothing || all(isfinite, source)) &&
        all(d -> all(isfinite, F[d]), 1:D) &&
        all(k -> all(isfinite, k), g.kvec) || return nothing
    srchat = if source === nothing
        nothing
    else
        input = map(value -> complex(_exact_rational(value)), source)
        _em_range_forward!(input, g, meter)
    end
    input = ntuple(d -> map(value -> complex(_exact_rational(value)), F[d]), Val(D))
    null_modes = map(a -> _em_null_means(a, g), input)
    field = map(a -> _em_range_forward!(a, g, meter, nothing), input)
    zero_mode = ntuple(_ -> zero(eltype(field[1])), Val(D))
    unit = one(Rational{BigInt})
    @inbounds for I in CartesianIndices(field[1])
        k = _spectral_wavevector(g, I)
        corrected = if _spectral_mode_is_null(k)
            zero_mode
        else
            original = ntuple(d -> field[d][I], Val(D))
            rhs = srchat === nothing ? zero(eltype(field[1])) : srchat[I]
            _spectral_exact_projected_coefficients(original, map(_exact_rational, k), rhs, unit)
        end
        for d = 1:D
            field[d][I] = corrected[d]
        end
    end
    return map(field, null_modes) do modes, mean
        _em_range_inverse!(modes, g, meter, mean)
    end
end

function _empic1d_range_current(rho_n, rho_np1, g::FourierGrid{1}, Jx0, dt, meter)
    isfinite(Jx0) &&
        isfinite(dt) &&
        !iszero(dt) &&
        all(isfinite, rho_n) &&
        all(isfinite, rho_np1) &&
        all(isfinite, only(g.kvec)) || return nothing
    delta = map(rho_np1, rho_n) do following, opening
        complex(_exact_rational(following) - _exact_rational(opening))
    end
    modes = _em_range_forward!(delta, g, meter, dt)
    k = only(g.kvec)
    exact_dt = _exact_rational(dt)
    @inbounds for i in eachindex(modes)
        modes[i] = if iszero(k[i])
            zero(eltype(modes))
        else
            im * modes[i] / (exact_dt * _exact_rational(k[i]))
        end
    end
    modes[1] = complex(_exact_rational(Jx0) * length(modes))
    return _em_range_inverse!(modes, g, meter)
end

function _empic_balanced_current(Jraw, rho_n, rho_np1, g::FourierGrid, dt, meter)
    isfinite(dt) &&
        !iszero(dt) &&
        all(isfinite, rho_n) &&
        all(isfinite, rho_np1) &&
        all(a -> all(isfinite, a), Jraw) &&
        all(k -> all(isfinite, k), g.kvec) || return nothing
    delta = map(rho_np1, rho_n) do following, opening
        complex(_exact_rational(following) - _exact_rational(opening))
    end
    density = _em_range_forward!(delta, g, meter, dt)
    currents = map(Jraw) do raw
        input = map(value -> complex(_exact_rational(value)), raw)
        _em_range_forward!(input, g, meter, nothing)
    end
    divisor = _exact_rational(dt)
    dc = first(CartesianIndices(density))
    for c = 1:3
        # The true DC coefficient is the exact sum of the original raw current.
        currents[c][dc] = complex(sum(_exact_rational, Jraw[c]; init = zero(Rational{BigInt})))
    end
    @inbounds for I in CartesianIndices(density)
        # The exact projector is homogeneous in the four input coefficients.
        # Include the transverse components even in D<3 because non-DC null
        # modes must clear all three currents.
        iszero(density[I]) &&
            iszero(currents[1][I]) &&
            iszero(currents[2][I]) &&
            iszero(currents[3][I]) &&
            continue
        k = _spectral_wavevector(g, I)
        _empic_current_mode!(currents, k, density, divisor, I, dc)
    end

    if !_empic_extended_range(meter)
        width = _em_dyadic_band_width(eltype(first(Jraw)), length(density))
        any(modes -> _empic_current_inverse_factor(modes, width) === nothing, currents) &&
            return nothing
    end
    return map(modes -> _em_range_inverse!(modes, g, meter), currents)
end

function _empic_correct_current!(
    J,
    Jraw,
    rho_n,
    rho_np1,
    g::FourierGrid{D,T},
    dt::T,
    meter = nothing;
    projection = nothing,
) where {D,T}
    buffers = (g.cbuf, g.tbuf, g.abuf)
    delta = g.sbuf
    bounds = _em_density_transform_bounds(T, length(delta))
    # On an odd implicit grid, the gradient has no component outside
    # the spatial axes. A transform round trip can change an exactly
    # transverse current and its work even though no mode needs editing.
    # Explicit grids keep their original non-DC null-mode policy.
    components = projection === nothing ? 3 : D
    for c = (components+1):3
        copyto!(J[c], Jraw[c])
    end
    forward_sensitive = false
    for c = 1:components
        @inbounds for I in eachindex(buffers[c], Jraw[c])
            value = Jraw[c][I]
            buffers[c][I] = value
            forward_sensitive |= _em_density_transform_lost_range(value, bounds)
        end
    end
    @inbounds for I in CartesianIndices(delta)
        opening, following = rho_n[I], rho_np1[I]
        difference = following - opening
        delta[I] = Complex{T}(difference)
        forward_sensitive |=
            _em_density_difference_sensitive(opening, following, difference, bounds)
    end
    if forward_sensitive
        recovered = _empic_balanced_current(Jraw, rho_n, rho_np1, g, dt, meter)
        if recovered !== nothing
            for c = 1:components
                copyto!(J[c], recovered[c])
            end
            return J
        end
    end
    for c = 1:components
        projection === nothing || _empic_projection_input!(buffers[c], Jraw[c], c, projection)
        _empic_fft_charge!(meter, 1)
        g.plan * buffers[c]
    end
    _empic_fft_charge!(meter, 1)
    g.plan * delta
    dc = first(CartesianIndices(delta))          # the true k=0 mode (all indices 1)
    inverse_sensitive = false
    stable = _empic_stable_projection(meter) ? Val(true) : Val(false)
    @inbounds for I in CartesianIndices(delta)
        k = _spectral_wavevector(g, I)
        if _empic_current_mode!(buffers, k, delta, dt, I, dc, stable)
            inverse_sensitive |=
                _empic_extended_range(meter) && _em_transform_sensitive(delta[I], bounds)
        end
        for c = 1:components
            inverse_sensitive |= _em_transform_sensitive(buffers[c][I], bounds)
        end
    end
    if inverse_sensitive && !forward_sensitive
        recovered = _empic_balanced_current(Jraw, rho_n, rho_np1, g, dt, meter)
        if recovered !== nothing
            for c = 1:components
                copyto!(J[c], recovered[c])
            end
            return J
        end
    end
    for c = 1:components
        _empic_fft_charge!(meter, 1)
        projection === nothing ||
            _empic_restore_dc!(buffers[c], dc, _from_exact(T, projection[c].dc))
        g.iplan * buffers[c]
    end
    for c = 1:components
        J[c] .= real.(buffers[c])
    end
    return J
end

@inline function _push_empic_velocities!(
    s::ParticleSet{D,T},
    Ep::NTuple{3,Vector{T}},
    Bp::NTuple{3,Vector{T}},
    dt::T,
    relativistic::Bool,
    speed::T,
) where {D,T}
    factor = _validated_boris_factor(s)
    relativistic && return _empic_kicks!(s, Ep, Bp, factor, dt, speed, Val(true), Val(true))
    h = _boris_native_factor(factor) * dt / 2
    scales = _boris_batch_scales(s.v, Ep, Bp, h, eachindex(s.weight))
    certified = first(_boris_batch_admission(s, h, factor, dt, scales...))
    certified ? _empic_kicks!(s, Ep, Bp, factor, dt, speed, Val(false), Val(false)) :
    _empic_kicks!(s, Ep, Bp, factor, dt, speed, Val(false), Val(true))
    return s
end

@inline function _push_velocities!(
    es::EMPIC{D,T},
    s::ParticleSet{D,T},
    Ep::NTuple{3,Vector{T}},
    Bp::NTuple{3,Vector{T}},
    dt::T,
) where {D,T}
    return _push_empic_velocities!(s, Ep, Bp, dt, es.relativistic, es.c)
end

@inline function _drift_record_mid!(
    s::ParticleSet{D,T},
    mid::NTuple{D,Vector{T}},
    dt::T,
    L::NTuple{D,T},
) where {D,T}
    indices = eachindex(s.weight)
    xmax = _coordinate_batch_max(s.x, T)
    vmax = _coordinate_batch_max(ntuple(d -> s.v[d], Val(D)), T)
    if _coordinate_batch_certified(s, xmax, dt, vmax)
        _drift_record_mid_loops!(s, mid, dt, L, Val(false))
    else
        _drift_record_mid_loops!(s, mid, dt, L, Val(true))
    end
    return s
end

@inline function _drift_record_mid_loops!(
    s::ParticleSet{D,T},
    mid::NTuple{D,Vector{T}},
    dt::T,
    L::NTuple{D,T},
    guard::Val,
) where {D,T}
    @inbounds for d = 1:D
        x = s.x[d]
        v = s.v[d]
        xm = mid[d]
        length(xm) == length(x) ||
            throw(DimensionMismatch("midpoint buffer length must equal particle count"))
        for p in eachindex(x)
            xmid = _coordinate_eval(guard, x[p], v[p], dt / 2)
            x[p] = _coordinate_eval(guard, x[p], v[p], dt)
            xm[p] = mod(xmid, L[d])
        end
    end
    return s
end

"""
    init_empic!(es::EMPIC, electrons[, ions])

Initialize a dimension-parametric EM PIC state. Existing transverse electric
field content is preserved; only the longitudinal component is corrected so
`div(E) = rho` for the loaded particles. `B` keeps the caller-provided initial
values.
"""
function init_empic!(
    es::EMPIC{D,T},
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}} = nothing,
) where {D,T}
    _require_scalar_empic(es)
    _require_empic_electrons(e)
    if es.mobile
        ions === nothing &&
            throw(ArgumentError("mobile=true requires an ion ParticleSet in init_empic!"))
        _require_empic_ions(ions, es.mi)
    end
    if es.relativistic
        _require_subluminal_velocities(e, es.c, "init_empic!")
        es.mobile && _require_subluminal_velocities(ions, es.c, "init_empic! ion species")
    end
    _ensure_empic_electron_buffers!(es, nparticles(e))
    es.mobile && _ensure_empic_ion_buffers!(es, nparticles(ions))
    _charge_density!(es.rho_n, es.ne, es, e, ions)
    _enforce_gauss!(es)
    es.time[] = zero(T)                 # (re)start at t=0; step==0 triggers leapfrog priming
    es.step[] = 0
    es.last_dt[] = zero(T)
    es.last_sub_dt[] = zero(T)
    return es
end

function _empic_prime_magnetic!(es::EMPIC{D,T}, g0, dt_e) where {D,T}
    electric_parts = _em_curl_parts!(es.curlE, es.E, g0)
    for c = 1:3
        parts = electric_parts === nothing ? nothing : electric_parts[c]
        _em_magnetic_update!(es.B[c], es.B[c], es.curlE[c], parts, dt_e, zero(T), true)
    end
    return es
end

# Particles rest between two substeps, so a later substep opens with the charge that the one
# before it left. A caller may have edited the particles before the first substep.
function _opening_charge_density!(es::Union{EMPIC,EMPIC1D}, e, ions, first_substep::Bool)
    first_substep || return copyto!(es.rho_n, es.rho_np1)
    return _charge_density!(es.rho_n, es.ne, es, e, ions)
end

# Shared Maxwell owners; particle population scheduling does not alter these
# centering and complete-expression field-update operations.
function _empic_center_magnetic!(es::EMPIC{D,T}, g, dt_previous) where {D,T}
    return _empic_center_magnetic!(es.Bc, es.curlE, es.B, es.E, g, dt_previous)
end

function _empic_center_magnetic!(centered, curlE, B, E, g, dt_previous::T) where {T}
    electric_parts = _em_curl_parts!(curlE, E, g)
    for c = 1:3
        parts = electric_parts === nothing ? nothing : electric_parts[c]
        _em_magnetic_update!(centered[c], B[c], curlE[c], parts, dt_previous, zero(T))
    end

    return electric_parts
end

function _empic_update_fields!(es::EMPIC{D,T}, g, c2, electric_parts, dt_previous, dt) where {D,T}
    for c = 1:3
        parts = electric_parts === nothing ? nothing : electric_parts[c]
        _em_magnetic_update!(es.B[c], es.B[c], es.curlE[c], parts, dt_previous, dt)
    end
    magnetic_parts = _em_curl_parts!(es.curlB, es.B, g)
    _empic_electric_update!(es.E, es.curlB, es.J, es.c, dt, c2, magnetic_parts)
    return es
end

# Complete electric rows shared by serial and actual-pencil EM states.
function _empic_electric_update!(E, curlB, J, speed, dt::T, c2, magnetic_parts) where {T}
    exact_coefficients = nothing
    @inbounds for c = 1:3, I in eachindex(E[c])
        old_E, derivative, current = E[c][I], curlB[c][I], J[c][I]
        magnetic = c2 * derivative
        forcing = magnetic - current
        increment = dt * forcing
        candidate = old_E + increment
        if (
               magnetic_parts !== nothing ||
               _em_update_lost_range(c2, derivative, magnetic, forcing, increment, candidate)
           ) &&
           isfinite(old_E) &&
           (magnetic_parts !== nothing || isfinite(derivative)) &&
           isfinite(current)
            if exact_coefficients === nothing
                exact_coefficients = _em_exact_update_coefficients(speed, dt)
            end
            exact_derivative =
                magnetic_parts === nothing ? _exact_rational(derivative) :
                _em_exact_derivative(magnetic_parts[c], I)
            candidate =
                _em_exact_electric_update(old_E, exact_derivative, current, exact_coefficients)
        end
        E[c][I] = candidate
    end
    return E
end

function _substep_empic!(
    es::EMPIC{D,T},
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}},
    dt::T,
    dt_previous::T,
    first_substep::Bool,
    dt_ion_push::T,
) where {D,T}
    g = es.g
    c2 = es.c * es.c
    kick_dt = dt_previous / 2 + dt / 2
    _opening_charge_density!(es, e, ions, first_substep)

    electric_parts = _empic_center_magnetic!(es, g, dt_previous)

    gather_vector!(es.Ep, es.E, e, g, es.shape)
    gather_vector!(es.Bp, es.Bc, e, g, es.shape)
    _push_velocities!(es, e, es.Ep, es.Bp, kick_dt)
    _drift_record_mid!(e, es.mide, dt, g.L)
    apply_periodic!(e, ntuple(_ -> zero(T), D), g.L)

    if es.mobile && ions !== nothing
        if first_substep
            gather_vector!(es.Epi, es.E, ions, g, es.shape)
            gather_vector!(es.Bpi, es.Bc, ions, g, es.shape)
            _push_velocities!(es, ions, es.Epi, es.Bpi, dt_ion_push)
        end
        # Both species must drift and deposit at every fast substep, even when
        # the ion velocity stays at its full-step half level.
        _drift_record_mid!(ions, es.midi, dt, g.L)
        apply_periodic!(ions, ntuple(_ -> zero(T), D), g.L)
    end

    _deposit_current_at_midpoints!(es, e, ions)
    _charge_density!(es.rho_np1, es.ne, es, e, ions)
    _correct_current_continuity!(es, dt)

    _empic_update_fields!(es, g, c2, electric_parts, dt_previous, dt)
    return es
end

"""
    step_empic!(es::EMPIC, electrons[, ions], dt)

Advance the dimension-parametric EM PIC state by one full step, split into
`es.n_sub` electron and Maxwell substeps of `dt/es.n_sub`. The optional ion
species is required when `mobile=true` and ignored otherwise. Ions receive one
velocity kick per full step and drift during every substep. Changes in `dt` or
`n_sub` retain the electron, ion, and magnetic-field half levels from the
preceding step; zero timesteps leave this staggering unchanged.

A nonzero `dt` or substep `dt/n_sub` below `2*floatmin(T)` throws an
`ArgumentError` before any state changes. Particle kicks, priming and drifts
follow the normwise range contract of [`boris_kick`](@ref). Relativistic output
velocities must stay in the supported stored subluminal domain; otherwise an
`ArgumentError` is raised. A relativistic advance uses a lazy reusable undo
workspace and restores the enumerated particles, fields, gathers, FFT scratch
and clock on error for standard writable arrays/views. The workspace itself is
scratch and may be created or resized on a rejected advance.
"""
function step_empic!(
    es::EMPIC{D,T},
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}},
    dt::Real,
) where {D,T}
    _require_scalar_empic(es)
    _require_empic_electrons(e)
    if es.mobile
        ions === nothing &&
            throw(ArgumentError("mobile=true requires an ion ParticleSet in step_empic!"))
        _require_empic_ions(ions, es.mi)
    end
    dtT = _require_resolved_dt(
        "step_empic!",
        _validated_nonnegative_dt(T, dt; name = "step_empic!"),
        dt,
    )
    ns = es.n_sub
    ns >= 1 || throw(ArgumentError("n_sub must be ≥ 1"))
    iszero(dtT) && return es            # dt=0 no-op: do not consume the one-time priming
    _validate_empic_clock_phase(es.time[], es.step[], es.last_dt[], es.last_sub_dt[])
    dt_e = dtT / ns
    dt_e > zero(T) || throw(ArgumentError("dt/n_sub must be representable and positive"))
    _require_resolved_dt("step_empic! substep dt/n_sub", dt_e)
    next_time, next_step = _validated_step_clock(es.time[], es.step[], dt_e, ns)
    if es.relativistic
        _require_subluminal_velocities(e, es.c, "step_empic!")
        es.mobile && _require_subluminal_velocities(ions, es.c, "step_empic! ion species")
    end
    if es.relativistic
        return _empic_step_transaction!(es, e, ions, dtT, dt_e, ns, next_time, next_step)
    end
    return _advance_empic_step!(es, e, ions, dtT, dt_e, ns, next_time, next_step)
end

function _advance_empic_step!(
    es::EMPIC{D,T},
    e::ParticleSet{D,T},
    ions::Union{Nothing,ParticleSet{D,T}},
    dtT::T,
    dt_e::T,
    ns::Int,
    next_time::T,
    next_step::Int,
) where {D,T}
    _ensure_empic_electron_buffers!(es, nparticles(e))
    if es.mobile
        _ensure_empic_ion_buffers!(es, nparticles(ions))
    end
    # Prime physical initial v and B onto their half levels: dt_e/2 for the
    # electrons and B, and dtT/2 for ions. See the EMPIC1D header note.
    if es.step[] == 0
        g0 = es.g
        h = dt_e / 2
        gather_vector!(es.Ep, es.E, e, g0, es.shape)
        gather_vector!(es.Bp, es.B, e, g0, es.shape)
        _prime_leapfrog!(
            e.v,
            es.Ep,
            es.Bp,
            _validated_boris_factor(e),
            h,
            nparticles(e),
            es.relativistic,
            es.c,
        )
        if es.mobile && ions !== nothing
            gather_vector!(es.Epi, es.E, ions, g0, es.shape)
            gather_vector!(es.Bpi, es.B, ions, g0, es.shape)
            _prime_leapfrog!(
                ions.v,
                es.Epi,
                es.Bpi,
                _validated_boris_factor(ions),
                dtT / 2,
                nparticles(ions),
                es.relativistic,
                es.c,
            )
        end
        _empic_prime_magnetic!(es, g0, dt_e)
    end
    dt_previous = es.step[] == 0 ? dt_e : es.last_sub_dt[]
    dt_ion_push = es.step[] == 0 ? dtT : es.last_dt[] / 2 + dtT / 2
    for substep = 1:ns
        _substep_empic!(es, e, ions, dt_e, dt_previous, substep == 1, dt_ion_push)
        dt_previous = dt_e
    end
    es.time[] = next_time
    es.step[] = next_step
    es.last_dt[] = dtT
    es.last_sub_dt[] = dt_e
    return es
end

step_empic!(es::EMPIC{D,T}, e::ParticleSet{D,T}, dt::Real) where {D,T} =
    step_empic!(es, e, nothing, dt)

function em_field_energy(es::EMPIC{D,T}) where {D,T}
    if T === Float32
        value = _field_energy_float32(es.E, es.B, Float64(es.c)^2, es.g.dx)
        value === nothing || return value
    end
    c2 = es.c * es.c
    minimum_e2 = minimum_b2 = T(Inf)
    s = zero(T)
    @inbounds for c = 1:3, I in eachindex(es.E[c])
        electric, magnetic = es.E[c][I], es.B[c][I]
        e2, b2 = electric^2, magnetic^2
        weighted = c2 * b2
        minimum_e2 = min(minimum_e2, ifelse(iszero(electric), T(Inf), e2))
        minimum_b2 = min(minimum_b2, ifelse(iszero(magnetic), T(Inf), b2))
        s += e2 + weighted
    end
    return _em_field_energy_finish(es.E, es.B, es.c, es.g.dx, s, minimum_e2, minimum_b2)
end

"""
    charge_conservation_residual(es::EMPIC, dt)

Continuity residual on the represented Fourier modes from the most recent
Maxwell substep. Pass its duration `dt_full/es.n_sub`. Legacy mobile ions receive
one kick over the full step; every mobile collection population kicks at each
Maxwell substep and shares its fast velocity half level. The true zero-frequency
mode is retained so a change in total charge contributes to the residual;
only non-DC modes annihilated by every spectral derivative are excluded.
The result divides the maximum absolute residual by the maximum represented
charge increment, using one only when that increment is exactly zero. When the
physical increment vanishes, deposition/FFT roundoff can make this relative norm
ill-conditioned; assess its absolute residual against the population source
scale instead of assuming a small relative value.
Range-sensitive inputs retain the complete density and timestep-weighted
current expression; spectral input validation and FFT accuracy limits still apply.
"""
function charge_conservation_residual(es::EMPIC{D,T}, dt::Real, meter = nothing) where {D,T}
    _empic_fft_charge!(meter, D + 3)
    return _empic_continuity(es.g, es.rho_n, es.rho_np1, es.J, T(dt), meter)
end

function _empic_continuity(g, before, after, J, dt::T, meter) where {T}
    dρhat = g.cbuf
    bounds = _em_density_transform_bounds(T, length(dρhat))
    lost = false
    @inbounds for I in CartesianIndices(dρhat)
        delta = after[I] - before[I]
        dρhat[I] = Complex{T}(delta)
        lost |= _em_density_transform_lost_range(delta, bounds)
    end
    g.plan * dρhat
    dc = first(CartesianIndices(dρhat))
    @inbounds for I in CartesianIndices(dρhat)
        I != dc &&
            _spectral_mode_is_null(_spectral_wavevector(g, I)) &&
            (dρhat[I] = zero(Complex{T}))
    end
    g.iplan * dρhat
    dρrepr = similar(before)
    @inbounds for I in eachindex(dρrepr)
        dρrepr[I] = real(dρhat[I])
    end

    dJ = similar(before)
    divergence!(dJ, J, g)
    return _em_continuity_finish(g, before, after, J, dt, dρrepr, dJ, lost, meter)
end

# Exact undo inventory for public relativistic steps; checkpoint payloads keep
# their existing explicit physical-state schema and exclude transaction scratch.
_empic_transaction_fields(es::EMPIC1D) =
    (es.Ex, es.Ey, es.Bz, es.Bzc, es.Jx, es.Jy, es.rho_n, es.rho_np1, es.ne, es.dEy, es.dBz)
_empic_transaction_fields(es::EMPIC) = (
    es.E...,
    es.B...,
    es.Bc...,
    es.J...,
    es.Jraw...,
    es.rho_n,
    es.rho_np1,
    es.ne,
    es.curlE...,
    es.curlB...,
)
_empic_electron_gathers(es::EMPIC1D) = (es.Exp, es.Eyp, es.Bzp, es.work)
_empic_ion_gathers(es::EMPIC1D) = (es.Exi, es.Eyi, es.Bzi, es.worki)
_empic_electron_gathers(es::EMPIC) = (es.Ep..., es.Bp..., es.mide..., es.worke)
_empic_ion_gathers(es::EMPIC) = (es.Epi..., es.Bpi..., es.midi..., es.worki)
