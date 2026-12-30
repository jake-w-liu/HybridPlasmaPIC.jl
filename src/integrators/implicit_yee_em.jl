# Full-time Yee/cloud midpoint system. The bounded nonlinear algorithm
# is shared; this file owns this family's physics, storage and publication.
struct _CompatibleYeeTrialError <: Exception
    reason::Symbol
end
Base.showerror(io::IO, e::_CompatibleYeeTrialError) =
    print(io, "compatible Yee trial outside admitted ", e.reason, " domain")
struct CompatibleYeeSolveReport{T}
    step::Int
    time::T
    dt::T
    initial_residual::T
    tolerance::T
    scales::NTuple{3,T}
    residuals::NTuple{3,T}
    exact_residuals::NTuple{3,Rational{BigInt}}
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
    charge_scale::Rational{BigInt}
    continuity::Rational{BigInt}
    gauss::Rational{BigInt}
    kinematic_bound::Rational{BigInt}
    current_rounding_bound::Rational{BigInt}
    path_error::Rational{BigInt}
    delta_kinetic::Rational{BigInt}
    delta_field::Rational{BigInt}
    particle_work::Rational{BigInt}
    exact_current_work::Rational{BigInt}
    current_work::Rational{BigInt}
    particle_residual_work::Rational{BigInt}
    field_residual_work::Rational{BigInt}
    curl_adjoint_work::Rational{BigInt}
    defects::NTuple{4,Rational{BigInt}}
    energy_change::Rational{BigInt}
    momentum_change::NTuple{3,Rational{BigInt}}
end
"""Coupled relativistic midpoint solve and exact bounds on its kinetic-energy changes."""
struct RelativisticYeeSolveReport{T}
    solve::CompatibleYeeSolveReport{T}
    kinetic_before::NTuple{2,Rational{BigInt}}
    kinetic_after::NTuple{2,Rational{BigInt}}
    kinetic_change_error_bound::Rational{BigInt}
end

_pyee_common_report(report::CompatibleYeeSolveReport) = report
_pyee_common_report(report::RelativisticYeeSolveReport) = report.solve

struct _CompatibleYeeRelativisticWork{N}
    before::Vector{NTuple{2,N}}
    after::Vector{NTuple{2,N}}
end

_pyee_gamma_arrays(::Nothing) = ()
_pyee_gamma_arrays(work::_CompatibleYeeRelativisticWork) = (work.before, work.after)

const _PyeeRational = Rational{BigInt}
const _PyeeStencilEntry{N} = Tuple{Int,N}

struct _PyeeNonuniformTile{N}
    charge::Vector{N}
    current::NTuple{3,Vector{N}}
    rounding::Vector{N}
end

struct _PyeeUnequalCavity{N}
    cells::Int
    nodes::Vector{N}
    widths::Vector{N}
    duals::Vector{N}
    width::N # half width a of the cloud
    length::N
    unit::N # 6a^2
end

struct _PyeeNonuniformWork{N}
    geometry::_PyeeUnequalCavity{N}
    tiles::Vector{_PyeeNonuniformTile{N}}
end

struct _PyeeOrbitInterval{T}
    opening_time::T
    opening::Vector{_PyeeRational}
    velocity::NTuple{3,Vector{T}}
    fields::YeeFields{1,T}
    solution::Vector{T}
end

struct _PyeeOrbitPhase{T}
    positions::Vector{_PyeeRational}
    interval::Union{Nothing,_PyeeOrbitInterval{T}}
end

struct _PyeeOrbitWork{N}
    opening::Vector{N}
    endpoint::Vector{N}
    origins::Vector{N}
    balance::Dict{Int,N}
end

struct _PyeeTensorOrbitInterval{D,T}
    opening_time::T
    opening::NTuple{D,Vector{_PyeeRational}}
    velocity::NTuple{3,Vector{T}}
    fields::YeeFields{D,T}
    solution::Vector{T}
end

struct _PyeeTensorOrbitPhase{D,T}
    positions::NTuple{D,Vector{_PyeeRational}}
    interval::Union{Nothing,_PyeeTensorOrbitInterval{D,T}}
end

struct _PyeeTensorOrbitWork{D,N}
    opening::NTuple{D,Vector{N}}
    endpoint::NTuple{D,Vector{N}}
    origins::NTuple{D,Vector{N}}
    balance::Dict{CartesianIndex{D},N}
end

const _PyeeOrbitPhaseState{D,T} = Union{_PyeeOrbitPhase{T},_PyeeTensorOrbitPhase{D,T}}

struct _PyeePECInterval{T}
    opening_time::T
    opening::Vector{T}
    velocity::NTuple{3,Vector{T}}
    fields::YeeFields{1,T}
    solution::Vector{T}
end

struct _PyeePECReflectionPath{N}
    finish::N
    travel::N
    first_distance::N
    previous::Int # contacts made by earlier legs of the same interval
    count::Int
    first_side::Int
end

const _PyeePECSpecularContact = @NamedTuple{
    population::Int,
    slot::Int,
    id::UInt64,
    tag::UInt32,
    ordinal::Int,
    side::Int,
    fraction::_PyeeRational,
    incoming::NTuple{3,_PyeeRational},
    impulse::_PyeeRational,
}

const _PyeePECSpecularLedger = @NamedTuple{
    contacts::Vector{_PyeePECSpecularContact},
    counts::NTuple{2,Int},
    wall_impulse::NTuple{2,_PyeeRational},
    lorentz_impulse::NTuple{3,_PyeeRational},
    residual_impulse::NTuple{3,_PyeeRational},
}

struct _PyeePECReflectionInterval{T}
    opening::_PyeePECInterval{T}
    wall::_PyeePECSpecularLedger

    function _PyeePECReflectionInterval(
        opening::_PyeePECInterval{T},
        wall::_PyeePECSpecularLedger,
    ) where {T}
        return new{T}(opening, wall)
    end
end

struct _PyeeReflectedOrbitPhase{T}
    orbit::_PyeeOrbitPhase{T}
    wall::Union{Nothing,_PyeePECSpecularLedger}
end

const _PyeePECPhase{T} = Union{_PyeePECInterval{T},_PyeePECReflectionInterval{T}}
const _PyeeIntervalPhase{D,T} =
    Union{_PyeeOrbitPhaseState{D,T},_PyeePECPhase{T},_PyeeReflectedOrbitPhase{T}}

mutable struct _PyeePECSpecularWork{N}
    const max_contacts::Int
    const paths::Vector{_PyeePECReflectionPath{N}}
    const contacts::Vector{_PyeePECSpecularContact}
    const lorentz_impulse::Vector{N}
    ledger::Union{Nothing,_PyeePECSpecularLedger}
end

struct _PyeeKnotStream{N}
    time::N
    interval::N
    remaining::Int
end

struct _CompatibleYeeTensorWork{D,N}
    spacing::NTuple{D,N}
    periods::NTuple{D,N}
    cloud::NTuple{D,NTuple{2,N}}
    volume::N
    nodes::NTuple{D,Vector{_PyeeStencilEntry{N}}}
    edges::NTuple{D,Vector{_PyeeStencilEntry{N}}}
    knots::Vector{N}
    streams::Vector{_PyeeKnotStream{N}}
end

_pyee_tensor_arrays(::Nothing) = ()
_pyee_tensor_arrays(work::_CompatibleYeeTensorWork) =
    (work.nodes..., work.edges..., work.knots, work.streams)

struct _PyeeMaxwellMode{T}
    pivot::Int
    diagonal::T
    projection::NTuple{2,Complex{T}}
    from_magnetic::NTuple{2,NTuple{3,Complex{T}}}
    from_electric::NTuple{2,NTuple{3,Complex{T}}}
end

struct _PyeeMaxwellWork{D,T,F,I}
    modes::Array{_PyeeMaxwellMode{T},D}
    buffer::Array{Complex{T},D}
    spectra::NTuple{6,Array{Complex{T},D}}
    forward::F
    inverse::I
end

# The arrays that one evaluation of the coupled equations fills, in double-doubles. The trial
# points of a solve use them. The accepted point is evaluated in the exact arrays of
# `_CompatibleYeeWork`, which have the same names.
mutable struct _PyeeTrialNumbers{D}
    tau::_DoubleDouble
    const charge1::Array{_DoubleDouble,D}
    const mean_E::NTuple{3,Array{_DoubleDouble,D}}
    const mean_B::NTuple{3,Array{_DoubleDouble,D}}
    const exact_current::NTuple{3,Array{_DoubleDouble,D}}
    const average_velocity::NTuple{3,Vector{_DoubleDouble}}
    const Ep::NTuple{3,Vector{_DoubleDouble}}
    const Bp::NTuple{3,Vector{_DoubleDouble}}
    const force_residual::NTuple{3,Vector{_DoubleDouble}}
    const exact_electric_residual::NTuple{3,Array{_DoubleDouble,D}}
    const exact_magnetic_residual::NTuple{3,Array{_DoubleDouble,D}}
    const lift::NTuple{D,Vector{_DoubleDouble}}
    const path_error::NTuple{D,Vector{_DoubleDouble}}
    const kinematic_bound::Array{_DoubleDouble,D}
    const factors::Vector{_DoubleDouble}
    const relativity::Union{Nothing,_CompatibleYeeRelativisticWork{_DoubleDouble}}
    const tensor::Union{Nothing,_CompatibleYeeTensorWork{D,_DoubleDouble}}
    const orbits::Union{Nothing,_PyeeOrbitWork{_DoubleDouble},_PyeeTensorOrbitWork{D,_DoubleDouble}}
    const specular::Union{Nothing,_PyeePECSpecularWork{_DoubleDouble}}
    const nonuniform::Union{Nothing,_PyeeNonuniformWork{_DoubleDouble}}
end

mutable struct _CompatibleYeeWork{T,D}
    old_fields::YeeFields{D,T}
    endpoint::YeeFields{D,T}
    current::NTuple{3,Array{T,D}}
    charge0::Array{Rational{BigInt},D}
    charge1::Array{Rational{BigInt},D}
    old_species::Vector{_ElectrostaticHostParticle{D,T}}
    endpoint_species::Vector{_ElectrostaticHostParticle{D,T}}
    mean_E::NTuple{3,Array{Rational{BigInt},D}}
    mean_B::NTuple{3,Array{Rational{BigInt},D}}
    exact_current::NTuple{3,Array{Rational{BigInt},D}}
    average_velocity::NTuple{3,Vector{Rational{BigInt}}}
    Ep::NTuple{3,Vector{Rational{BigInt}}}
    Bp::NTuple{3,Vector{Rational{BigInt}}}
    force_residual::NTuple{3,Vector{Rational{BigInt}}}
    exact_electric_residual::NTuple{3,Array{Rational{BigInt},D}}
    exact_magnetic_residual::NTuple{3,Array{Rational{BigInt},D}}
    lift::NTuple{D,Vector{Rational{BigInt}}}
    path_error::NTuple{D,Vector{Rational{BigInt}}}
    kinematic_bound::Array{Rational{BigInt},D}
    factors::Vector{Rational{BigInt}}
    z::Vector{T}
    residual::Vector{T}
    probe::Vector{T}
    probe_residual::Vector{T}
    trial::Vector{T}
    trial_residual::Vector{T}
    rhs::Vector{T}
    action::Vector{T}
    solver::_RestartedGMRES{T}
    h::T
    tau::Rational{BigInt}
    velocity_scale::T
    electric_scale::T
    magnetic_scale::T
    charge_scale::Rational{BigInt}
    exact_residuals::NTuple{3,Rational{BigInt}}
    initial_residual::T
    tolerance::T
    velocity_residual::T
    electric_residual::T
    magnetic_residual::T
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
    const relativity::Union{Nothing,_CompatibleYeeRelativisticWork{Rational{BigInt}}}
    const tensor::Union{Nothing,_CompatibleYeeTensorWork{D,Rational{BigInt}}}
    const maxwell::Union{Nothing,_PyeeMaxwellWork{D,T}}
    const orbits::Union{
        Nothing,
        _PyeeOrbitWork{Rational{BigInt}},
        _PyeeTensorOrbitWork{D,Rational{BigInt}},
    }
    const specular::Union{Nothing,_PyeePECSpecularWork{Rational{BigInt}}}
    const nonuniform::Union{Nothing,_PyeeNonuniformWork{Rational{BigInt}}}
    const trial_numbers::_PyeeTrialNumbers{D}
    exact_trials::Bool

    function _CompatibleYeeWork(
        g::Union{YeeGrid,NonuniformYeeGrid},
        ::Val{D},
        ::Type{T},
        shape,
        species,
        controls,
        mode,
        maxwell::Bool,
        orbit_schedule,
        max_wall_contacts,
        orbit_tiles::Int,
    ) where {D,T}
        total = foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), species; init = 0)
        slots = _pyee_orbit_slots(species, orbit_schedule, total)
        dimension = _pyee_dimension(g, slots)
        qvec(k) = zeros(Rational{BigInt}, k)
        qgrid() = zeros(Rational{BigInt}, _pyee_charge_shape(g))
        qfield(electric) = ntuple(c -> zeros(Rational{BigInt}, _yee_shape(g, electric, c)), 3)
        qparticle() = ntuple(_ -> qvec(slots), 3)
        vector() = zeros(T, dimension)
        inverse = maxwell && g isa YeeGrid ? _pyee_maxwell_work(g) : nothing
        subcycled = orbit_schedule !== nothing
        parts(N) = _pyee_optional_work(
            N,
            g,
            shape,
            Val(D),
            mode,
            subcycled,
            total,
            slots,
            max_wall_contacts,
            orbit_tiles,
        )
        exact, trial = parts(Rational{BigInt}), parts(_DoubleDouble)
        return new{T,D}(
            YeeFields(g),
            YeeFields(g),
            ntuple(c -> zeros(T, _yee_shape(g, true, c)), 3),
            qgrid(),
            qgrid(),
            _ElectrostaticHostParticle{D,T}[],
            _ElectrostaticHostParticle{D,T}[],
            qfield(true),
            qfield(false),
            qfield(true),
            qparticle(),
            qparticle(),
            qparticle(),
            qparticle(),
            qfield(true),
            qfield(false),
            ntuple(_ -> qvec(slots), D),
            ntuple(_ -> qvec(slots), D),
            qgrid(),
            qvec(length(species)),
            vector(),
            vector(),
            vector(),
            vector(),
            vector(),
            vector(),
            vector(),
            vector(),
            _RestartedGMRES(T, dimension, controls.memory; right_preconditioned = maxwell),
            zero(T),
            zero(Rational{BigInt}),
            one(T),
            one(T),
            one(T),
            one(Rational{BigInt}),
            ntuple(_ -> zero(Rational{BigInt}), 3),
            zero(T),
            zero(T),
            zero(T),
            zero(T),
            zero(T),
            0,
            0,
            0,
            0,
            exact.relativity,
            exact.tensor,
            inverse,
            exact.orbits,
            exact.specular,
            exact.nonuniform,
            _pyee_trial_numbers(g, Val(D), slots, length(species), trial),
            false,
        )
    end
end

# The parts of the workspace that only some models need, for one kind of numbers.
function _pyee_optional_work(
    ::Type{N},
    g,
    shape,
    ::Val{D},
    mode,
    subcycled,
    particles,
    slots,
    max_wall_contacts,
    orbit_tiles,
) where {N,D}
    gammas() = Vector{NTuple{2,N}}(undef, slots)
    return (
        relativity = _pyee_is_relativistic(mode) ?
                     _CompatibleYeeRelativisticWork(gammas(), gammas()) : nothing,
        tensor = D == 1 ? nothing : _pyee_tensor_work(g, shape, N),
        orbits = subcycled ? _pyee_make_orbit_work(g, particles, slots, N) : nothing,
        specular = _pyee_make_specular_work(max_wall_contacts, slots, N),
        nonuniform = _pyee_nonuniform_work(g, shape, orbit_tiles, N),
    )
end

function _pyee_trial_numbers(g, ::Val{D}, slots, populations, parts) where {D}
    numbers(shape) = zeros(_DoubleDouble, shape)
    field(electric) = ntuple(c -> numbers(_yee_shape(g, electric, c)), 3)
    particle(count) = ntuple(_ -> numbers(slots), count)
    return _PyeeTrialNumbers{D}(
        zero(_DoubleDouble),
        numbers(_pyee_charge_shape(g)),
        field(true),
        field(false),
        field(true),
        particle(3),
        particle(3),
        particle(3),
        particle(3),
        field(true),
        field(false),
        particle(D),
        particle(D),
        numbers(_pyee_charge_shape(g)),
        numbers(populations),
        parts...,
    )
end

# The workspace as an evaluation at a trial point sees it. Its numbers hide the exact ones.
# A constant tuple of names lets the compiler decide which part a field comes from.
const _PYEE_TRIAL_NAMES = fieldnames(_PyeeTrialNumbers)
struct _PyeeTrialWork{W,D}
    shared::W
    numbers::_PyeeTrialNumbers{D}
end
@inline function Base.getproperty(w::_PyeeTrialWork, name::Symbol)
    return name in _PYEE_TRIAL_NAMES ? getfield(getfield(w, :numbers), name) :
           getproperty(getfield(w, :shared), name)
end

@inline _pyee_number(w) = _number_maker(eltype(w.charge1))
@inline _pyee_is_exact(w) = eltype(w.charge1) === Rational{BigInt}

# Clear the sums over all orbits.
function _pyee_clear_coupling!(w)
    arrays = (w.exact_current..., w.Ep..., w.Bp..., w.kinematic_bound)
    foreach(a -> fill!(a, zero(eltype(a))), arrays)
    return nothing
end

_pyee_slot_arrays(w) = (
    w.average_velocity...,
    w.Ep...,
    w.Bp...,
    w.force_residual...,
    w.lift...,
    w.path_error...,
    _pyee_gamma_arrays(w.relativity)...,
)
_pyee_trial_arrays(w::_PyeeTrialNumbers) = (
    w.charge1,
    w.mean_E...,
    w.mean_B...,
    w.exact_current...,
    w.exact_electric_residual...,
    w.exact_magnetic_residual...,
    w.kinematic_bound,
    w.factors,
    _pyee_slot_arrays(w)...,
    _pyee_tensor_arrays(w.tensor)...,
    _pyee_orbit_arrays(w.orbits)...,
    _pyee_specular_arrays(w.specular)...,
    _pyee_nonuniform_private_arrays(w.nonuniform)...,
)
mutable struct ImplicitYeeEMPICStepper{T,S,K,M,D,B,G}
    const g::G
    const shape::S
    const c::T
    const fields::YeeFields{D,T}
    const J::NTuple{3,Array{T,D}}
    const charge_n::Array{Rational{BigInt},D}
    const charge_np1::Array{Rational{BigInt},D}
    const owners::Vector{_ElectrostaticHostParticle{D,T}}
    const _bound_owners::Tuple{Vararg{_ElectrostaticHostParticle{D,T}}}
    const _species_scalars::Vector{Tuple{T,T}}
    const _population_counts::Vector{Int}
    const source_bindings::Vector{_ImplicitEMBinding{T}}
    const controls::_ImplicitHybridControls{T}
    const constraint_tolerances::Tuple{T,T}
    const _configuration::K
    const _kinematics::M
    const _background::B
    const max_orbit_segments::Int
    const orbit_schedule::Union{Nothing,Tuple{Vararg{Int}}}
    const work::_CompatibleYeeWork{T,D}
    const initialized::Base.RefValue{Bool}
    const time::Base.RefValue{T}
    const step::Base.RefValue{Int}
    const last_dt::Base.RefValue{T}
    last_report::Union{Nothing,CompatibleYeeSolveReport{T},RelativisticYeeSolveReport{T}}
    orbit_phase::Union{Nothing,_PyeeIntervalPhase{D,T}}
    const busy::Threads.Atomic{Bool}
end
include("implicit_yee_em_background.jl")
include("implicit_yee_em_orbits.jl")
include("implicit_yee_em_pec.jl")
include("implicit_yee_em_pec_specular.jl")

_pyee_fields(f::YeeFields) = (f.E..., f.B...)
_pyee_1d(g) = g isa Union{YeeGrid{1},NonuniformYeeGrid}
_pyee_config_spacing(g::YeeGrid) = g.dx
_pyee_config_spacing(::NonuniformYeeGrid) = nothing
_pyee_is_relativistic(model::ImplicitYeeEMPICStepper) = _pyee_is_relativistic(model._kinematics)
_pyee_is_relativistic(mode::Val) = mode isa Val{:relativistic}
function _pyee_geometry(g::YeeGrid{D,T}, shape::YeeTriangularCloud) where {D,T}
    _implicit_em_mode(T)
    all(g.periodic) || throw(ArgumentError("compatible implicit Yee requires an all-periodic grid"))
    a = _exact_rational(shape.half_width)
    for d = 1:D
        L, h = _exact_rational(g.L[d]), _exact_rational(g.dx[d])
        L == g.n[d] * h && 0 < a <= L / 2 || throw(
            ArgumentError(
                "compatible implicit Yee requires exact stored tiling and width <= L/2 on every axis",
            ),
        )
    end
    return nothing
end
# The exact operators use the stored spacing, so the represented periodic
# system has period n*Q(dx) on each axis. It equals Q(L) on exactly tiled grids.
_pyee_period(g::YeeGrid{D}) where {D} = ntuple(d -> g.n[d] * _exact_rational(g.dx[d]), Val(D))
function _pyee_map_widths(f, ::YeeGrid{D}, shape::YeeTriangularCloud) where {D}
    value = f(shape.half_width)
    return ntuple(_ -> value, Val(D))
end
_pyee_map_widths(f, ::YeeGrid, shape::Tuple) = map(cloud -> f(cloud.half_width), shape)

function _pyee_extended(g::YeeGrid{D}, shape) where {D}
    a, periods = _pyee_map_widths(_exact_rational, g, shape), _pyee_period(g)
    return any(d -> _exact_rational(g.L[d]) != periods[d] || 2a[d] > periods[d], 1:D)
end
# Stepper admission. The shared fluid-ion owner keeps the strict
# _pyee_geometry contract. Bounding a by one period is a cost and support
# policy: the cloud support then spans at most two periods.
function _pyee_stepper_geometry(g::YeeGrid{D}, shape) where {D}
    if _pyee_pec(g)
        shape isa YeeTriangularCloud && _exact_rational(g.L[1]) == first(_pyee_period(g)) || throw(
            ArgumentError("compatible implicit PEC requires one cloud and exactly tiled plates"),
        )
        return nothing
    end
    all(g.periodic) ||
        throw(ArgumentError("compatible implicit Yee requires periodic axes or a 1D PEC cavity"))
    (shape isa YeeTriangularCloud || (D > 1 && shape isa NTuple{D,YeeTriangularCloud})) ||
        throw(ArgumentError("compatible Yee requires one triangular cloud or one per tensor axis"))
    a, periods = _pyee_map_widths(_exact_rational, g, shape), _pyee_period(g)
    for d = 1:D
        0 < a[d] <= periods[d] ||
            throw(ArgumentError("compatible Yee requires 0 < half-width <= n*dx on axis $d"))
    end
    return nothing
end
# Wrap into [0,P) and round once. A rounded value at or above an unrepresentable
# period P moves to the next winding at stored zero.
function _pyee_cell_lift(ideal::N, period::N, ::Type{T}) where {N,T<:Union{Float32,Float64}}
    Q = _number_maker(N)
    winding = _floor_integer(ideal / period)
    wrapped = _from_exact(T, ideal - winding * period)
    if Q(wrapped) >= period
        wrapped = zero(T)
        winding += 1
    end
    lifted = Q(wrapped) + winding * period
    return (wrapped = wrapped, lifted = lifted, winding = winding, defect = lifted - ideal)
end
function _pyee_configuration(
    g,
    shape,
    c,
    scalars,
    controls,
    constraints,
    mode,
    limit,
    background,
    maxwell::Bool = false,
    orbit_schedule = nothing,
    max_wall_contacts = nothing,
    orbit_tiles = 1,
)
    width = shape isa YeeTriangularCloud ? shape.half_width : map(cloud -> cloud.half_width, shape)
    configuration = (
        T = typeof(c),
        ncell = g.n,
        L = g.L,
        dx = _pyee_config_spacing(g),
        periodic = g.periodic,
        width_type = width isa Tuple ? map(typeof, width) : typeof(width),
        half_width = width,
        c = c,
        species_scalars = Tuple(scalars),
        mobility = :all_mobile,
        background = :none,
        geometry = :periodic_three_image_exact_tiling_v1,
        current = :orbit_adjoint_original_velocity_v1,
        force = :original_Q_lorentz_midpoint_v1,
        path = :straight_periodic_full_cycles_v2,
        phase = :synchronous_integer,
        norm = :fixed_three_block_infinity_v1,
        solver = :newton_forward_jv_gmres_identity_armijo_v2,
        nonlinear_rtol = controls.rtol,
        nonlinear_atol = controls.atol,
        max_newton = controls.max_newton,
        max_linear = controls.max_linear,
        memory = controls.memory,
        max_backtrack = controls.max_backtrack,
        max_jv_shrink = controls.max_jv_shrink,
        constraint_tolerances = constraints,
    )
    if !_pyee_1d(g)
        geometry, path = if g isa YeeGrid{2}
            :periodic_planar_tensor_exact_tiling_v1, :planar_union_knots_exact_polynomial_v1
        else
            :periodic_3d_tensor_exact_tiling_v1, :tensor_union_knots_exact_polynomial_v1
        end
        configuration = merge(configuration, (; geometry, path, max_orbit_segments = limit))
    end
    if _pyee_pec(g)
        configuration = merge(
            configuration,
            (
                geometry = :closed_pec_clamped_charge_dual_cells_v1,
                path = :event_free_bounded_straight_cloud_midpoint_v2,
                boundary_current = :closed_extensive_incidence_v1,
                field_constraint = :zero_tangential_e_normal_b_interior_gauss_v1,
            ),
        )
        if max_wall_contacts !== nothing
            configuration = merge(
                configuration,
                (
                    path = :pec_unfolded_specular_midpoint_v2,
                    wall = :lossless_specular_two_plate_v1,
                    max_wall_contacts = max_wall_contacts,
                ),
            )
        end
    elseif _pyee_extended(g, shape)
        geometry = if g isa YeeGrid{1}
            :periodic_folded_cloud_cell_tiling_v1
        elseif g isa YeeGrid{2}
            :periodic_planar_tensor_cell_tiling_v1
        else
            :periodic_3d_tensor_cell_tiling_v1
        end
        configuration = merge(configuration, (; geometry))
    end
    if g isa NonuniformYeeGrid
        configuration =
            merge(configuration, _pyee_nonuniform_configuration(g, orbit_tiles, max_wall_contacts))
    end
    background === nothing ||
        (configuration = merge(configuration, _pyee_background_configuration(background)))
    if maxwell
        configuration = merge(
            configuration,
            (
                solver = :newton_forward_jv_gmres_vacuum_maxwell_right_armijo_v2,
                preconditioner = :prefix_conditioned_staggered_vacuum_midpoint_v1,
                preconditioner_fft = :fftw_estimate_single_thread_v1,
            ),
        )
    end
    if orbit_schedule !== nothing
        path = if _pyee_pec(g)
            max_wall_contacts === nothing ? :chained_exact_bounded_legs_v2 :
            :chained_exact_unfolded_specular_legs_v2
        elseif g isa YeeGrid{1}
            :chained_exact_wrapped_periodic_lifts_v1
        else
            :chained_exact_wrapped_tensor_union_knots_v1
        end
        configuration = merge(
            configuration,
            (
                orbit_subcycles = orbit_schedule,
                path = path,
                current = :duration_weighted_subcycle_orbit_adjoint_v1,
            ),
        )
    end
    _pyee_is_relativistic(mode) || return configuration
    return merge(
        configuration,
        (
            kinematics = :synchronous_proper_velocity,
            velocity_gradient = orbit_schedule === nothing ?
                                :endpoint_gamma_sum_directed_reciprocal_v1 :
                                :chained_endpoint_gamma_sum_directed_reciprocal_v1,
            force = :original_Q_relativistic_discrete_gradient_v1,
        ),
    )
end
_pyee_configuration(st::ImplicitYeeEMPICStepper) = _pyee_configuration(
    st.g,
    st.shape,
    st.c,
    st._species_scalars,
    st.controls,
    st.constraint_tolerances,
    st._kinematics,
    st.max_orbit_segments,
    st._background,
    st.work.maxwell !== nothing,
    st.orbit_schedule,
    _pyee_wall_budget(st.work.specular),
    _pyee_tile_count(st.work.nonuniform),
)
_pyee_magnetic_components(::YeeGrid{1}) = 2:3
_pyee_magnetic_components(::NonuniformYeeGrid) = 2:3
_pyee_magnetic_components(::YeeGrid) = 1:3
_pyee_component_length(g, electric, c) = foldl(Base.checked_mul, _yee_shape(g, electric, c))
_pyee_electric_length(g) = foldl(Base.checked_add, (_pyee_component_length(g, true, c) for c = 1:3))
_pyee_dimension(g, particles) = Base.checked_add(
    Base.checked_mul(3, particles),
    Base.checked_add(
        _pyee_electric_length(g),
        foldl(
            Base.checked_add,
            (_pyee_component_length(g, false, c) for c in _pyee_magnetic_components(g)),
        ),
    ),
)
function _pyee_reserve!(st::ImplicitYeeEMPICStepper{T}, species) where {T}
    w = st.work
    _pic_prepare_species_stages!(w.old_species, species)
    _pic_prepare_species_stages!(w.endpoint_species, species)
    total = foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), species; init = 0)
    slots = _pyee_orbit_slots(species, st.orbit_schedule, total)
    for numbers in (w, w.trial_numbers)
        foreach(row -> resize!(row, slots), _pyee_slot_arrays(numbers))
        orbit = numbers.orbits
        if orbit !== nothing
            foreach(row -> resize!(row, total), _pyee_orbit_axes(orbit.opening))
            foreach(row -> resize!(row, total), _pyee_orbit_axes(orbit.endpoint))
            foreach(row -> resize!(row, slots), _pyee_orbit_axes(orbit.origins))
        end
        numbers.specular === nothing || resize!(numbers.specular.paths, slots)
    end
    dimension = _pyee_dimension(st.g, slots)
    for a in
        (w.z, w.residual, w.probe, w.probe_residual, w.trial, w.trial_residual, w.rhs, w.action)
        resize!(a, dimension)
    end
    if length(w.solver.x) != dimension
        w.solver = _RestartedGMRES(
            T,
            dimension,
            st.controls.memory;
            right_preconditioned = w.maxwell !== nothing,
        )
    end
    return nothing
end
function _pyee_owned_arrays(st::ImplicitYeeEMPICStepper)
    w = st.work
    return (
        _pyee_fields(st.fields)...,
        st.J...,
        st.charge_n,
        st.charge_np1,
        st.owners,
        st._species_scalars,
        st._population_counts,
        st.source_bindings,
        _implicit_em_binding_arrays(st.source_bindings)...,
        _implicit_hybrid_particle_arrays(st.owners)...,
        _pyee_fields(w.old_fields)...,
        _pyee_fields(w.endpoint)...,
        w.current...,
        w.charge0,
        w.charge1,
        w.old_species,
        w.endpoint_species,
        _implicit_hybrid_particle_arrays(w.old_species)...,
        _implicit_hybrid_particle_arrays(w.endpoint_species)...,
        w.mean_E...,
        w.mean_B...,
        w.exact_current...,
        w.average_velocity...,
        w.Ep...,
        w.Bp...,
        w.force_residual...,
        w.exact_electric_residual...,
        w.exact_magnetic_residual...,
        w.lift...,
        w.path_error...,
        w.kinematic_bound,
        w.factors,
        _pyee_gamma_arrays(w.relativity)...,
        _pyee_tensor_arrays(w.tensor)...,
        _pyee_maxwell_arrays(w.maxwell)...,
        _pyee_orbit_arrays(w.orbits)...,
        _pyee_orbit_arrays(st.orbit_phase)...,
        _pyee_specular_arrays(w.specular)...,
        _pyee_nonuniform_arrays(st.g, w.nonuniform)...,
        _pyee_trial_arrays(w.trial_numbers)...,
        (w.maxwell === nothing ? () : (w.solver.p,))...,
        w.z,
        w.residual,
        w.probe,
        w.probe_residual,
        w.trial,
        w.trial_residual,
        w.rhs,
        w.action,
        _gmres_arrays(w.solver)...,
    )
end
function _pyee_storage(st::ImplicitYeeEMPICStepper)
    n, w, ns = st.g.n, st.work, length(st.owners)
    all(
        a -> axes(a, 1) == Base.OneTo(ns),
        (
            st._species_scalars,
            st._population_counts,
            st.source_bindings,
            w.factors,
            w.trial_numbers.factors,
        ),
    ) || throw(DimensionMismatch("compatible Yee binding/cache row count differs"))
    for f in (st.fields, w.old_fields, w.endpoint)
        _yee_check_shape(f.E, st.g, true)
        _yee_check_shape(f.B, st.g, false)
    end
    all(
        a -> size(a) == _pyee_charge_shape(st.g),
        (
            st.charge_n,
            st.charge_np1,
            w.charge0,
            w.charge1,
            w.kinematic_bound,
            w.trial_numbers.charge1,
            w.trial_numbers.kinematic_bound,
        ),
    ) || throw(DimensionMismatch("compatible Yee charge work differs"))
    for c = 1:3
        all(
            a -> size(a) == _yee_shape(st.g, true, c),
            (
                st.J[c],
                w.current[c],
                w.mean_E[c],
                w.exact_current[c],
                w.exact_electric_residual[c],
                w.trial_numbers.mean_E[c],
                w.trial_numbers.exact_current[c],
                w.trial_numbers.exact_electric_residual[c],
            ),
        ) && all(
            a -> size(a) == _yee_shape(st.g, false, c),
            (
                w.mean_B[c],
                w.exact_magnetic_residual[c],
                w.trial_numbers.mean_B[c],
                w.trial_numbers.exact_magnetic_residual[c],
            ),
        ) || throw(DimensionMismatch("compatible Yee field work differs"))
    end
    for stages in (w.old_species, w.endpoint_species)
        length(stages) == ns ||
            throw(DimensionMismatch("compatible Yee private species count differs"))
        foreach(_check_particle_storage_axes, stages)
        foreach(
            ps -> _require_particle_ordinary_stores(ps, "compatible Yee private particles"),
            stages,
        )
    end
    total = foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), w.old_species; init = 0)
    slots = _pyee_orbit_slots(w.old_species, st.orbit_schedule, total)
    dimension = _pyee_dimension(st.g, slots)
    _pyee_orbit_storage(st, total, slots)
    _pyee_specular_storage(st, slots)
    _pyee_nonuniform_storage(st.g, w.nonuniform)
    _pyee_nonuniform_storage(st.g, w.trial_numbers.nonuniform)
    _pyee_is_relativistic(st) == (w.relativity !== nothing) ||
        throw(ArgumentError("compatible Yee kinematic workspace differs from its policy"))
    (length(n) > 1) == (w.tensor !== nothing) ||
        throw(ArgumentError("compatible Yee tensor workspace differs from its grid"))
    all(
        a -> length(a) == slots,
        (_pyee_slot_arrays(w)..., _pyee_slot_arrays(w.trial_numbers)...),
    ) && all(
        a -> length(a) == dimension,
        (w.z, w.residual, w.probe, w.probe_residual, w.trial, w.trial_residual, w.rhs, w.action),
    ) || throw(DimensionMismatch("compatible Yee nonlinear work differs"))
    _pyee_maxwell_storage(w.maxwell, st.g)
    _validate_gmres_layout(w.solver, dimension; right_preconditioned = w.maxwell !== nothing)
    all(a -> length(a) == dimension, _gmres_vectors(w.solver)) ||
        throw(DimensionMismatch("compatible Yee GMRES work differs"))
    arrays = _pyee_owned_arrays(st)
    for i in eachindex(arrays), j = 1:(i-1)
        _particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("compatible Yee public/private/source roles must be independent"))
    end
    refs = (st.initialized, st.time, st.step, st.last_dt)
    for i in eachindex(refs), j = 1:(i-1)
        refs[i] === refs[j] &&
            throw(ArgumentError("compatible Yee clock references must be independent"))
    end
    return nothing
end
function _pyee_particles(st, species)
    total = _pyee_background_total(st._background)
    pec = _pyee_pec(st.g)
    periods = _pyee_period(st.g)
    for ps in species
        _check_particle_storage_axes(ps)
        _require_particle_ordinary_stores(ps, "compatible implicit Yee")
        _validated_boris_factor(ps)
        _require_finite_particle_velocities(ps, "compatible implicit Yee")
        for p in eachindex(ps.weight)
            for d in eachindex(st.g.n)
                x = ps.x[d][p]
                isfinite(x) &&
                    0 <= x &&
                    (st.g.periodic[d] ? _exact_rational(x) < periods[d] : x <= st.g.L[d]) || throw(
                    ArgumentError(
                        "compatible Yee position lies outside its finite coordinate chart",
                    ),
                )
            end
            isfinite(ps.weight[p]) && _exact_rational(ps.weight[p]) >= 0 ||
                throw(ArgumentError("compatible Yee weights must be finite nonnegative"))
            pec || (total += _exact_rational(ps.q) * _exact_rational(ps.weight[p]))
        end
    end
    (pec || iszero(total)) ||
        throw(ArgumentError("compatible periodic Yee requires exact physical neutrality"))
    return nothing
end
function _pyee_binding(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D},
    species;
    values = true,
    counts = true,
    sources = true,
) where {T,S,K,M,D}
    _implicit_em_mode(T)
    isequal(st._configuration, _pyee_configuration(st)) ||
        throw(ArgumentError("compatible Yee fixed configuration changed"))
    species isa AbstractVector &&
        length(species) == length(st.owners) == length(st._bound_owners) ||
        throw(ArgumentError("compatible Yee requires its ordered species"))
    _pyee_storage(st)
    for s in eachindex(st.owners)
        ps = species[s]
        ps === st.owners[s] === st._bound_owners[s] ||
            throw(ArgumentError("compatible Yee population identity/order changed"))
        ps isa _ElectrostaticHostParticle{D,T} ||
            throw(ArgumentError("compatible Yee requires ordinary Vector populations"))
        _check_particle_storage_axes(ps)
        _require_particle_ordinary_stores(ps, "compatible Yee destination")
        values &&
            !isequal((ps.q, ps.m), st._species_scalars[s]) &&
            throw(ArgumentError("compatible Yee original q/m changed"))
        counts &&
            nparticles(ps) != st._population_counts[s] &&
            throw(ArgumentError("compatible Yee count changed outside init/restore"))
        if sources
            b = st.source_bindings[s]
            isequal(ps.weight, b.weight) && isequal(ps.id, b.id) && isequal(ps.tag, b.tag) ||
                throw(ArgumentError("compatible Yee frozen weights/provenance changed"))
        end
    end
    values && _pyee_particles(st, species)
    return nothing
end
function _pyee_field_values(fields, g)
    _yee_validate_fields(fields, g)
    _pyee_pec(g) && _yee_validate_pec(fields, g)
    if _pyee_1d(g)
        first_value = _exact_rational(first(fields.B[1]))
        all(v -> _exact_rational(v) == first_value, fields.B[1]) ||
            throw(ArgumentError("one-dimensional Bx must be exactly constant"))
    end
    return nothing
end
function _pyee_phase(st::ImplicitYeeEMPICStepper{T}, initialized, time, step, h, report) where {T}
    initialized isa Bool &&
        time isa T &&
        step isa Int &&
        h isa T &&
        isfinite(time) &&
        time >= 0 &&
        step >= 0 &&
        isfinite(h) &&
        _stored_nonnegative(h) || throw(ArgumentError("compatible Yee clock/history is invalid"))
    if step == 0
        _particle_stored_zero(time) && _particle_stored_zero(h) && report === nothing ||
            throw(ArgumentError("unstepped compatible Yee requires zero history and no report"))
    else
        initialized && time > 0 && _stored_positive(h) && h <= time ||
            throw(ArgumentError("advanced compatible Yee requires 0 < last dt <= time"))
        _require_resolved_dt("compatible Yee history", h)
        _pyee_validate_report(st, report, time, step, h)
        _implicit_pic_check_clock(time, step, h)
    end
    return nothing
end
function _pyee_boundary(st)
    st.initialized[] || throw(ArgumentError("initialize compatible Yee before ready use"))
    _pyee_phase(st, true, st.time[], st.step[], st.last_dt[], st.last_report)
    _pyee_field_values(st.fields, st.g)
    orbit = st.orbit_phase
    _pyee_validate_orbit_phase(st, orbit, st.owners, st.time[], st.step[], st.last_dt[])
    _pyee_current_values(st.J, st.g)
    foreach(_pyee_finite, (st.charge_n, st.charge_np1))
    if st.step[] == 0
        all(a -> all(_particle_stored_zero, a), st.J) && isequal(st.charge_n, st.charge_np1) ||
            throw(ArgumentError("unstepped compatible Yee requires zero current/equal charges"))
    else
        report = _pyee_common_report(st.last_report)
        _pyee_check_static_sources(st.owners, st.charge_n, st.charge_np1, st.J, report)
        wall = _pyee_wall_ledger(orbit)
        if orbit === nothing
            _pyee_check_opening_scale(st, st.owners, st.charge_n, report)
        else
            interval =
                orbit isa _PyeePECPhase ? _pyee_pec_opening_interval(orbit) :
                something(_pyee_orbit_state(orbit).interval)
            _pyee_charge_scale(st, interval.fields, st.owners, st.charge_n) ==
            report.charge_scale || throw(
                ArgumentError("compatible Yee opening charge scale differs from its interval"),
            )
            _pyee_check_interval_solution!(st, interval, wall, report)
            _pyee_check_initial_current(st, st.owners, report, st.fields, st.J)
        end
        if wall !== nothing
            _pyee_specular_momentum_matches(
                report.momentum_change,
                wall.wall_impulse,
                wall.lorentz_impulse,
                wall.residual_impulse,
            ) || throw(
                ArgumentError(
                    "compatible PEC accepted wall momentum differs from its solve report",
                ),
            )
        end
        actual = _pyee_constraints(
            st,
            st.fields,
            st.J,
            st.charge_n,
            st.charge_np1,
            st.last_dt[];
            scale = report.charge_scale,
        )
        actual == (report.continuity, report.gauss) ||
            throw(ArgumentError("compatible Yee interval history differs from its report"))
    end
    return nothing
end

# Each population's last leg ends in the recorded nonlinear solution. In a
# reflecting cavity, contacts are ordered by population and particle, and
# each one reverses the normal component in the unfolded chart.
function _pyee_check_interval_solution!(st, interval, wall, report)
    schedule = st.orbit_schedule
    change = _momentum_rational(st.owners)
    offset, particles, event = 0, 0, 1
    for (s, ps) in enumerate(st.owners)
        n = nparticles(ps)
        rows = (particles+1):(particles+n)
        opening = _weighted_velocity_sum(ps.weight, map(v -> view(v, rows), interval.velocity))
        mass = _exact_rational(ps.m)
        change = map((p, old) -> p - mass * old, change, opening)
        particles += n
        legs = schedule === nothing ? 1 : schedule[s]
        offset += 3n * (legs - 1)
        for p in eachindex(ps.weight)
            reflected = false
            if wall !== nothing
                while event <= length(wall.contacts)
                    contact = wall.contacts[event]
                    (contact.population, contact.slot) == (s, p) || break
                    reflected = !reflected
                    event += 1
                end
            end
            for c = 1:3
                value = interval.solution[offset+(c-1)*n+p]
                expected = c == 1 && reflected ? -value : value
                isequal(ps.v[c][p], expected) || throw(
                    ArgumentError(
                        "compatible Yee closing velocities differ from the accepted orbit",
                    ),
                )
            end
        end
        offset += 3n
    end
    change == report.momentum_change ||
        throw(ArgumentError("compatible Yee interval velocities disagree with its momentum change"))
    # The accepted vector stores raw Maxwell rows. Apply the same charge
    # prefix and boundary conditions as the final residual, in private
    # storage, before comparing the fields a subsequent step would use.
    w, g = st.work, st.g
    failure = ArgumentError("compatible Yee closing fields differ from the accepted interval")
    _pyee_unpack_fields!(w, g, interval.solution, offset, interval.fields)
    _pyee_condition_electric!(w, g, st.charge_np1, failure)
    _pyee_condition_magnetic!(w, g, failure)
    isequal(w.endpoint.E, st.fields.E) && isequal(w.endpoint.B, st.fields.B) || throw(failure)
    grid_work =
        _pyee_metric_pair(g, interval.fields.E, st.J, true) +
        _pyee_metric_pair(g, st.fields.E, st.J, true)
    _exact_rational(report.dt) * grid_work == 2 * report.current_work ||
        throw(ArgumentError("compatible Yee current differs from the reported grid work"))
    return nothing
end

function _acquire_pyee!(st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("compatible Yee instance is already in use"))
    return nothing
end
_release_pyee!(st) = (Threads.atomic_xchg!(st.busy, false); nothing)

function _pyee_failure(st, reason, cause = nothing)
    w = st.work
    return ImplicitEMConvergenceError(
        reason,
        (w.velocity_residual, w.electric_residual, w.magnetic_residual),
        w.tolerance,
        w.newton_iterations,
        w.linear_iterations,
        w.residual_evaluations,
        w.backtracks,
        cause,
    )
end
_implicit_pic_residual!(out, st::ImplicitYeeEMPICStepper, z) = _pyee_residual!(out, st, z)
_implicit_pic_final_residual!(out, st::ImplicitYeeEMPICStepper, z) =
    _pyee_residual!(out, st, z; exact = true)
_implicit_pic_failure(st::ImplicitYeeEMPICStepper, reason, cause = nothing) =
    _pyee_failure(st, reason, cause)
_implicit_pic_trial(::ImplicitYeeEMPICStepper, reason) = _CompatibleYeeTrialError(reason)
_implicit_pic_trial_error(::ImplicitYeeEMPICStepper, err) = err isa _CompatibleYeeTrialError
_implicit_pic_scale(st::ImplicitYeeEMPICStepper, i, nv) =
    i <= nv ? st.work.velocity_scale :
    i <= nv + sum(length, st.fields.E) ? st.work.electric_scale : st.work.magnetic_scale
Base.eltype(::_ImplicitHybridJacobian{<:ImplicitYeeEMPICStepper{T}}) where {T} = T
# Enclose sqrt(1 + |u|²/c²) on a local dyadic lattice. Integer square
# root decides both sides directly, independent of global MPFR precision.
function _pyee_gamma_bounds(u2, light2, ::Type{T}) where {T}
    iszero(u2) && return (one(u2), one(u2))
    square = 1 + u2 / light2
    n, d = numerator(square), denominator(square)
    exponent = fld(ndigits(n; base = 2) - ndigits(d; base = 2), 2)
    # Twice the floating significand separates this enclosure from the
    # represented endpoint and current rounding scales.
    shift = 2 * precision(T) - exponent
    if shift >= 0
        numerator_scaled, denominator_scaled = n << (2 * shift), d
    else
        numerator_scaled, denominator_scaled = n, d << (-2 * shift)
    end
    lower = isqrt(div(numerator_scaled, denominator_scaled))
    upper = lower^2 * denominator_scaled == numerator_scaled ? lower : lower + 1
    if shift >= 0
        divisor = BigInt(1) << shift
        return lower // divisor, upper // divisor
    end
    return (lower << -shift) // BigInt(1), (upper << -shift) // BigInt(1)
end

# Scale the dyadic quantum with the gamma exponent. The resulting midpoint
# velocity introduces no unrelated denominator into the sums over markers.
function _pyee_reciprocal_gamma(gamma, ::Type{T}, direction) where {T}
    n, d = numerator(gamma), denominator(gamma)
    shift = 2 * precision(T) + ndigits(n; base = 2) - ndigits(d; base = 2)
    scaled = d << shift
    coefficient = direction === RoundDown ? fld(scaled, n) : cld(scaled, n)
    return coefficient // (BigInt(1) << shift)
end

# The double-doubles of a trial point take the root itself for both bounds.
function _pyee_gamma_bounds(u2::_DoubleDouble, light2::_DoubleDouble, ::Type)
    gamma = sqrt(one(u2) + u2 / light2)
    return gamma, gamma
end
_pyee_reciprocal_gamma(gamma::_DoubleDouble, ::Type, direction) = one(gamma) / gamma

_pyee_proper_velocity(ps, p, Q = _exact_rational) = ntuple(c -> Q(ps.v[c][p]), 3)

function _pyee_stage_gammas!(w, light2, ::Type{T}, schedule = nothing) where {T}
    relativity = w.relativity::_CompatibleYeeRelativisticWork
    # Each population caches its opening gamma in the first leg's slots.
    offset = 0
    for (s, ps) in enumerate(w.old_species)
        for p in eachindex(ps.weight)
            u = _pyee_proper_velocity(ps, p)
            relativity.before[offset+p] = _pyee_gamma_bounds(sum(abs2, u), light2, T)
        end
        count = schedule === nothing ? 1 : schedule[s]
        offset += count * nparticles(ps)
    end
    return nothing
end

function _pyee_relativistic_gradient(gamma0, gamma1, u0, u1, ::Type{T}) where {T}
    reciprocal = _pyee_reciprocal_gamma(gamma0[2] + gamma1[2], T, RoundDown)
    return map((a, b) -> reciprocal * (a + b), u0, u1)
end

function _pyee_relativistic_velocity!(w, old, endpoint, p, index, light2, ::Type{T}) where {T}
    Q = _pyee_number(w)
    u0, u1 = _pyee_proper_velocity(old, p, Q), _pyee_proper_velocity(endpoint, p, Q)
    relativity = w.relativity::_CompatibleYeeRelativisticWork
    gamma1 = _pyee_gamma_bounds(sum(abs2, u1), light2, T)
    relativity.after[index] = gamma1
    velocity = _pyee_relativistic_gradient(relativity.before[index], gamma1, u0, u1, T)
    for c = 1:3
        w.average_velocity[c][index] = velocity[c]
    end
    return nothing
end

_pyee_single_orbit_lift(ideal::Rational{BigInt}, L, period, tiled) =
    tiled ? _periodic_represented_lift(ideal, L) : _pyee_cell_lift(ideal, period, typeof(L))
_pyee_single_orbit_lift(ideal::_DoubleDouble, L, period, tiled) =
    _pyee_cell_lift(ideal, period, typeof(L))

function _pyee_single_orbit_endpoints!(w, st::ImplicitYeeEMPICStepper{T}, z) where {T}
    Q, g = _pyee_number(w), st.g
    tau, light2 = w.tau, Q(st.c)^2
    relativistic = _pyee_is_relativistic(st)
    pec = _pyee_pec(g)
    specular = w.specular
    # Exactly tiled axes keep the canonical lift, so their replay is unchanged.
    tensor = w.tensor
    periods = tensor === nothing ? map(Q, _pyee_period(g)) : tensor.periods
    tiled = map((L, P) -> Q(L) == P, g.L, periods)
    i, offset = 0, 0
    for (old, endpoint) in zip(w.old_species, w.endpoint_species)
        for c = 1:3, p in eachindex(old.weight)
            i += 1
            endpoint.v[c][p] = z[i]
            if !relativistic
                w.average_velocity[c][offset+p] = (Q(old.v[c][p]) + Q(z[i])) / 2
            end
        end
        for p in eachindex(old.weight)
            index = offset + p
            if relativistic
                _pyee_relativistic_velocity!(w, old, endpoint, p, index, light2, T)
            end
            for d in eachindex(g.n)
                x = Q(old.x[d][p])
                represented = if specular !== nothing
                    path = _pyee_specular_path(
                        x,
                        tau * w.average_velocity[d][index],
                        Q(g.L[d]),
                        specular.max_contacts,
                    )
                    specular.paths[index] = path
                    endpoint.v[1][p] *= _pyee_specular_parity(path)
                    ideal = path.finish
                    _pyee_pec_endpoint(path.finish, g.L[d])
                else
                    ideal = _coordinate_eval(Val(true), x, w.average_velocity[d][index], tau)
                    if pec
                        _pyee_pec_endpoint(ideal, g.L[d])
                    else
                        _pyee_single_orbit_lift(ideal, g.L[d], periods[d], tiled[d])
                    end
                end
                endpoint.x[d][p] = represented.wrapped
                w.lift[d][index] = represented.lifted
                w.path_error[d][index] = represented.lifted - ideal
            end
        end
        offset += nparticles(old)
    end
    return i
end

function _pyee_single_orbit_force!(out::Vector{T}, w, z, v_scale) where {T}
    Q = _pyee_number(w)
    tau = w.tau
    i, offset = 0, 0
    exact_v = Q(false)
    for (s, old) in enumerate(w.old_species)
        n = nparticles(old)
        for p in eachindex(old.weight)
            index = offset + p
            velocity = ntuple(c -> w.average_velocity[c][index], 3)
            electric = ntuple(c -> w.Ep[c][index], 3)
            magnetic = ntuple(c -> w.Bp[c][index], 3)
            _, parts = _euler_kick_parts(
                velocity...,
                electric...,
                magnetic...,
                tau * w.factors[s],
                Val(:predict),
            )
            for c = 1:3
                target = i + (c - 1) * n + p
                exact = Q(z[target]) - Q(old.v[c][p]) - parts[c+3]
                w.force_residual[c][index] = exact
                normalized = exact / v_scale
                value = _from_exact(T, normalized)
                isfinite(value) || throw(_CompatibleYeeTrialError(:residual_range))
                out[target] = value
                exact_v = max(exact_v, abs(normalized))
            end
        end
        i += 3n
        offset += n
    end
    return exact_v
end

function _pyee_residual!(
    out::Vector{T},
    st::ImplicitYeeEMPICStepper{T},
    z::Vector{T};
    exact::Bool = st.work.exact_trials,
) where {T}
    w = st.work
    w.residual_evaluations = Base.checked_add(w.residual_evaluations, 1)
    w.velocity_residual = w.electric_residual = w.magnetic_residual = T(Inf)
    all(isfinite, z) || throw(_CompatibleYeeTrialError(:iterate_range))
    metrics = exact ? nothing : _pyee_trial_residual!(out, st, z)
    metrics === nothing || return map(x -> _from_exact(T, x), metrics)
    w.exact_residuals = _pyee_evaluate_residual!(out, w, st, z)
    return map(x -> _from_exact(T, x), w.exact_residuals)
end

# The residual in double-doubles, or `nothing` where only exact numbers can decide whether the
# point lies in the domain of the model.
function _pyee_trial_residual!(out, st, z)
    w = st.work
    try
        return _pyee_evaluate_residual!(out, _PyeeTrialWork(w, w.trial_numbers), st, z)
    catch err
        err isa Union{_CompatibleYeeTrialError,InexactError,OverflowError} || rethrow()
        return nothing
    end
end

function _pyee_unpack_fields!(w, g, z, i, opening)
    for c = 1:3, index in eachindex(w.endpoint.E[c])
        i += 1
        w.endpoint.E[c][index] = z[i]
    end
    if _pyee_1d(g)
        copyto!(w.endpoint.B[1], opening.B[1])
        fill!(w.exact_magnetic_residual[1], _pyee_number(w)(false))
    end
    for c in _pyee_magnetic_components(g), index in eachindex(w.endpoint.B[c])
        i += 1
        w.endpoint.B[c][index] = z[i]
    end
    return nothing
end

function _pyee_evaluate_residual!(
    out::Vector{T},
    w,
    st::ImplicitYeeEMPICStepper{T},
    z::Vector{T},
) where {T}
    Q, g = _pyee_number(w), st.g
    tau, light2 = w.tau, Q(st.c)^2
    v_scale, e_scale, b_scale = Q(w.velocity_scale), Q(w.electric_scale), Q(w.magnetic_scale)
    i = if w.orbits === nothing
        _pyee_single_orbit_endpoints!(w, st, z)
    else
        _pyee_orbit_endpoints!(w, st, z)
    end
    _pyee_unpack_fields!(w, g, z, i, w.old_fields)
    orbit = w.orbits
    if orbit === nothing
        _pyee_charge!(w.charge1, w.endpoint_species, st, w)
    else
        _pyee_orbit_charge!(w.charge1, w.endpoint_species, orbit.endpoint, st, w)
    end
    failure = _CompatibleYeeTrialError(:field_range)
    _pyee_condition_electric!(w, g, w.charge1, failure)
    _pyee_condition_magnetic!(w, g, failure)
    for c = 1:3, index in eachindex(w.endpoint.E[c])
        w.mean_E[c][index] = (Q(w.old_fields.E[c][index]) + Q(w.endpoint.E[c][index])) / 2
    end
    for c = 1:3, index in eachindex(w.endpoint.B[c])
        w.mean_B[c][index] = (Q(w.old_fields.B[c][index]) + Q(w.endpoint.B[c][index])) / 2
    end
    if orbit isa _PyeeOrbitWork
        if w.specular !== nothing
            _pyee_couple_specular!(w, g, st.shape, z, st.orbit_schedule)
        elseif _pyee_pec(g)
            _pyee_couple_cavity_legs!(w, st, orbit)
        else
            _pyee_couple_orbits!(w, st)
        end
    elseif orbit isa _PyeeTensorOrbitWork
        _pyee_couple_tensor_orbits!(w, st, orbit)
    elseif g isa NonuniformYeeGrid
        if w.specular === nothing
            _pyee_couple_nonuniform!(w)
        else
            _pyee_couple_specular!(w, g, st.shape, z, nothing)
        end
    elseif g isa YeeGrid{1}
        if w.specular !== nothing
            _pyee_couple_specular!(w, g, st.shape, z, nothing)
        elseif _pyee_pec(g)
            _pyee_couple_pec!(w, g, st.shape)
        else
            _pyee_couple!(w, w.old_species, g, st.shape, st.max_orbit_segments)
        end
    else
        _pyee_couple_tensor!(w, w.old_species, g, st.max_orbit_segments)
    end
    for c = 1:3, index in eachindex(w.current[c])
        value = _from_exact(T, w.exact_current[c][index])
        isfinite(value) || throw(_CompatibleYeeTrialError(:current_range))
        w.current[c][index] = value
    end
    exact_v =
        w.orbits === nothing ? _pyee_single_orbit_force!(out, w, z, v_scale) :
        _pyee_orbit_force!(out, w, st, z, v_scale)
    i = 3length(w.Ep[1])
    exact_e = exact_b = Q(false)
    for c = 1:3, index in CartesianIndices(w.endpoint.E[c])
        i += 1
        curl = _yee_curl_of(Q, w.mean_B, index, c, g, false)
        exact =
            Q(z[i]) - Q(w.old_fields.E[c][index]) - tau * (light2 * curl - Q(w.current[c][index]))
        w.exact_electric_residual[c][index] =
            Q(w.endpoint.E[c][index]) - Q(w.old_fields.E[c][index]) -
            tau * (light2 * curl - Q(w.current[c][index]))
        normalized = exact / e_scale
        value = _from_exact(T, normalized)
        isfinite(value) || throw(_CompatibleYeeTrialError(:residual_range))
        out[i] = value
        exact_e = max(exact_e, abs(normalized))
    end
    for c in _pyee_magnetic_components(g), index in CartesianIndices(w.endpoint.B[c])
        i += 1
        curl = _yee_curl_of(Q, w.mean_E, index, c, g, true)
        exact = Q(z[i]) - Q(w.old_fields.B[c][index]) + tau * curl
        w.exact_magnetic_residual[c][index] =
            Q(w.endpoint.B[c][index]) - Q(w.old_fields.B[c][index]) + tau * curl
        normalized = exact / b_scale
        value = _from_exact(T, normalized)
        isfinite(value) || throw(_CompatibleYeeTrialError(:residual_range))
        out[i] = value
        exact_b = max(exact_b, abs(normalized))
    end
    return exact_v, exact_e, exact_b
end
_pyee_charge_scale(st, fields, species, charge) = _pyee_charge_scale(st.g, fields, species, charge)

function _pyee_charge_floor(species, charge)
    Q = _exact_rational
    magnitude = sum(
        (abs(Q(ps.q) * Q(weight)) for ps in species for weight in ps.weight);
        init = zero(Rational{BigInt}),
    )
    return max(one(Rational{BigInt}), magnitude, maximum(abs, charge))
end

function _pyee_charge_scale(g::YeeGrid, fields, species, charge)
    Q = _exact_rational
    volume = prod(Q, g.dx)
    incidence = maximum(CartesianIndices(charge)) do i
        axis_sum = sum(eachindex(g.n)) do d
            return abs(_yee_difference_exact(fields.E[d], i, d, g, false))
        end
        return volume * axis_sum
    end
    return max(_pyee_charge_floor(species, charge), incidence)
end

# Periodic single-orbit records omit the opening fields. Only the absolute
# flux differences can raise the scale above the charge floor. Each face
# field is bounded by the opening electric scale. In 1D there is no
# cancellation between axes, so opening Gauss gives a second bound.
function _pyee_check_opening_scale(st, species, charge, report)
    scale = report.charge_scale
    floor = _pyee_charge_floor(species, charge)
    scale == floor && return nothing
    Q = _exact_rational
    spacing = map(Q, st.g.dx)
    volume = prod(spacing)
    flux = 2 * Q(report.scales[2]) * sum(h -> volume / h, spacing)
    floor < scale <= flux && (
        !_pyee_1d(st.g) || scale <= maximum(abs, charge) + sum(Q, st.constraint_tolerances) * scale
    ) ||
        throw(ArgumentError("compatible Yee opening charge scale is inconsistent with its sources"))
    return nothing
end
function _pyee_stage!(st::ImplicitYeeEMPICStepper{T}, species, h::T; initial = false) where {T}
    _pyee_reserve!(st, species)
    w = st.work
    foreach(copyto!, _pyee_fields(w.old_fields), _pyee_fields(st.fields))
    foreach(copyto!, _pyee_fields(w.endpoint), _pyee_fields(st.fields))
    _pyee_stage_orbit!(st, species, initial)
    return _pyee_stage_values!(st, h)
end

function _pyee_stage_values!(st::ImplicitYeeEMPICStepper{T}, h::T) where {T}
    w, Q = st.work, _exact_rational
    species = w.old_species
    w.h, w.tau = h, Q(h)
    if _pyee_is_relativistic(st)
        _pyee_stage_gammas!(w, Q(st.c)^2, T, st.orbit_schedule)
    end
    for s in eachindex(species)
        w.factors[s] = _boris_exact_factor(_validated_boris_factor(species[s]))
    end
    w.velocity_scale = max(
        one(T),
        maximum((maximum(abs, a; init = zero(T)) for ps in species for a in ps.v); init = zero(T)),
    )
    w.electric_scale = max(one(T), maximum(a -> maximum(abs, a), w.old_fields.E))
    w.magnetic_scale = max(one(T), maximum(a -> maximum(abs, a), w.old_fields.B))
    w.initial_residual = w.tolerance = zero(T)
    w.velocity_residual = w.electric_residual = w.magnetic_residual = T(Inf)
    w.exact_residuals = ntuple(_ -> zero(Rational{BigInt}), 3)
    w.newton_iterations = w.linear_iterations = w.residual_evaluations = w.backtracks = 0
    orbit = w.orbits
    if orbit === nothing
        _pyee_charge!(w.charge0, species, st)
    else
        _pyee_orbit_charge!(w.charge0, species, orbit.opening, st)
    end
    w.charge_scale = _pyee_charge_scale(st, w.old_fields, species, w.charge0)
    i = 0
    schedule = st.orbit_schedule
    for (s, ps) in enumerate(species)
        iszero(nparticles(ps)) && continue
        count = schedule === nothing ? 1 : schedule[s]
        for _ = 1:count, c = 1:3, value in ps.v[c]
            i += 1
            w.z[i] = value
        end
    end
    magnetic = map(c -> w.old_fields.B[c], _pyee_magnetic_components(st.g))
    for component in (w.old_fields.E..., magnetic...), value in component
        i += 1
        w.z[i] = value
    end
    _pyee_stage_trial_numbers!(w)
    return nothing
end

# Convert what stays the same during a solve.
function _pyee_stage_trial_numbers!(w)
    numbers = w.trial_numbers
    numbers.tau = _DoubleDouble(w.tau)
    map!(_DoubleDouble, numbers.factors, w.factors)
    relativity, orbit = w.relativity, w.orbits
    if relativity !== nothing
        # Only the first substep of an orbit has its opening factor yet.
        before = something(numbers.relativity).before
        for i in eachindex(before, relativity.before)
            isassigned(relativity.before, i) || continue
            before[i] = map(_DoubleDouble, relativity.before[i])
        end
    end
    if orbit !== nothing
        opening = something(numbers.orbits).opening
        for (row, exact) in zip(_pyee_orbit_axes(opening), _pyee_orbit_axes(orbit.opening))
            map!(_DoubleDouble, row, exact)
        end
    end
    return nothing
end

function _pyee_gauss_ex!(w, g, charge::Vector, mean, failure)
    n, Q = g.n[1], _pyee_number(w)
    T = eltype(w.endpoint.E[1])
    prefix = w.exact_electric_residual[1]
    prefix[1] = Q(false)
    for i = 2:n
        prefix[i] = prefix[i-1] + charge[i]
    end
    prefix_mean = _pyee_ex_mean(g, prefix, Q)
    for i = 1:n
        value = _from_exact(T, mean + prefix[i] - prefix_mean)
        isfinite(value) || throw(failure)
        w.endpoint.E[1][i] = value
    end
    return nothing
end
_pyee_ex_mean(g::YeeGrid{1}, row, Q) = sum(Q, row) / g.n[1]

_pyee_condition_electric!(w, g::YeeGrid{1}, charge, failure) =
    _pyee_condition_1d_electric!(w, g, charge, failure)
_pyee_condition_electric!(w, g::NonuniformYeeGrid, charge, failure) =
    _pyee_condition_1d_electric!(w, g, charge, failure)

function _pyee_condition_1d_electric!(w, g, charge, failure)
    mean = _pyee_ex_mean(g, w.endpoint.E[1], _pyee_number(w))
    _pyee_gauss_ex!(w, g, charge, mean, failure)
    if _pyee_pec(g)
        for c = 2:3
            component = w.endpoint.E[c]
            component[1] = component[end] = zero(eltype(component))
        end
    end
    return nothing
end
function _pyee_condition_electric!(w, g::YeeGrid, charge, failure)
    return _pyee_tensor_divergence!(
        w.endpoint.E,
        w.exact_electric_residual,
        charge,
        g,
        false,
        failure,
    )
end
_pyee_condition_magnetic!(w, g::YeeGrid{1}, failure) = nothing
_pyee_condition_magnetic!(w, g::NonuniformYeeGrid, failure) = nothing
_pyee_condition_magnetic!(w, g::YeeGrid, failure) =
    _pyee_tensor_divergence!(w.endpoint.B, w.exact_magnetic_residual, nothing, g, true, failure)
_pyee_divergence(fields, i, g, forward, Q = _ExactNumber()) =
    sum(d -> _yee_difference_of(Q, fields[d], i, d, g, forward), eachindex(g.n))

function _pyee_commit!(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D},
    prepared::Vector{_ElectrostaticHostParticle{D,T}},
    counts::Vector{Int},
    bindings::Vector{_ImplicitEMBinding{T}},
    fields::YeeFields{D,T},
    current::NTuple{3,Array{T,D}},
    charge0::Array{Rational{BigInt},D},
    charge1::Array{Rational{BigInt},D},
    time::T,
    count::Int,
    h::T,
    report::Union{Nothing,CompatibleYeeSolveReport{T},RelativisticYeeSolveReport{T}},
    orbit_phase::Union{Nothing,_PyeeIntervalPhase{D,T}},
) where {T,S,K,M,D}
    for s in eachindex(st.owners)
        _publish_particle_replacement!(st.owners[s], prepared[s])
        st.owners[s].q, st.owners[s].m = st._species_scalars[s]
    end
    foreach(copyto!, _pyee_fields(st.fields), _pyee_fields(fields))
    foreach(copyto!, st.J, current)
    copyto!(st.charge_n, charge0)
    copyto!(st.charge_np1, charge1)
    copyto!(st._population_counts, counts)
    bindings === st.source_bindings || copyto!(st.source_bindings, bindings)
    st.last_report = report
    st.orbit_phase = orbit_phase
    st.time[] = time
    st.step[] = count
    st.last_dt[] = h
    st.initialized[] = true
    return st
end

"""
    ImplicitYeeEMPICStepper(g::YeeGrid, species; shape, c=1,
                            kinematics=:nonrelativistic, background_charge=0,
                            preconditioner=:identity, subcycles=1,
                            particle_boundary=:periodic, max_wall_contacts=nothing, kwargs...)

Synchronous CPU cloud midpoint PIC with three velocity components. The
stepper supports periodic Yee grids in one, two or three spatial dimensions
and an exactly tiled one-dimensional homogeneous PEC cavity. Paired orbit current and electric
gather share exact coefficients. The periodic system uses the exact cell
period `P = n*dx` on every axis, which may differ from the rounded stored `L`.
Requires positions in `[0,P)`, cloud half-width `0 < a <= P` on every axis
and exact neutrality. Supply a single `YeeTriangularCloud` for all axes, or in
2D and 3D a tuple with one `YeeTriangularCloud` per axis.
`background_charge` is an optional fixed
signed charge density, either a uniform scalar or an ordinary grid-precision
array of nodal dual-cell densities. Its exact integral participates in neutrality.
The orbit integrals retain signed full-period windings in 1D. In 2D and 3D,
exact tensor integration admits at most
`max_orbit_segments` segments per path (default 4096).
One-dimensional Bx may be a nonzero constant.
With `kinematics=:relativistic`, particle velocity slots store synchronized
proper velocity `u=p/m`. The path, full Lorentz force and current share the
relativistic discrete work gradient.
Use `preconditioner=:vacuum_maxwell` for a right preconditioner on the
prefix-conditioned Yee field block.
`subcycles` can be a power of two or a tuple of power-of-two counts in
population order. Chained trajectories use exact wrapped coordinates and one
shared macro field solve with either velocity or proper momentum.
Set `particle_boundary=:reject` for a PEC cavity. Each straight particle interval stays in
`[0,L]` and keeps its original population. The fields admit zero tangential E
at the plates and zero Bx. The interior Gauss rows condition the longitudinal
field while the plate fluxes define the induced surface charges.
`particle_boundary=:specular` instead folds a common implicit orbit through
lossless wall contacts. `max_wall_contacts` limits contacts per particle in
one interval and defaults to 32. Both kinematics share the reflecting chart
and the identity preconditioner. Either boundary accepts `subcycles`, with the
contact limit counted over all legs of an interval. A `NonuniformYeeGrid`
supports both boundaries, and event-free orbits without subcycles can use
`orbit_tiles` CPU tasks.
See docs/IMPLICIT_YEE_EM.md for the represented equations and acceptance scope.
"""
function ImplicitYeeEMPICStepper(g::YeeGrid{D,T}, species; kwargs...) where {D,T}
    return _pyee_construct(g, Val(D), T, species; kwargs...)
end

function ImplicitYeeEMPICStepper(
    g::NonuniformYeeGrid{T},
    species;
    particle_boundary::Symbol = :reject,
    kwargs...,
) where {T}
    return _pyee_construct(deepcopy(g), Val(1), T, species; particle_boundary, kwargs...)
end

function _pyee_construct(
    g,
    ::Val{D},
    ::Type{T},
    species;
    shape,
    c = 1,
    kinematics::Symbol = :nonrelativistic,
    background_charge = 0,
    nonlinear_rtol = sqrt(eps(T)),
    nonlinear_atol = 64eps(T),
    max_newton = 20,
    max_linear = 200,
    memory = 20,
    max_backtrack = 12,
    max_jv_shrink = 8,
    preconditioner = :identity,
    constraint_rtol = 256eps(T),
    constraint_atol = zero(T),
    max_orbit_segments = nothing,
    subcycles = 1,
    particle_boundary::Symbol = :periodic,
    max_wall_contacts = nothing,
    orbit_tiles::Integer = 1,
) where {D,T}
    _pyee_stepper_geometry(g, shape)
    if g isa NonuniformYeeGrid
        !(orbit_tiles isa Bool) && 1 <= orbit_tiles <= typemax(Int) ||
            throw(ArgumentError("nonuniform implicit PEC orbit_tiles must be a positive integer"))
        Base.checked_mul(Int(orbit_tiles), g.n[1])
    elseif orbit_tiles != 1
        throw(ArgumentError("orbit_tiles applies to nonuniform implicit PEC"))
    end
    if _pyee_pec(g)
        particle_boundary in (:reject, :specular) || throw(
            ArgumentError(
                "compatible implicit PEC requires particle_boundary=:reject or :specular",
            ),
        )
    else
        particle_boundary === :periodic ||
            throw(ArgumentError("periodic compatible Yee requires particle_boundary=:periodic"))
    end
    wall_budget = if particle_boundary === :specular
        max_wall_contacts isa Bool &&
            throw(ArgumentError("compatible PEC contact budget must be an integer"))
        max_wall_contacts === nothing ? 32 :
        _require_positive_intlike("compatible PEC wall contact budget", max_wall_contacts)
    else
        max_wall_contacts === nothing || throw(
            ArgumentError(
                "compatible PEC wall contact budget requires particle_boundary=:specular",
            ),
        )
        nothing
    end
    preconditioner in (:identity, :vacuum_maxwell) ||
        throw(ArgumentError("compatible Yee preconditioner must be :identity or :vacuum_maxwell"))
    maxwell = preconditioner === :vacuum_maxwell
    !_pyee_pec(g) ||
        !maxwell ||
        throw(ArgumentError("compatible implicit PEC requires the identity preconditioner"))
    background = _pyee_background(g, background_charge)
    limit = if D == 1
        max_orbit_segments === nothing ||
            throw(ArgumentError("max_orbit_segments applies to compatible Yee in 2D and 3D"))
        0
    elseif max_orbit_segments === nothing
        4096
    else
        max_orbit_segments isa Integer &&
            !(max_orbit_segments isa Bool) &&
            1 <= max_orbit_segments <= div(typemax(Int), 3 * D) || throw(
            ArgumentError("max_orbit_segments must be a positive integer within the storage range"),
        )
        Int(max_orbit_segments)
    end
    kinematics in (:nonrelativistic, :relativistic) ||
        throw(ArgumentError("compatible Yee kinematics must be :nonrelativistic or :relativistic"))
    mode = Val(kinematics)
    species isa Vector{<:ParticleSet{D,T}} &&
        all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) || throw(
        ArgumentError(
            "compatible Yee requires a typed ordinary Vector of Vector-backed populations",
        ),
    )
    speed = _require_finite_positive_real("compatible Yee c", c, T)
    controls = _implicit_pic_controls(
        T,
        nonlinear_rtol,
        nonlinear_atol,
        max_newton,
        max_linear,
        memory,
        max_backtrack,
        max_jv_shrink,
        "compatible implicit Yee",
    )
    constraints = _implicit_em_constraint_controls(T, constraint_rtol, constraint_atol)
    owners = _ElectrostaticHostParticle{D,T}[ps for ps in species]
    schedule = _pyee_orbit_schedule(subcycles, length(owners))
    orbit_tiles == 1 ||
        (schedule === nothing && wall_budget === nothing) ||
        throw(ArgumentError("orbit_tiles requires event-free orbits without subcycles"))
    scalars = Tuple{T,T}[(ps.q, ps.m) for ps in owners]
    bindings = _implicit_em_bindings(owners)
    config = _pyee_configuration(
        g,
        shape,
        speed,
        scalars,
        controls,
        constraints,
        mode,
        limit,
        background,
        maxwell,
        schedule,
        wall_budget,
        Int(orbit_tiles),
    )
    st = ImplicitYeeEMPICStepper{
        T,
        typeof(shape),
        typeof(config),
        typeof(mode),
        D,
        typeof(background),
        typeof(g),
    }(
        g,
        shape,
        speed,
        YeeFields(g),
        ntuple(c -> zeros(T, _yee_shape(g, true, c)), 3),
        zeros(Rational{BigInt}, _pyee_charge_shape(g)),
        zeros(Rational{BigInt}, _pyee_charge_shape(g)),
        owners,
        Tuple(owners),
        scalars,
        Int[nparticles(ps) for ps in owners],
        bindings,
        controls,
        constraints,
        config,
        mode,
        background,
        limit,
        schedule,
        _CompatibleYeeWork(
            g,
            Val(D),
            T,
            shape,
            owners,
            controls,
            mode,
            maxwell,
            schedule,
            wall_budget,
            Int(orbit_tiles),
        ),
        Ref(false),
        Ref(zero(T)),
        Ref(0),
        Ref(zero(T)),
        nothing,
        _pyee_initial_phase(schedule, g, wall_budget),
        Threads.Atomic{Bool}(false),
    )
    _pyee_reserve!(st, owners)
    _pyee_binding(st, species)
    return st
end
function init!(st::ImplicitYeeEMPICStepper{T}, species::AbstractVector) where {T}
    _acquire_pyee!(st)
    try
        _pyee_binding(st, species; counts = false, sources = false)
        _pyee_field_values(st.fields, st.g)
        _pyee_stage!(st, species, zero(T); initial = true)
        w = st.work
        _pyee_condition_electric!(
            w,
            st.g,
            w.charge0,
            ArgumentError("compatible Yee initial electric field does not round finite"),
        )
        copyto!(w.charge1, w.charge0)
        foreach(a -> fill!(a, zero(T)), w.current)
        _pyee_final_constraints(st; continuity = false)
        prepared, counts = _implicit_em_replacements(w.endpoint_species)
        bindings = _implicit_em_bindings(w.endpoint_species)
        return _pyee_commit!(
            st,
            prepared,
            counts,
            bindings,
            w.endpoint,
            w.current,
            w.charge0,
            w.charge1,
            zero(T),
            0,
            zero(T),
            nothing,
            _pyee_capture_orbit_phase(st; initial = true),
        )
    finally
        _release_pyee!(st)
    end
end
# Solve with trial points in double-doubles. They have far more digits than any tolerance
# needs, but an orbit shorter than about 1e-23 of a cell can lose them. A solve that fails is
# therefore repeated in exact numbers, which decide whether the failure is real.
function _pyee_solve!(st, ::Type{T}) where {T}
    w = st.work
    try
        return _implicit_pic_solve!(st, T)
    catch err
        err isa ImplicitEMConvergenceError || rethrow()
    end
    _pyee_stage_values!(st, w.h)
    w.exact_trials = true
    try
        return _implicit_pic_solve!(st, T)
    finally
        w.exact_trials = false
    end
end

function step!(st::ImplicitYeeEMPICStepper{T}, species::AbstractVector, dt::Real) where {T}
    _acquire_pyee!(st)
    try
        _pyee_binding(st, species)
        _pyee_boundary(st)
        h = _validated_step_dt(T, dt, 1; min_NB = 1, name = "compatible implicit Yee step!")
        iszero(h) &&
            !iszero(dt) &&
            throw(ArgumentError("compatible Yee nonzero dt must survive conversion"))
        iszero(h) || _pyee_check_orbit_duration(st, h, dt)
        _pyee_stage!(st, species, h)
        _pyee_ready!(st)
        iszero(h) && return st
        time, count = _validated_step_clock(st.time[], st.step[], h, 1)
        _pyee_solve!(st, T)
        report = try
            _pyee_report(st, time, count)
        catch err
            err isa _CompatibleYeeTrialError || rethrow()
            throw(_pyee_failure(st, :endpoint_domain, CapturedException(err, catch_backtrace())))
        end
        prepared, counts = _implicit_em_replacements(st.work.endpoint_species)
        return _pyee_commit!(
            st,
            prepared,
            counts,
            st.source_bindings,
            st.work.endpoint,
            st.work.current,
            st.work.charge0,
            st.work.charge1,
            time,
            count,
            h,
            report,
            _pyee_capture_orbit_phase(st),
        )
    finally
        _release_pyee!(st)
    end
end

include("implicit_yee_em_tensor.jl")
include("implicit_yee_em_preconditioner.jl")

include("implicit_yee_em_nonuniform.jl")
