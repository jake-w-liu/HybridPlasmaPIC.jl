# Synchronous mixed-SBP/Fourier Hall family. Its numerical reservoir map is
# deliberately separate from periodic leapfrog and reduced PerpShock methods.
const _OpenHallQ = Rational{BigInt}

"One fixed inward Maxwellian numerical reservoir at one open x face."
struct OpenHallReservoir{T<:Union{Float32,Float64}}
    density::T
    drift::T
    spread::T
    tangent_drift::NTuple{2,T}
    tangent_spread::NTuple{2,T}
    weight::T
    tag::UInt32
end

function _open_hall_source(source::OpenHallReservoir{T}) where {T}
    all(
        isfinite,
        (
            source.density,
            source.drift,
            source.spread,
            source.tangent_drift...,
            source.tangent_spread...,
            source.weight,
        ),
    ) || throw(ArgumentError("open Hall source parameters must be finite"))
    source.density >= 0 &&
        source.spread >= 0 &&
        all(>=(zero(T)), source.tangent_spread) &&
        source.weight > 0 || throw(
        ArgumentError("open Hall source densities/spreads must be nonnegative and weight positive"),
    )
    flux = flux_per_density(source.drift, source.spread)
    isfinite(flux) && flux >= 0 ||
        throw(ArgumentError("open Hall source flux crosses its finite represented boundary"))
    return flux
end

function OpenHallReservoir(
    density::T,
    drift::T,
    spread::T;
    tangent_drift = (zero(T), zero(T)),
    tangent_spread = (zero(T), zero(T)),
    weight::T = one(T),
    tag::UInt32 = UInt32(0),
) where {T<:Union{Float32,Float64}}
    tangent_drift isa NTuple{2,T} && tangent_spread isa NTuple{2,T} ||
        throw(ArgumentError("open Hall source records require one Float32/64 precision"))
    source =
        OpenHallReservoir{T}(density, drift, spread, tangent_drift, tangent_spread, weight, tag)
    _open_hall_source(source)
    return source
end

# Fixed-size signed aggregates, not an append-only event history.
struct _OpenHallExchange
    count::BigInt
    mass::_OpenHallQ
    charge::_OpenHallQ
    momentum::NTuple{3,_OpenHallQ}
    kinetic::_OpenHallQ
end
_OpenHallExchange() = _OpenHallExchange(
    BigInt(0),
    zero(_OpenHallQ),
    zero(_OpenHallQ),
    ntuple(_ -> zero(_OpenHallQ), 3),
    zero(_OpenHallQ),
)
function _open_hall_exchange_add(a::_OpenHallExchange, b::_OpenHallExchange, sign = 1)
    return _OpenHallExchange(
        a.count + sign * b.count,
        a.mass + sign * b.mass,
        a.charge + sign * b.charge,
        ntuple(c -> a.momentum[c] + sign * b.momentum[c], 3),
        a.kinetic + sign * b.kinetic,
    )
end

include("../boundaries/open_hall_ion_wall.jl")

struct _OpenHallFieldLedger
    delta_magnetic::_OpenHallQ
    raw_power::_OpenHallQ
    current_work::_OpenHallQ
    outward_poynting::_OpenHallQ
    raw_identity_defect::_OpenHallQ
    sat_work::_OpenHallQ
    assembly_work::_OpenHallQ
    rate_projection_work::_OpenHallQ
    rk_defect::_OpenHallQ
    endpoint_projection_work::_OpenHallQ
    stage_projection_energy::_OpenHallQ
end
_OpenHallFieldLedger() = _OpenHallFieldLedger(ntuple(_ -> zero(_OpenHallQ), 11)...)
_open_hall_field_add(a::_OpenHallFieldLedger, b::_OpenHallFieldLedger) =
    _OpenHallFieldLedger(ntuple(i -> getfield(a, i) + getfield(b, i), 11)...)

struct _OpenHallCumulative
    duration::_OpenHallQ
    field::_OpenHallFieldLedger
    kick_energy::_OpenHallQ
    kick_work::_OpenHallQ
    kick_momentum::NTuple{3,_OpenHallQ}
    event_energy::_OpenHallQ
    electron_enthalpy::NTuple{2,_OpenHallQ}
    energy_residual::NTuple{2,_OpenHallQ}
end
_OpenHallCumulative() = _OpenHallCumulative(
    zero(_OpenHallQ),
    _OpenHallFieldLedger(),
    zero(_OpenHallQ),
    zero(_OpenHallQ),
    ntuple(_ -> zero(_OpenHallQ), 3),
    zero(_OpenHallQ),
    (zero(_OpenHallQ), zero(_OpenHallQ)),
    (zero(_OpenHallQ), zero(_OpenHallQ)),
)

"Detached scalar record of one accepted OpenHallHybrid interval; no borrowed work arrays."
struct OpenHallStepReport{T}
    step::Int
    time::T
    dt::T
    level::Int
    segments::Int
    rhs_evaluations::Int
    field_projections::Int
    rate_projections::Int
    uniform_requests::Int
    births::Int
    exits::Int
    error::_OpenHallQ
    tolerance::_OpenHallQ
    worst_constraint::_OpenHallQ
    worst_equation::_OpenHallQ
    worst_work::_OpenHallQ
    field::_OpenHallFieldLedger
    kick_energy::_OpenHallQ
    kick_work::_OpenHallQ
    kick_momentum::NTuple{3,_OpenHallQ}
    event_energy::_OpenHallQ
    energy_before::NTuple{2,_OpenHallQ}
    energy_after::NTuple{2,_OpenHallQ}
    energy_change::NTuple{2,_OpenHallQ}
    electron_enthalpy::NTuple{2,_OpenHallQ}
    energy_residual::NTuple{2,_OpenHallQ}
    grid_charge_before::_OpenHallQ
    grid_charge_after::_OpenHallQ
    physical_charge_before::_OpenHallQ
    physical_charge_after::_OpenHallQ
    clock_rounding::_OpenHallQ
end

struct _OpenHallControls{T,P}
    field_rtol::T
    field_atol::T
    max_levels::Int
    max_births::Int
    max_particles::Int
    max_draws::Int
    log_bits::Int
    projection::P
end

mutable struct _OpenHallWorkspace{D,T,H,P,I}
    endpoint::HybridFields{D,T}
    force::HybridFields{D,T}
    hall::H
    projection::P
    inertia::I
    base::NTuple{3,Array{T,D}}
    coarse::NTuple{3,Array{T,D}}
    half::NTuple{3,Array{T,D}}
    fine::NTuple{3,Array{T,D}}
    stage::NTuple{3,Array{T,D}}
    raw::NTuple{3,Array{T,D}}
    combined::NTuple{3,Array{T,D}}
    sat::NTuple{3,Array{T,D}}
    rates::NTuple{4,NTuple{3,Array{T,D}}}
    moment::NTuple{4,Array{_OpenHallQ,D}}
    Ep::NTuple{3,Vector{T}}
    Bp::NTuple{3,Vector{T}}
    rhs_evaluations::Int
    field_projections::Int
    rate_projections::Int
    worst_constraint::_OpenHallQ
    worst_equation::_OpenHallQ
    worst_work::_OpenHallQ
end

struct _OpenHallThermalLedger
    delta_energy::_OpenHallQ
    pressure_work::_OpenHallQ
    outward_enthalpy::NTuple{2,_OpenHallQ}
    spatial_defect::_OpenHallQ
    rk_defect::_OpenHallQ
end

function _OpenHallThermalLedger()
    z = zero(_OpenHallQ)
    return _OpenHallThermalLedger(z, z, (z, z), z, z)
end

_open_hall_thermal_add(::Nothing, ::Nothing) = nothing
function _open_hall_thermal_add(
    ::Union{Nothing,_OpenHallThermalLedger},
    ::Union{Nothing,_OpenHallThermalLedger},
)
    throw(ArgumentError("open Hall thermal stage receipts must share their active policy"))
end
function _open_hall_thermal_add(a::_OpenHallThermalLedger, b::_OpenHallThermalLedger)
    return _OpenHallThermalLedger(
        a.delta_energy + b.delta_energy,
        a.pressure_work + b.pressure_work,
        map(+, a.outward_enthalpy, b.outward_enthalpy),
        a.spatial_defect + b.spatial_defect,
        a.rk_defect + b.rk_defect,
    )
end

struct _OpenHallThermalHistory
    initial_energy::_OpenHallQ
    last::_OpenHallThermalLedger
    cumulative::_OpenHallThermalLedger
    error::_OpenHallQ
    tolerance::_OpenHallQ
end

struct _OpenHallConductionLedger
    energy_defect::_OpenHallQ
    ideal_entropy::_OpenHallQ
    represented_entropy::_OpenHallQ
end
_OpenHallConductionLedger() = _OpenHallConductionLedger(ntuple(_ -> zero(_OpenHallQ), 3)...)

_open_hall_conduction_add(::Nothing, ::Nothing) = nothing
function _open_hall_conduction_add(a::_OpenHallConductionLedger, b::_OpenHallConductionLedger)
    return _OpenHallConductionLedger(
        a.energy_defect + b.energy_defect,
        a.ideal_entropy + b.ideal_entropy,
        a.represented_entropy + b.represented_entropy,
    )
end

struct _OpenHallConductionHistory
    last::_OpenHallConductionLedger
    cumulative::_OpenHallConductionLedger
end

# Positive face amounts are stored separately for the two orientations.
# A cold node has a well-defined Fourier heat transfer even when its
# reciprocal temperature, and therefore a finite entropy rate, is undefined.
struct _OpenHallPlanarHeatLedger
    forward::Vector{_OpenHallQ}
    backward::Vector{_OpenHallQ}
end

struct _OpenHallPlanarHeatHistory
    last::_OpenHallPlanarHeatLedger
    cumulative::_OpenHallPlanarHeatLedger
end

struct _OpenHallPlanarConduction{T,S}
    coefficient::T
    saturation::S
    history::Base.RefValue{Union{Nothing,_OpenHallPlanarHeatHistory}}
end

struct _OpenHallMultidimConduction{T,S,F}
    coefficient::T
    saturation::S
    faces::F
    history::Base.RefValue{Union{Nothing,_OpenHallPlanarHeatHistory}}
end

struct _OpenHallMultidimTensorConduction{C,F}
    coefficient::C
    faces::F
    history::Base.RefValue{Union{Nothing,_OpenHallPlanarHeatHistory}}
end

const _OpenHallDonorConduction =
    Union{_OpenHallPlanarConduction,_OpenHallMultidimConduction,_OpenHallMultidimTensorConduction}

function _open_hall_conduction_add(
    ::Union{Nothing,_OpenHallConductionLedger,_OpenHallPlanarHeatLedger},
    ::Union{Nothing,_OpenHallConductionLedger,_OpenHallPlanarHeatLedger},
)
    throw(ArgumentError("open Hall conduction stage receipts must share their active policy"))
end
function _open_hall_conduction_add(a::_OpenHallPlanarHeatLedger, b::_OpenHallPlanarHeatLedger)
    return _OpenHallPlanarHeatLedger(map(+, a.forward, b.forward), map(+, a.backward, b.backward))
end

function _open_hall_conduction_history(last::_OpenHallConductionLedger, cumulative)
    cumulative isa _OpenHallConductionLedger ||
        throw(ArgumentError("open Hall conduction receipts must share one history policy"))
    return _OpenHallConductionHistory(last, cumulative)
end
function _open_hall_conduction_history(last::_OpenHallPlanarHeatLedger, cumulative)
    cumulative isa _OpenHallPlanarHeatLedger ||
        throw(ArgumentError("open Hall conduction receipts must share one history policy"))
    return _OpenHallPlanarHeatHistory(last, cumulative)
end

_open_hall_planar_heat_arrays(history) = ()
_open_hall_planar_heat_arrays(history::_OpenHallPlanarHeatHistory) = (
    history.last.forward,
    history.last.backward,
    history.cumulative.forward,
    history.cumulative.backward,
)

struct _OpenHallBathLedger
    inward::NTuple{2,_OpenHallQ}
    outward::NTuple{2,_OpenHallQ}
    represented_inward::NTuple{2,_OpenHallQ}
    ideal_joint_entropy::_OpenHallQ
    represented_joint_entropy::_OpenHallQ
end

function _OpenHallBathLedger()
    z = zero(_OpenHallQ)
    return _OpenHallBathLedger((z, z), (z, z), (z, z), z, z)
end

_open_hall_bath_add(::Nothing, ::Nothing) = nothing
function _open_hall_bath_add(a::_OpenHallBathLedger, b::_OpenHallBathLedger)
    return _OpenHallBathLedger(
        map(+, a.inward, b.inward),
        map(+, a.outward, b.outward),
        map(+, a.represented_inward, b.represented_inward),
        a.ideal_joint_entropy + b.ideal_joint_entropy,
        a.represented_joint_entropy + b.represented_joint_entropy,
    )
end

struct _OpenHallBathHistory
    last::_OpenHallBathLedger
    cumulative::_OpenHallBathLedger
end

# The donor SSP paths exchange exact energy with finite reservoirs.
# Cold reciprocal temperature has no finite entropy receipt.
struct _OpenHallPlanarBathLedger
    inward::NTuple{2,_OpenHallQ}
    outward::NTuple{2,_OpenHallQ}
end

function _OpenHallPlanarBathLedger()
    z = zero(_OpenHallQ)
    return _OpenHallPlanarBathLedger((z, z), (z, z))
end

struct _OpenHallPlanarBathHistory
    last::_OpenHallPlanarBathLedger
    cumulative::_OpenHallPlanarBathLedger
end

function _open_hall_bath_add(
    ::Union{Nothing,_OpenHallBathLedger,_OpenHallPlanarBathLedger},
    ::Union{Nothing,_OpenHallBathLedger,_OpenHallPlanarBathLedger},
)
    throw(ArgumentError("open Hall bath stage receipts must share their active policy"))
end
function _open_hall_bath_add(a::_OpenHallPlanarBathLedger, b::_OpenHallPlanarBathLedger)
    return _OpenHallPlanarBathLedger(map(+, a.inward, b.inward), map(+, a.outward, b.outward))
end

struct _OpenHallElectronBath{F,H}
    faces::F
    history::Base.RefValue{Union{Nothing,H}}
end

_open_hall_donor_bath(::_OpenHallElectronBath) = false
_open_hall_donor_bath(::_OpenHallElectronBath{F,_OpenHallPlanarBathHistory}) where {F} = true
_open_hall_empty_bath(::_OpenHallElectronBath) = _OpenHallBathLedger()
_open_hall_empty_bath(::_OpenHallElectronBath{F,_OpenHallPlanarBathHistory}) where {F} =
    _OpenHallPlanarBathLedger()
function _open_hall_bath_history(last::_OpenHallBathLedger, cumulative)
    cumulative isa _OpenHallBathLedger ||
        throw(ArgumentError("open Hall bath receipts must share one history policy"))
    return _OpenHallBathHistory(last, cumulative)
end
function _open_hall_bath_history(last::_OpenHallPlanarBathLedger, cumulative)
    cumulative isa _OpenHallPlanarBathLedger ||
        throw(ArgumentError("open Hall bath receipts must share one history policy"))
    return _OpenHallPlanarBathHistory(last, cumulative)
end

_open_hall_bath_outward(::Nothing) = zero(_OpenHallQ)
_open_hall_bath_outward(ledger::Union{_OpenHallBathLedger,_OpenHallPlanarBathLedger}) =
    sum(ledger.outward) - sum(ledger.inward)
_open_hall_bath_face_work(ledger::Union{_OpenHallBathLedger,_OpenHallPlanarBathLedger}, side) =
    ledger.outward[side] - ledger.inward[side]
_open_hall_bath_storage_defect(::Union{Nothing,_OpenHallPlanarBathLedger}) = zero(_OpenHallQ)
_open_hall_bath_storage_defect(ledger::_OpenHallBathLedger) =
    sum(ledger.represented_inward) + _open_hall_bath_outward(ledger)
_open_hall_bath_last(::Nothing) = nothing
_open_hall_bath_last(history::Union{_OpenHallBathHistory,_OpenHallPlanarBathHistory}) = history.last
_open_hall_bath_cumulative(::Nothing) = nothing
_open_hall_bath_cumulative(history::Union{_OpenHallBathHistory,_OpenHallPlanarBathHistory}) =
    history.cumulative

_open_hall_prescribed_heat(face) = face !== nothing && haskey(face, :outward_flux)
_open_hall_affine_heat(face) = _open_hall_prescribed_heat(face) && face.outward_flux isa NamedTuple
_open_hall_robin_heat(face) = face !== nothing && !_open_hall_prescribed_heat(face)
_open_hall_relaxing_bath(face) = _open_hall_robin_heat(face) && face.temperature isa NamedTuple
_open_hall_finite_bath(face) = _open_hall_robin_heat(face) && haskey(face, :heat_capacity)
_open_hall_timed_heat(face) = _open_hall_affine_heat(face) || _open_hall_relaxing_bath(face)
_open_hall_has_prescribed_heat(bath) = any(_open_hall_prescribed_heat, bath.faces)
_open_hall_has_affine_heat(::Nothing) = false
_open_hall_has_affine_heat(bath::_OpenHallElectronBath) = any(_open_hall_affine_heat, bath.faces)
_open_hall_has_relaxing_bath(::Nothing) = false
_open_hall_has_relaxing_bath(bath::_OpenHallElectronBath) =
    any(_open_hall_relaxing_bath, bath.faces)
_open_hall_has_finite_bath(::Nothing) = false
_open_hall_has_finite_bath(bath::_OpenHallElectronBath) = any(_open_hall_finite_bath, bath.faces)
_open_hall_has_timed_heat(::Nothing) = false
_open_hall_has_timed_heat(bath::_OpenHallElectronBath) = any(_open_hall_timed_heat, bath.faces)
_open_hall_has_robin_heat(::Nothing) = false
_open_hall_has_robin_heat(bath::_OpenHallElectronBath) = any(_open_hall_robin_heat, bath.faces)

_open_hall_finite_bath_energies(::Nothing, ledger) = nothing
_open_hall_finite_bath_energies(bath::_OpenHallElectronBath, ledger) =
    _open_hall_finite_bath_energies(bath.faces, ledger)

function _open_hall_finite_bath_energies(faces::Tuple, ledger)
    any(_open_hall_finite_bath, faces) || return nothing
    Q = _exact_rational
    return ntuple(Val(2)) do side
        face = faces[side]
        _open_hall_finite_bath(face) || return nothing
        Q(face.heat_capacity) * Q(face.temperature) + _open_hall_bath_face_work(ledger, side)
    end
end

function _open_hall_flux_coefficient(::Type{T}, value, name) where {T}
    value isa Real && isfinite(value) || throw(ArgumentError("open Hall $name must be finite"))
    stored = _require_finite_real("open Hall $name", value, T)
    iszero(value) && return zero(T)
    !iszero(stored) || throw(ArgumentError("open Hall $name disappears at grid precision"))
    return stored
end

_open_hall_flux_at(flux::Real, source_time) = _exact_rational(flux)
function _open_hall_flux_at(flux::NamedTuple, source_time)
    source_time isa _OpenHallQ ||
        throw(ArgumentError("open Hall affine heat flux requires its exact stage time"))
    Q = _exact_rational
    return Q(flux.intercept) + Q(flux.slope) * source_time
end

function _open_hall_bath_parameter(::Type{T}, name, value) where {T}
    value isa Real && isfinite(value) && _stored_positive(value) ||
        throw(ArgumentError("open Hall bath $name must be finite and positive"))
    return _require_finite_positive_real("open Hall bath $name", value, T)
end

_open_hall_bath_temperature(::Type{T}, value) where {T} =
    _open_hall_bath_parameter(T, "temperature", value)

function _open_hall_bath_temperature(::Type{T}, spec::NamedTuple) where {T}
    length(spec) == 3 && all(key -> haskey(spec, key), (:initial, :asymptote, :timescale)) ||
        throw(ArgumentError("open Hall bath temperature needs (initial, asymptote, timescale)"))
    initial = _open_hall_bath_parameter(T, "initial temperature", spec.initial)
    asymptote = _open_hall_bath_parameter(T, "asymptotic temperature", spec.asymptote)
    timescale = _open_hall_bath_parameter(T, "timescale", spec.timescale)
    if initial == asymptote
        spec.initial == spec.asymptote ||
            throw(ArgumentError("open Hall bath temperature change disappears at grid precision"))
        return initial
    end
    return (; initial, asymptote, timescale)
end

_open_hall_temperature_at(temperature::Real, source_time) = _exact_rational(temperature)
function _open_hall_temperature_at(temperature::NamedTuple, source_time)
    source_time isa _OpenHallQ && source_time >= 0 ||
        throw(ArgumentError("open Hall relaxing bath requires nonnegative exact stage time"))
    Q = _exact_rational
    timescale = Q(temperature.timescale)
    # This positive weighted average avoids cancellation during a deep cooldown.
    return (timescale * Q(temperature.initial) + source_time * Q(temperature.asymptote)) /
           (timescale + source_time)
end

function _open_hall_bath_face(
    spec,
    ::Type{T};
    allow_affine::Bool = false,
    allow_finite::Bool = false,
) where {T}
    spec === nothing && return nothing
    if spec isa NamedTuple && keys(spec) == (:outward_flux,)
        flux = spec.outward_flux
        stored = if allow_affine && flux isa NamedTuple
            length(flux) == 2 && haskey(flux, :intercept) && haskey(flux, :slope) ||
                throw(ArgumentError("open Hall affine heat flux requires (intercept, slope)"))
            intercept =
                _open_hall_flux_coefficient(T, flux.intercept, "outward heat flux intercept")
            slope = _open_hall_flux_coefficient(T, flux.slope, "outward heat flux slope")
            iszero(slope) || return (outward_flux = (; intercept, slope),)
            intercept
        else
            _open_hall_flux_coefficient(T, flux, "outward heat flux")
        end
        iszero(stored) && return nothing
        return (outward_flux = stored,)
    end
    finite = spec isa NamedTuple && haskey(spec, :heat_capacity)
    finite &&
        !allow_finite &&
        throw(ArgumentError("finite heat capacity requires the serial OpenHallHybrid"))
    spec isa NamedTuple &&
        length(spec) == 2 + finite &&
        haskey(spec, :coefficient) &&
        haskey(spec, :temperature) || throw(
        ArgumentError(
            "open Hall thermal face needs (coefficient, temperature), optional heat_capacity, or outward_flux",
        ),
    )
    κ, θ = spec.coefficient, spec.temperature
    κ isa Real && isfinite(κ) && κ >= 0 ||
        throw(ArgumentError("open Hall bath requires finite nonnegative conductance"))
    coefficient = _require_finite_nonnegative_real("open Hall bath conductance", κ, T)
    temperature =
        finite ? _open_hall_bath_parameter(T, "initial temperature", θ) :
        _open_hall_bath_temperature(T, θ)
    capacity = finite ? _open_hall_bath_parameter(T, "heat capacity", spec.heat_capacity) : nothing
    iszero(κ) && return nothing
    coefficient > 0 ||
        throw(ArgumentError("open Hall bath conductance disappears at grid precision"))
    return finite ? (; coefficient, temperature, heat_capacity = capacity) :
           (; coefficient, temperature)
end

function _open_hall_bath_faces(
    spec,
    ::Type{T};
    allow_affine::Bool = false,
    allow_finite::Bool = false,
) where {T}
    spec === nothing && return nothing
    spec isa Tuple && length(spec) == 2 ||
        throw(ArgumentError("open Hall electron_thermal_bath requires a (left, right) pair"))
    faces = map(side -> _open_hall_bath_face(side, T; allow_affine, allow_finite), spec)
    return all(isnothing, faces) ? nothing : faces
end

function _open_hall_make_bath(spec, ::Type{T}; donor = false) where {T}
    faces = _open_hall_bath_faces(spec, T; allow_affine = true, allow_finite = true)
    faces === nothing && return nothing
    if donor
        all(face -> face === nothing || _open_hall_finite_bath(face), faces) || throw(
            ArgumentError("open Hall donor boundary heat requires finite-capacity Robin faces"),
        )
        history = Ref{Union{Nothing,_OpenHallPlanarBathHistory}}(nothing)
        return _OpenHallElectronBath{typeof(faces),_OpenHallPlanarBathHistory}(faces, history)
    end
    history = Ref{Union{Nothing,_OpenHallBathHistory}}(nothing)
    return _OpenHallElectronBath{typeof(faces),_OpenHallBathHistory}(faces, history)
end

struct _OpenHallConduction{D,C}
    coefficient::C
    temperature::Array{_OpenHallQ,D}
    power::Array{_OpenHallQ,D}
    history::Base.RefValue{Union{Nothing,_OpenHallConductionHistory}}
end

function _open_hall_conductivity_value(::Type{T}, coefficient) where {T}
    coefficient isa Real && isfinite(coefficient) && coefficient >= 0 ||
        throw(ArgumentError("open Hall electron conductivity must be finite and nonnegative"))
    value = _require_finite_nonnegative_real("electron_conductivity", coefficient, T)
    iszero(value) &&
        !iszero(coefficient) &&
        throw(ArgumentError("open Hall electron conductivity disappears at grid precision"))
    return value
end

# The optional (electron_mass, alpha) pair selects the harmonic saturation cap.
# Callers opt into admission only when their stage kernel applies the cap.
function _open_hall_aligned_conductivity(
    spec::NamedTuple,
    ::Type{T};
    allow_limit::Bool = false,
) where {T}
    limited = haskey(spec, :electron_mass) || haskey(spec, :alpha)
    limited &&
        !allow_limit &&
        throw(ArgumentError("open Hall flux-limited aligned heat was not enabled for this call"))
    base = (:parallel, :perpendicular, :reference_temperature, :magnetic_scale)
    names = limited ? (base..., :electron_mass, :alpha) : base
    length(spec) == length(names) && all(name -> haskey(spec, name), names) ||
        throw(ArgumentError("open Hall field-aligned conduction requires $(join(names, ", "))"))
    parallel = _open_hall_conductivity_value(T, spec.parallel)
    perpendicular = _open_hall_conductivity_value(T, spec.perpendicular)
    spec.perpendicular <= spec.parallel && perpendicular <= parallel || throw(
        ArgumentError("open Hall perpendicular conductivity cannot exceed its parallel value"),
    )
    function positive(value, label)
        value isa Real && isfinite(value) && value > 0 ||
            throw(ArgumentError("open Hall $(label) must be finite and positive"))
        return _require_finite_positive_real(label, value, T)
    end
    reference_temperature = positive(spec.reference_temperature, "reference_temperature")
    magnetic_scale = positive(spec.magnetic_scale, "magnetic_scale")
    coefficients = (; parallel, perpendicular, reference_temperature, magnetic_scale)
    limited || return coefficients
    electron_mass = positive(spec.electron_mass, "electron_mass")
    alpha = positive(spec.alpha, "alpha")
    return merge(coefficients, (; electron_mass, alpha))
end

function _open_hall_make_conduction(
    op::MixedShockOperators{D,T},
    coefficient;
    planar = false,
    donor_graph = nothing,
) where {D,T}
    coefficient === nothing && return nothing
    saturation = nothing
    value =
        if (planar || donor_graph !== nothing) &&
           coefficient isa NamedTuple &&
           haskey(coefficient, :scalar)
            names = (:scalar, :electron_mass, :alpha)
            length(coefficient) == length(names) && all(key -> haskey(coefficient, key), names) ||
                throw(
                    ArgumentError(
                        "open Hall capped donor conductivity needs scalar, electron_mass and alpha",
                    ),
                )
            coefficient.electron_mass isa Real && coefficient.alpha isa Real ||
                throw(ArgumentError("open Hall donor heat cap needs real electron_mass and alpha"))
            mass = _flux_limited_positive("electron_mass", coefficient.electron_mass, T)
            alpha = _flux_limited_positive("alpha", coefficient.alpha, T)
            saturation = (electron_mass = mass, alpha = alpha)
            _open_hall_conductivity_value(T, coefficient.scalar)
        elseif coefficient isa NamedTuple
            _open_hall_aligned_conductivity(coefficient, T; allow_limit = true)
        elseif coefficient isa Tuple
            length(coefficient) == D || throw(
                DimensionMismatch(
                    "open Hall electron conductivity needs one coefficient per spatial axis",
                ),
            )
            map(k -> _open_hall_conductivity_value(T, k), coefficient)
        else
            _open_hall_conductivity_value(T, coefficient)
        end
    disabled =
        value isa NamedTuple ? iszero(value.parallel) :
        all(iszero, value isa Tuple ? value : (value,))
    disabled && return nothing
    if donor_graph !== nothing
        if value isa NamedTuple
            faces = _open_hall_multidim_tensor_faces(op, donor_graph)
            return _OpenHallMultidimTensorConduction(
                value,
                faces,
                Ref{Union{Nothing,_OpenHallPlanarHeatHistory}}(nothing),
            )
        end
        value isa T || throw(
            ArgumentError(
                "open Hall multidimensional donor heat requires scalar or tensor conductivity",
            ),
        )
        return _OpenHallMultidimConduction(
            value,
            saturation,
            donor_graph.faces,
            Ref{Union{Nothing,_OpenHallPlanarHeatHistory}}(nothing),
        )
    end
    if planar
        value isa T || throw(
            ArgumentError("open Hall planar donor heat requires a constant scalar conductivity"),
        )
        return _OpenHallPlanarConduction(
            value,
            saturation,
            Ref{Union{Nothing,_OpenHallPlanarHeatHistory}}(nothing),
        )
    end
    return _OpenHallConduction(
        value,
        zeros(_OpenHallQ, op.n),
        zeros(_OpenHallQ, op.n),
        Ref{Union{Nothing,_OpenHallConductionHistory}}(nothing),
    )
end

_open_hall_directional_conduction(::Union{Nothing,_OpenHallDonorConduction}) = false
_open_hall_directional_conduction(work::_OpenHallConduction) = work.coefficient isa Tuple
_open_hall_aligned_conduction(::Union{Nothing,_OpenHallDonorConduction}) = false
_open_hall_aligned_conduction(work::_OpenHallConduction) = work.coefficient isa NamedTuple
_open_hall_limited_conduction(::Union{Nothing,_OpenHallDonorConduction}) = false
_open_hall_limited_conduction(work::_OpenHallConduction) =
    _open_hall_aligned_conduction(work) && haskey(work.coefficient, :alpha)

_open_hall_conductive_policy(work) =
    _open_hall_limited_conduction(work) ? :insulated_limited_spitzer_entropy_edges_v1 :
    _open_hall_aligned_conduction(work) ? :insulated_spitzer_entropy_edges_v1 :
    _open_hall_directional_conduction(work) ? :insulated_diagonal_conductivity_edges_v1 :
    :insulated_orthogonal_edges_v1
_open_hall_donor_saturation(::Union{Nothing,_OpenHallConduction}) = nothing
_open_hall_donor_saturation(work::Union{_OpenHallPlanarConduction,_OpenHallMultidimConduction}) =
    work.saturation

function _open_hall_donor_saturation(work::_OpenHallMultidimTensorConduction)
    cfg = work.coefficient
    haskey(cfg, :alpha) || return nothing
    return (electron_mass = cfg.electron_mass, alpha = cfg.alpha)
end

_open_hall_conductive_policy(work::_OpenHallMultidimTensorConduction) =
    _open_hall_donor_saturation(work) === nothing ?
    :insulated_mixed_graph_monotone_tensor_ssp43_v1 :
    :insulated_mixed_graph_monotone_tensor_hot_donor_cap_ssp43_v1
_open_hall_conductive_policy(work::_OpenHallMultidimConduction) =
    work.saturation === nothing ? :insulated_mixed_graph_scalar_ssp43_v1 :
    :insulated_mixed_graph_scalar_hot_donor_cap_ssp43_v1
_open_hall_conductive_policy(work::_OpenHallPlanarConduction) =
    work.saturation === nothing ? :insulated_planar_scalar_ssp43_v1 :
    :insulated_planar_scalar_hot_donor_cap_ssp43_v1

_open_hall_conductivity_axes(::Nothing, ::Val{D}) where {D} = ntuple(_ -> zero(_OpenHallQ), Val(D))
function _open_hall_conductivity_axes(work::_OpenHallConduction, ::Val{D}) where {D}
    coefficient = work.coefficient
    coefficient isa Tuple && return map(_exact_rational, coefficient)
    exact = _exact_rational(coefficient)
    return ntuple(_ -> exact, Val(D))
end

include("open_hall_thermostat.jl")

const _OpenHallDonorWitness{D,T} =
    @NamedTuple{opening_pressure::Array{T,D}, opening_velocity_x::Array{T,D}}

const _OpenHallDensityDonorWitness{D,T} = @NamedTuple{
    opening_pressure::Array{T,D},
    opening_velocity_x::Array{T,D},
    opening_density::Array{T,D},
}

const _OpenHallDonorWork = @NamedTuple{
    electron::_OpenHallQ,
    magnetic::_OpenHallQ,
    ion::_OpenHallQ,
    gradient_rounding::_OpenHallQ,
    inlet::NTuple{2,_OpenHallQ},
}

const _OpenHallMultidimDonorWitness{D,T} = @NamedTuple{
    opening_pressure::Array{T,D},
    opening_density::Array{T,D},
    opening_velocity::NTuple{3,Array{T,D}},
    opening_magnetic::NTuple{3,Array{T,D}},
    pressure_work::_OpenHallDonorWork,
}

struct _OpenHallMultidimDonor{D,T,G}
    graph::G
    witness::Base.RefValue{Union{Nothing,_OpenHallMultidimDonorWitness{D,T}}}
end

struct _OpenHallThermal{D,T,C,B,S,P}
    faces::NTuple{2,T}
    rtol::T
    atol::T
    base::Array{T,D}
    coarse::Array{T,D}
    half::Array{T,D}
    fine::Array{T,D}
    stage::Array{T,D}
    rates::NTuple{4,Array{T,D}}
    flux::NTuple{D,Array{T,D}}
    divergence::Array{T,D}
    history::Base.RefValue{Union{Nothing,_OpenHallThermalHistory}}
    conduction::C
    bath::B
    thermostat::S
    planar_donor::P
end

_open_hall_conduction(st) = st.thermal === nothing ? nothing : st.thermal.conduction
_open_hall_electron_bath(st) = st.thermal === nothing ? nothing : st.thermal.bath
_open_hall_thermostat(st) = st.thermal === nothing ? nothing : st.thermal.thermostat
_open_hall_pressure_policy(st) = st.thermal === nothing ? nothing : st.thermal.planar_donor
_open_hall_planar_donor(st) =
    _open_hall_pressure_policy(st) isa Base.RefValue ? _open_hall_pressure_policy(st) : nothing
_open_hall_multidim_donor(st) =
    _open_hall_pressure_policy(st) isa _OpenHallMultidimDonor ? _open_hall_pressure_policy(st) :
    nothing
_open_hall_donor_ref(::Nothing) = nothing
_open_hall_donor_ref(ref::Base.RefValue) = ref
_open_hall_donor_ref(donor::_OpenHallMultidimDonor) = donor.witness
function _open_hall_donor_witness(st)
    ref = _open_hall_donor_ref(_open_hall_pressure_policy(st))
    return ref === nothing ? nothing : ref[]
end
_open_hall_planar_arrays(::Nothing) = ()
_open_hall_planar_arrays(witness::_OpenHallDonorWitness) =
    (witness.opening_pressure, witness.opening_velocity_x)
_open_hall_planar_arrays(witness::_OpenHallDensityDonorWitness) =
    (witness.opening_pressure, witness.opening_velocity_x, witness.opening_density)
_open_hall_planar_arrays(witness::_OpenHallMultidimDonorWitness) = (
    witness.opening_pressure,
    witness.opening_density,
    witness.opening_velocity...,
    witness.opening_magnetic...,
)
_open_hall_donor_graph_arrays(donor) = ()
_open_hall_donor_graph_arrays(donor::_OpenHallMultidimDonor) =
    (donor.graph.volume, donor.graph.faces, donor.graph.boundary_faces)
_open_hall_bath_history(::Nothing) = nothing
_open_hall_bath_history(bath::_OpenHallElectronBath) = bath.history[]
_open_hall_conduction_arrays(::Union{Nothing,_OpenHallDonorConduction}) = ()
_open_hall_conduction_arrays(work::_OpenHallConduction) = (work.temperature, work.power)
# Scalar diffusion shares the donor graph's registered face vector.
_open_hall_conduction_topology_arrays(work) = ()
_open_hall_conduction_topology_arrays(work::_OpenHallMultidimTensorConduction) = (work.faces,)

_open_hall_thermal_arrays(::Nothing) = ()
function _open_hall_thermal_arrays(thermal::_OpenHallThermal)
    return (
        thermal.base,
        thermal.coarse,
        thermal.half,
        thermal.fine,
        thermal.stage,
        thermal.rates...,
        thermal.flux...,
        thermal.divergence,
    )
end

_open_hall_donor_bath_policy(::_OpenHallMultidimDonor) = :finite_capacity_robin_mixed_donor_ssp43_v1
_open_hall_donor_bath_policy(::Base.RefValue) = :finite_capacity_robin_planar_ssp43_v1

function _open_hall_thermal_config(thermal)
    config = (
        policy = :conservative_enthalpy_upwind_sbp_v1,
        inflow_pressure = thermal.faces,
        rtol = thermal.rtol,
        atol = thermal.atol,
    )
    if thermal.planar_donor isa _OpenHallMultidimDonor
        config = merge(config, (pressure_transport = :mixed_graph_donor_ssp43_v1,))
    elseif thermal.planar_donor !== nothing
        config = merge(config, (pressure_transport = :planar_sbp_donor_ssp43_v1,))
    end
    work = thermal.conduction
    if work !== nothing
        config = merge(
            config,
            (
                conductive_policy = _open_hall_conductive_policy(work),
                electron_conductivity = work.coefficient,
            ),
        )
        saturation = _open_hall_donor_saturation(work)
        if saturation !== nothing
            key = if work isa _OpenHallPlanarConduction
                :planar_heat_flux_limit
            elseif work isa _OpenHallMultidimTensorConduction
                :mixed_tensor_heat_flux_limit
            else
                :mixed_heat_flux_limit
            end
            config = merge(config, NamedTuple{(key,)}((saturation,)))
        end
    end
    thermostat = thermal.thermostat
    if thermostat !== nothing
        config = merge(
            config,
            (
                thermostat_policy = :stage_volumetric_temperature_relaxation_v1,
                thermostat_rate = thermostat.rate,
                thermostat_temperature = thermostat.temperature,
            ),
        )
    end
    bath = thermal.bath
    bath === nothing && return config
    policy =
        _open_hall_donor_bath(bath) ? _open_hall_donor_bath_policy(thermal.planar_donor) :
        _open_hall_has_finite_bath(bath) ? :finite_capacity_robin_sbp_face_v1 :
        _open_hall_has_relaxing_bath(bath) ? :relaxing_robin_sbp_face_v1 :
        _open_hall_has_affine_heat(bath) ? :affine_prescribed_robin_sbp_face_v1 :
        _open_hall_has_prescribed_heat(bath) ? :mixed_prescribed_robin_sbp_face_v1 :
        :local_robin_sbp_face_v1
    return merge(config, (boundary_heat_policy = policy, bath_faces = bath.faces))
end

function _open_hall_make_thermal(
    op::MixedShockOperators{D,T},
    faces,
    rtol,
    atol,
    conductivity,
    bath_spec,
    thermostat_spec,
    transport,
) where {D,T}
    singleton = all(isone, Base.tail(op.n))
    planar = transport === :planar_donor || (transport === :multidimensional_donor && singleton)
    multidim = transport === :multidimensional_donor && !singleton
    transport === nothing ||
        planar ||
        multidim ||
        throw(
            ArgumentError(
                "open Hall pressure transport must be :planar_donor or :multidimensional_donor",
            ),
        )
    planar &&
        !singleton &&
        throw(ArgumentError("open Hall planar donor pressure requires singleton transverse axes"))
    faces isa Tuple{Real,Real} ||
        throw(ArgumentError("evolving open Hall requires an electron inflow pressure pair"))
    pressures = if planar || multidim
        map(faces) do value
            isfinite(value) && value >= 0 || throw(
                ArgumentError("open Hall donor inlet pressure must be nonnegative and finite"),
            )
            stored = _require_finite_nonnegative_real("electron inflow pressure", value, T)
            iszero(stored) &&
                !iszero(value) &&
                throw(ArgumentError("open Hall donor inlet pressure disappears at grid precision"))
            stored
        end
    else
        map(value -> _require_finite_positive_real("electron inflow pressure", value, T), faces)
    end
    relative = _require_finite_nonnegative_real("pressure_rtol", rtol, T)
    absolute = _require_finite_nonnegative_real("pressure_atol", atol, T)
    (iszero(rtol) || relative > 0) && (iszero(atol) || absolute > 0) ||
        throw(ArgumentError("pressure controller tolerance disappears at grid precision"))
    A() = zeros(T, op.n)
    graph = multidim ? _open_hall_pressure_graph(op) : nothing
    conduction = _open_hall_make_conduction(op, conductivity; planar, donor_graph = graph)
    bath = _open_hall_make_bath(bath_spec, T; donor = planar || multidim)
    thermostat = _open_hall_make_thermostat(op, thermostat_spec)
    (planar || multidim) &&
        thermostat !== nothing &&
        throw(ArgumentError("open Hall donor pressure does not support a thermostat"))
    donor = if multidim
        witness = Ref{Union{Nothing,_OpenHallMultidimDonorWitness{D,T}}}(nothing)
        _OpenHallMultidimDonor{D,T,typeof(graph)}(graph, witness)
    elseif !planar
        nothing
    elseif conduction === nothing && bath === nothing
        Ref{Union{Nothing,_OpenHallDonorWitness{D,T}}}(nothing)
    else
        Ref{Union{Nothing,_OpenHallDensityDonorWitness{D,T}}}(nothing)
    end
    return _OpenHallThermal{D,T,typeof(conduction),typeof(bath),typeof(thermostat),typeof(donor)}(
        pressures,
        relative,
        absolute,
        A(),
        A(),
        A(),
        A(),
        A(),
        ntuple(_ -> A(), 4),
        ntuple(_ -> A(), Val(D)),
        A(),
        Ref{Union{Nothing,_OpenHallThermalHistory}}(nothing),
        conduction,
        bath,
        thermostat,
        donor,
    )
end

mutable struct OpenHallHybrid{D,T,O,M,R,C,W,K,H,S<:Union{CIC,TSC,PCS}} <: AbstractModel
    const op::O
    const model::M
    const shape::S
    const fields::HybridFields{D,T}
    const owners::Vector{_ElectrostaticHostParticle{D,T}}
    const _species_scalars::Vector{Tuple{T,T}}
    const _population_counts::Vector{Int}
    const namespaces::Vector{UInt64}
    const sources::Vector{NTuple{2,OpenHallReservoir{T}}}
    const fluxes::Vector{NTuple{2,T}}
    const targets::NTuple{2,NTuple{2,T}}
    const sat_speeds::NTuple{2,T}
    const controls::C
    const _configuration::K
    const rng::R
    const rng_candidate::R
    const alpha::Vector{_OpenHallQ}
    const next_index::Vector{UInt64}
    const initial_next_index::Vector{UInt64}
    const initial_totals::Vector{_OpenHallExchange}
    const births::Vector{_OpenHallExchange}
    const exits::Vector{_OpenHallExchange}
    const last_births::Vector{_OpenHallExchange}
    const last_exits::Vector{_OpenHallExchange}
    source_elapsed::_OpenHallQ
    cumulative::_OpenHallCumulative
    const initialized::Base.RefValue{Bool}
    const time::Base.RefValue{T}
    const step::Base.RefValue{Int}
    const last_dt::Base.RefValue{T}
    last_report::Union{Nothing,OpenHallStepReport{T}}
    const work::W
    const thermal::H
    const ion_boundary::Union{
        Nothing,
        NTuple{2,Symbol},
        _OpenHallPartialIonBoundary{T},
        _OpenHallSheathIonBoundary{T},
    }
    ion_wall_history::Union{
        Nothing,
        _OpenHallIonWallHistory,
        _OpenHallPartialIonWallHistory,
        _OpenHallSheathWallHistory,
    }
    busy::Bool

    function OpenHallHybrid(
        before::Tuple{
            O,
            M,
            S,
            HybridFields{D,T},
            Vector{_ElectrostaticHostParticle{D,T}},
            Vector{Tuple{T,T}},
            Vector{Int},
            Vector{UInt64},
            Vector{NTuple{2,OpenHallReservoir{T}}},
            Vector{NTuple{2,T}},
            NTuple{2,NTuple{2,T}},
            NTuple{2,T},
            C,
            K,
        },
        rngs::Tuple{R,R},
        after::Tuple{
            Vector{_OpenHallQ},
            Vector{UInt64},
            Vector{UInt64},
            Vector{_OpenHallExchange},
            Vector{_OpenHallExchange},
            Vector{_OpenHallExchange},
            Vector{_OpenHallExchange},
            Vector{_OpenHallExchange},
            _OpenHallQ,
            _OpenHallCumulative,
            Base.RefValue{Bool},
            Base.RefValue{T},
            Base.RefValue{Int},
            Base.RefValue{T},
            Union{Nothing,OpenHallStepReport{T}},
            W,
            H,
            Union{
                Nothing,
                NTuple{2,Symbol},
                _OpenHallPartialIonBoundary{T},
                _OpenHallSheathIonBoundary{T},
            },
            Union{
                Nothing,
                _OpenHallIonWallHistory,
                _OpenHallPartialIonWallHistory,
                _OpenHallSheathWallHistory,
            },
            Bool,
        },
    ) where {D,T,O,M,R,C,W,K,H,S<:Union{CIC,TSC,PCS}}
        return new{D,T,O,M,R,C,W,K,H,S}(before..., rngs..., after...)
    end
end

"Bounded private field trials failed; no physical/source/RNG state was published."
struct OpenHallControllerError <: Exception
    level::Int
    reason::Symbol
    detail::Any
end
Base.showerror(io::IO, e::OpenHallControllerError) = print(
    io,
    "open Hall field controller rejected level ",
    e.level,
    " (",
    e.reason,
    "): ",
    e.detail,
)
struct _OpenHallRetry <: Exception
    reason::Symbol
    detail::Any
end

include("open_hall_current_inertia.jl")

function _open_hall_limit(name, value)
    value isa Integer && 0 <= value <= typemax(Int) ||
        throw(ArgumentError("$name must be a nonnegative Int-sized integer"))
    return Int(value)
end

function _open_hall_controls(
    ::Type{T};
    max_levels,
    max_births,
    max_particles,
    max_draws,
    field_rtol = sqrt(eps(T)),
    field_atol = zero(T),
    projection_rtol = 100eps(T),
    projection_atol = zero(T),
    state_rtol = projection_rtol,
    state_atol = projection_atol,
    work_rtol = 100eps(T),
    work_atol = zero(T),
    log_bits = precision(T) + 16,
) where {T}
    r = _require_finite_nonnegative_real("field_rtol", field_rtol, T)
    a = _require_finite_nonnegative_real("field_atol", field_atol, T)
    r < 1 && (r > 0 || a > 0) && (iszero(field_rtol) || r > 0) && (iszero(field_atol) || a > 0) ||
        throw(
            ArgumentError(
                "open Hall field tolerances must survive conversion and define a positive gate",
            ),
        )
    levels = _open_hall_limit("max_levels", max_levels)
    # All cost counters/level shifts must fit their concrete Int storage.
    levels < 8sizeof(Int) - 2 ||
        throw(ArgumentError("open Hall max_levels exceeds checked segment-count range"))
    trials = Base.checked_sub(Base.checked_mul(2, Int(1) << levels), 1)
    Base.checked_mul(12, trials)
    bits = _open_hall_limit("log_bits", log_bits)
    precision(T) + 16 <= bits <= 4096 ||
        throw(ArgumentError("open Hall log_bits must lie between precision(T)+16 and 4096"))
    projection = _mixed_projection_controls(
        T,
        projection_rtol,
        projection_atol,
        work_rtol,
        work_atol,
        state_rtol,
        state_atol,
    )
    for (old, converted) in (
        (projection_rtol, projection.rtol),
        (projection_atol, projection.atol),
        (state_rtol, projection.state_rtol),
        (state_atol, projection.state_atol),
        (work_rtol, projection.work_rtol),
        (work_atol, projection.work_atol),
    )
        iszero(old) ||
            converted != 0 ||
            throw(ArgumentError("open Hall projection tolerance disappears at grid precision"))
    end
    return _OpenHallControls(
        r,
        a,
        levels,
        _open_hall_limit("max_births", max_births),
        _open_hall_limit("max_particles", max_particles),
        _open_hall_limit("max_draws", max_draws),
        bits,
        projection,
    )
end

function _open_hall_physics(model::HybridModel, ::Type{T}) where {T}
    if model.closure isa IsothermalElectrons{T}
        _require_finite_nonnegative_real("open Hall Te", model.closure.Te, T)
    elseif model.closure isa EvolvingElectrons{T}
        gamma = _require_finite_real("open Hall gamma", model.closure.γ, T)
        gamma > one(T) || throw(ArgumentError("open Hall pressure gamma must exceed one"))
    else
        throw(ArgumentError("open Hall requires grid-precision isothermal or evolving electrons"))
    end
    _particle_stored_zero(model.ηH) ||
        throw(ArgumentError("open Hall requires zero hyperresistivity"))
    _open_hall_resistivity(model, T)
    _open_hall_inertia_coefficient(model, T)
    return _require_finite_positive_real("open Hall nfloor", model.nfloor, T)
end

_open_hall_field_arrays(f::HybridFields) = (
    f.n,
    f.ui...,
    f.B...,
    f.E...,
    f.J...,
    f.pe,
    f.gradp...,
    f.ninv,
    f.lapJ...,
    f.pforce...,
    f.cgl_dp,
)
_open_hall_particle_arrays(species) =
    Tuple(a for ps in species for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
function _open_hall_work_arrays(w::_OpenHallWorkspace)
    return (
        _open_hall_field_arrays(w.endpoint)...,
        _open_hall_field_arrays(w.force)...,
        _mixed_hall_arrays(w.hall)...,
        _mixed_projection_arrays(w.projection)...,
        _open_hall_inertia_arrays(w.inertia)...,
        w.base...,
        w.coarse...,
        w.half...,
        w.fine...,
        w.stage...,
        w.raw...,
        w.combined...,
        w.sat...,
        (a for v in w.rates for a in v)...,
        w.moment...,
        w.Ep...,
        w.Bp...,
    )
end
function _open_hall_owned_arrays(st::OpenHallHybrid)
    return (
        _open_hall_field_arrays(st.fields)...,
        st.owners,
        st._species_scalars,
        st._population_counts,
        st.namespaces,
        st.sources,
        st.fluxes,
        st.alpha,
        st.next_index,
        st.initial_next_index,
        st.initial_totals,
        st.births,
        st.exits,
        st.last_births,
        st.last_exits,
        _open_hall_ion_wall_arrays(st.ion_wall_history)...,
        _open_hall_particle_arrays(st.owners)...,
        _open_hall_work_arrays(st.work)...,
        _open_hall_thermal_arrays(st.thermal)...,
        _open_hall_conduction_arrays(_open_hall_conduction(st))...,
        _open_hall_conduction_topology_arrays(_open_hall_conduction(st))...,
        _open_hall_planar_heat_arrays(_open_hall_conduction_history(_open_hall_conduction(st)))...,
        _open_hall_thermostat_arrays(_open_hall_thermostat(st))...,
        _open_hall_planar_arrays(_open_hall_donor_witness(st))...,
        _open_hall_inertia_witness_arrays(_open_hall_inertia_witness(st))...,
        _open_hall_donor_graph_arrays(_open_hall_multidim_donor(st))...,
        _mixed_operator_arrays(st.op)...,
        _collisional_rng_buffers(st.rng)...,
        _collisional_rng_buffers(st.rng_candidate)...,
    )
end

function _open_hall_configuration(
    op,
    model,
    scalars,
    namespaces,
    sources,
    targets,
    speeds,
    controls,
    shape,
    thermal = nothing,
    ion_boundary = nothing,
)
    config = (
        family = :open_hall_hybrid,
        dimension = length(op.n),
        precision = eltype(op.temp),
        n = op.n,
        L = op.L,
        dx = op.dx,
        sbp_policy = :sbp_2_1,
        derivative_policy = :represented_fourier_odd_nyquist_zero,
        model = model,
        species_scalars = Tuple(scalars),
        namespaces = Tuple(namespaces),
        sources = Tuple(sources),
        targets = targets,
        sat_speeds = speeds,
        controls = controls,
        phase = :synchronous_integer_lie_fields_velocity_ballistic_v1,
        rk = :exact_original_duration_rk4_v1,
        moments = shape isa PCS ? :exact_sbp_charge_weighted_pcs_fold_x_v1 :
                  shape isa CIC ? :exact_sbp_charge_weighted_cic_v1 :
                  :exact_sbp_charge_weighted_tsc_fold_x_v1,
        gather = shape isa PCS ? :complete_original_pcs_fold_x_v1 :
                 shape isa CIC ? :complete_original_cic_v1 : :complete_original_tsc_fold_x_v1,
        drift = :complete_ballistic_first_exit_v1,
        fields = :complete_public_hybrid_v1,
        source_policy = :bounded_stock_uniform_requests_v1,
        source_order = :species_left_right_birth,
        event_equality = :exit_at_endpoint,
        report_policy = :fixed_log_interval_signed_work_v1,
    )
    if ion_boundary !== nothing
        config = merge(
            config,
            (
                drift = _open_hall_ion_wall_policy(ion_boundary),
                event_equality = :ion_face_law_at_endpoint,
                ion_boundary = ion_boundary,
            ),
        )
    end
    if !_particle_stored_zero(model.de2)
        config = merge(
            config,
            (
                electron_inertia_policy = _OPEN_HALL_INERTIA_POLICY,
                inertia_coefficient = _open_hall_inertia_coefficient(model, eltype(op.temp)),
                report_policy = :fixed_log_interval_current_inertia_signed_work_v1,
            ),
        )
    end
    if !_particle_stored_zero(model.η)
        config = merge(
            config,
            (
                ohmic_policy = _OPEN_HALL_OHMIC_POLICY,
                resistivity = _open_hall_resistivity(model, eltype(op.temp)),
                report_policy = :axial_ohmic_signed_reservoir_work_v1,
            ),
        )
    end
    thermal === nothing && return config
    return merge(
        config,
        (
            report_policy = thermal.thermostat !== nothing ?
                            :exact_open_enthalpy_volumetric_heat_v1 :
                            thermal.bath === nothing ? :exact_open_enthalpy_signed_work_v1 :
                            _open_hall_has_prescribed_heat(thermal.bath) ?
                            :exact_open_enthalpy_boundary_heat_v1 :
                            :exact_open_enthalpy_robin_signed_work_v1,
            electron_pressure = _open_hall_thermal_config(thermal),
        ),
    )
end
function _open_hall_bound_configuration(st::OpenHallHybrid{D,T}) where {D,T}
    _mixed_storage(st.op)
    _open_hall_physics(st.model, T)
    inertia = _open_hall_inertia(st)
    coefficient = _open_hall_inertia_coefficient(st.model, T)
    resistivity = _open_hall_resistivity(st.model, T)
    if iszero(coefficient) && iszero(resistivity)
        inertia === nothing ||
            throw(ArgumentError("open Hall axial workspace needs inertia or resistivity"))
    else
        inertia isa _OpenHallCurrentInertia &&
            isequal(inertia.coefficient, coefficient) &&
            isequal(inertia.resistivity, resistivity) &&
            inertia.diffusion_bound ==
            _open_hall_diffusion_bound(st.op.dx[1], coefficient, resistivity) &&
            all(isone, Base.tail(st.op.n)) &&
            all(iszero, st.sat_speeds) ||
            throw(ArgumentError("open Hall current-inertia workspace or boundary policy changed"))
    end
    (st.thermal === nothing) == (st.model.closure isa IsothermalElectrons{T}) ||
        throw(ArgumentError("open Hall thermal storage must match its electron closure"))
    c = st.controls
    _open_hall_controls(
        T;
        max_levels = c.max_levels,
        max_births = c.max_births,
        max_particles = c.max_particles,
        max_draws = c.max_draws,
        field_rtol = c.field_rtol,
        field_atol = c.field_atol,
        projection_rtol = c.projection.rtol,
        projection_atol = c.projection.atol,
        state_rtol = c.projection.state_rtol,
        state_atol = c.projection.state_atol,
        work_rtol = c.projection.work_rtol,
        work_atol = c.projection.work_atol,
        log_bits = c.log_bits,
    )
    current = _open_hall_configuration(
        st.op,
        st.model,
        st._species_scalars,
        st.namespaces,
        st.sources,
        st.targets,
        st.sat_speeds,
        st.controls,
        st.shape,
        st.thermal,
        st.ion_boundary,
    )
    isequal(current, st._configuration) ||
        throw(ArgumentError("open Hall immutable configuration/cache binding changed"))
    for i in eachindex(st.sources)
        map(_open_hall_source, st.sources[i]) == st.fluxes[i] ||
            throw(ArgumentError("open Hall cached source flux changed"))
    end
    return current
end

function _open_hall_storage(st::OpenHallHybrid{D,T}; rng_metadata = true) where {D,T}
    ns = length(st.owners)
    ns > 0 && ns <= 65536 || throw(ArgumentError("open Hall requires 1..65536 ordered species"))
    for a in (
        st._species_scalars,
        st._population_counts,
        st.namespaces,
        st.sources,
        st.fluxes,
        st.next_index,
        st.initial_next_index,
        st.initial_totals,
    )
        axes(a, 1) == Base.OneTo(ns) ||
            throw(DimensionMismatch("open Hall binding/cache length differs"))
    end
    for a in (st.alpha, st.births, st.exits, st.last_births, st.last_exits)
        axes(a, 1) == Base.OneTo(2ns) ||
            throw(DimensionMismatch("open Hall face-source cache length differs"))
    end
    length(unique(st.namespaces)) == ns && all(x -> x <= _PARTICLE_ID_MAX_SPECIES, st.namespaces) ||
        throw(ArgumentError("open Hall species namespaces must be distinct 16-bit values"))
    for f in (st.fields, st.work.endpoint, st.work.force)
        for (name, value) in pairs(_hybrid_field_state(f)),
            a in (value isa Tuple ? value : (value,))

            a isa Array{T,D} &&
                size(a) == (name in (:pforce, :cgl_dp) ? ntuple(_ -> 0, D) : st.op.n) || throw(
                DimensionMismatch(
                    "open Hall field role differs from its ordinary mixed-grid storage",
                ),
            )
        end
    end
    _mixed_projection_storage(st.work.projection, st.op)
    _open_hall_inertia_storage(st.work.inertia, st.op)
    st.work.hall.n == st.op.n ||
        throw(DimensionMismatch("open Hall electric workspace shape changed"))
    for a in (
        _mixed_hall_arrays(st.work.hall)...,
        st.work.base...,
        st.work.coarse...,
        st.work.half...,
        st.work.fine...,
        st.work.stage...,
        st.work.raw...,
        st.work.combined...,
        st.work.sat...,
        (a for v in st.work.rates for a in v)...,
        _open_hall_thermal_arrays(st.thermal)...,
    )
        _mixed_array(a, st.op, "open Hall private field")
    end
    for a in st.work.moment
        size(a) == st.op.n || throw(DimensionMismatch("open Hall exact moment work differs"))
    end
    conduction = _open_hall_conduction(st)
    for a in _open_hall_conduction_arrays(conduction)
        size(a) == st.op.n || throw(DimensionMismatch("open Hall conductive work geometry differs"))
    end
    _open_hall_validate_conduction_topology(st, conduction)
    all(a -> a isa Vector{T}, (st.work.Ep..., st.work.Bp...)) ||
        throw(ArgumentError("open Hall gather work requires Vectors"))
    refs = (
        st.initialized,
        st.time,
        st.step,
        st.last_dt,
        st.fields.floor_count,
        st.work.endpoint.floor_count,
        st.work.force.floor_count,
        st.work.hall.floor_count,
    )
    for i in eachindex(refs), j = 1:(i-1)
        refs[i] === refs[j] &&
            throw(ArgumentError("open Hall phase/field references must be independent"))
    end
    _validate_collisional_rng_storage(st.rng)
    _validate_collisional_rng_storage(st.rng_candidate)
    st.rng === st.rng_candidate &&
        throw(ArgumentError("open Hall live/candidate RNG identities must differ"))
    arrays = _open_hall_owned_arrays(st)
    for i in eachindex(arrays), j = 1:(i-1)
        _particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("open Hall public/private storage roles must be independent"))
    end
    if rng_metadata
        for metadata in
            (_collisional_rng_metadata(st.rng), _collisional_rng_metadata(st.rng_candidate))
            _validate_checkpoint_configuration_registered(metadata) do remember, backing, owned
                _open_hall_register_owned!(remember, backing, owned, st)
            end
        end
    end
    return nothing
end

function _open_hall_binding(
    st::OpenHallHybrid{D,T},
    species;
    values = true,
    counts = values,
) where {D,T}
    _open_hall_bound_configuration(st)
    _open_hall_storage(st; rng_metadata = values)
    species isa Vector{<:ParticleSet{D,T}} && length(species) == length(st.owners) ||
        throw(ArgumentError("open Hall requires its bound ordered ordinary population Vector"))
    for (s, ps) in enumerate(species)
        ps === st.owners[s] && ps isa _ElectrostaticHostParticle{D,T} ||
            throw(ArgumentError("open Hall particle owner identity/order/storage changed"))
        _check_particle_storage_axes(ps)
        q, m = st._species_scalars[s]
        _validated_charge_mass(q, m, T)
        _stored_positive(q) || throw(ArgumentError("open Hall cached ion charge must be positive"))
        values &&
            !isequal((q, m), (ps.q, ps.m)) &&
            throw(ArgumentError("open Hall species charge/mass binding changed"))
        counts &&
            st._population_counts[s] != nparticles(ps) &&
            throw(ArgumentError("open Hall counts changed outside prepared model publication"))
    end
    values && _open_hall_particles(st, species)
    return nothing
end

function _open_hall_particles(st::OpenHallHybrid{D,T}, species) where {D,T}
    total = _validate_hybrid_species(species)
    total <= st.controls.max_particles ||
        throw(ArgumentError("open Hall population limit exceeded"))
    for (s, ps) in enumerate(species)
        seen = Set{UInt64}()
        for p in eachindex(ps.weight)
            id = ps.id[p]
            id >> _PARTICLE_ID_INDEX_BITS == st.namespaces[s] &&
                (id & _PARTICLE_ID_MAX_INDEX) != 0 &&
                !(id in seen) || throw(
                ArgumentError(
                    "open Hall IDs require unique nonzero indices in the bound species namespace",
                ),
            )
            push!(seen, id)
            for d = 1:D
                x = ps.x[d][p]
                (d == 1 ? 0 <= x <= st.op.L[d] : 0 <= x < st.op.L[d]) || throw(
                    ArgumentError(
                        "open Hall positions must lie in the closed x / periodic transverse domain",
                    ),
                )
            end
        end
    end
    return total
end

function _open_hall_fields(st::OpenHallHybrid{D,T}, f::HybridFields{D,T}) where {D,T}
    all(a -> all(isfinite, a), _open_hall_field_arrays(f)) ||
        throw(ArgumentError("open Hall physical fields must be finite"))
    floor = _open_hall_physics(st.model, T)
    planar = _open_hall_planar_donor(st) !== nothing
    donor = _open_hall_pressure_policy(st) !== nothing
    valid_pressure =
        st.thermal === nothing || donor ? all(>=(zero(T)), f.pe) : all(>(zero(T)), f.pe)
    planar &&
        !all(iszero, f.J[1]) &&
        throw(ArgumentError("open Hall planar donor pressure requires zero longitudinal current"))
    all(>=(floor), f.n) &&
        valid_pressure &&
        all(>(zero(T)), f.ninv) &&
        f.floor_count[] == 0 &&
        all(a -> all(_particle_stored_zero, a), f.lapJ) || throw(
        ArgumentError(
            "open Hall requires strict density, admissible pressure, positive reciprocal and inactive zero auxiliary fields",
        ),
    )
    for side in (1, st.op.n[1]), I in CartesianIndices(Base.tail(st.op.n))
        _particle_stored_zero(f.B[1][CartesianIndex((side, Tuple(I)...))]) ||
            throw(ArgumentError("open Hall normal magnetic faces must be stored zero"))
    end
    return nothing
end

function _open_hall_phase_values(
    st::OpenHallHybrid{D,T},
    initialized,
    time,
    step,
    last_dt,
    report,
    outward_heat = zero(_OpenHallQ),
) where {D,T}
    initialized isa Bool &&
        time isa T &&
        step isa Int &&
        last_dt isa T &&
        isfinite(time) &&
        time >= 0 &&
        step >= 0 &&
        isfinite(last_dt) &&
        last_dt >= 0 || throw(ArgumentError("open Hall phase/clock types or values are invalid"))
    if step == 0
        _particle_stored_zero(time) && _particle_stored_zero(last_dt) && report === nothing ||
            throw(ArgumentError("unstepped open Hall requires zero clock/history and no report"))
    else
        initialized && time > 0 && last_dt > 0 && last_dt <= time ||
            throw(ArgumentError("advanced open Hall requires initialized positive clock/history"))
        _open_hall_pair_duration(last_dt, 0)
        _open_hall_report(st, report, time, step, last_dt, outward_heat)
    end
    return nothing
end

function _open_hall_direct_state(st, B)
    (_open_hall_inertia(st) === nothing || all(iszero, B[1])) ||
        throw(ArgumentError("open Hall axial induction requires identically zero longitudinal B"))
    c = st.controls.projection
    source = _exact_rational(_mixed_vector_maxabs(B))
    result =
        _mixed_direct_constraints(B, st.op, st.work.projection, c.state_rtol, c.state_atol, source)
    result.passed ||
        throw(MixedHallProjectionError("open Hall physical B state constraint gate", result))
    return result
end

function _open_hall_boundary(st::OpenHallHybrid, species = st.owners; differentiated = true)
    _open_hall_binding(st, species)
    st.initialized[] || throw(ArgumentError("open Hall model is not initialized"))
    bath = _open_hall_electron_bath(st)
    bath_history = _open_hall_bath_history(bath)
    _open_hall_validate_bath_history(bath, bath_history, st.step[])
    _open_hall_validate_prescribed_heat(
        st,
        bath,
        bath_history,
        st.last_dt[],
        st.source_elapsed,
        st.last_report,
    )
    thermostat = _open_hall_thermostat(st)
    thermostat_history = _open_hall_thermostat_history(thermostat)
    _open_hall_validate_thermostat_history(thermostat, thermostat_history, st.step[])
    witness = _open_hall_inertia_witness(st)
    _open_hall_validate_inertia_witness(st, witness, st.step[])
    outward_heat =
        _open_hall_external_heat_outward(
            _open_hall_bath_last(bath_history),
            _open_hall_thermostat_last(thermostat_history),
        ) + _open_hall_joule(witness)
    _open_hall_phase_values(
        st,
        true,
        st.time[],
        st.step[],
        st.last_dt[],
        st.last_report,
        outward_heat,
    )
    _open_hall_fields(st, st.fields)
    _open_hall_validate_donor_witness(st, _open_hall_donor_witness(st), st.step[])
    if st.thermal !== nothing
        _open_hall_validate_thermal_history(
            st,
            st.thermal.history[],
            st.fields.pe,
            st.step[],
            st.last_report,
            st.cumulative,
            bath_history,
            thermostat_history,
        )
    end
    conduction = _open_hall_conduction(st)
    conduction === nothing ||
        _open_hall_validate_conduction_history(conduction, conduction.history[], st.step[], st.op)
    _validate_collisional_rng(st.rng)
    _open_hall_source_values(
        st,
        _open_hall_source_state(st),
        species,
        st.step[];
        report = st.last_report,
    )
    differentiated && _open_hall_direct_state(st, st.fields.B)
    return nothing
end

function _acquire_open_hall!(st::OpenHallHybrid)
    st.busy && throw(ArgumentError("open Hall model permits one nonreentrant caller"))
    st.busy = true
    return nothing
end

# Own metadata is compared by value after Serialization/deepcopy, including the
# Q-valued controls; default object identity is not a restart binding policy.
Base.isequal(a::_OpenHallControls, b::_OpenHallControls) =
    typeof(a) === typeof(b) && isequal(
        ntuple(i -> getfield(a, i), fieldcount(typeof(a))),
        ntuple(i -> getfield(b, i), fieldcount(typeof(b))),
    )
_open_hall_exchange_equal(a::_OpenHallExchange, b::_OpenHallExchange) =
    a.count == b.count &&
    a.mass == b.mass &&
    a.charge == b.charge &&
    a.momentum == b.momentum &&
    a.kinetic == b.kinetic

function _open_hall_register_owned!(remember, backing, owned, st::OpenHallHybrid)
    # Register writable roles, not the stock metadata being checked. Its graph
    # may contain arbitrary user seed objects and cannot be treated as an Array.
    owned[st] = true
    for object in (
        st.op,
        st.fields,
        st.work,
        st.work.endpoint,
        st.work.force,
        st.work.hall,
        st.work.projection,
        st.rng,
        st.rng_candidate,
        st.owners...,
    )
        remember(object)
    end
    for spectral in st.op.transverse
        _visit_checkpoint_objects(remember, spectral; backing)
    end
    for a in _open_hall_owned_arrays(st)
        _visit_checkpoint_objects(remember, a; backing)
    end
    _visit_checkpoint_objects(remember, _open_hall_source_state(st); backing)
    _visit_checkpoint_objects(remember, st.last_report; backing)
    if st.thermal !== nothing
        remember(st.thermal)
        _visit_checkpoint_objects(remember, st.thermal.history; backing)
    end
    conduction = _open_hall_conduction(st)
    if conduction !== nothing
        remember(conduction)
        _visit_checkpoint_objects(remember, conduction.history; backing)
    end
    bath = _open_hall_electron_bath(st)
    if bath !== nothing
        remember(bath)
        _visit_checkpoint_objects(remember, bath.history; backing)
    end
    thermostat = _open_hall_thermostat(st)
    if thermostat !== nothing
        remember(thermostat)
        _visit_checkpoint_objects(remember, thermostat.history; backing)
    end
    donor = _open_hall_pressure_policy(st)
    donor === nothing || _visit_checkpoint_objects(remember, donor; backing)
    for ref in (
        st.initialized,
        st.time,
        st.step,
        st.last_dt,
        st.fields.floor_count,
        st.work.endpoint.floor_count,
        st.work.force.floor_count,
        st.work.hall.floor_count,
    )
        _visit_checkpoint_objects(remember, ref; backing)
    end
    return nothing
end

function _open_hall_particle_totals(species)
    Q = _exact_rational
    z = zero(_OpenHallQ)
    count = BigInt(0)
    mass = charge = twice_kinetic = z
    momentum = (z, z, z)
    for ps in species
        weight_sum = _ExactProductSum()
        velocity_sum = ntuple(_ -> _ExactProductSum(), Val(3))
        speed_sum = _ExactTripleSum()
        for p in eachindex(ps.weight)
            weight = ps.weight[p]
            _add_product!(weight_sum, weight, one(weight))
            for c = 1:3
                v = ps.v[c][p]
                _add_product!(velocity_sum[c], weight, v)
                _add_product!(speed_sum, weight, v, v)
            end
        end
        m, total_weight = Q(ps.m), Q(weight_sum)
        count += length(ps.weight)
        mass += m * total_weight
        charge += Q(ps.q) * total_weight
        momentum = map(+, momentum, map(v -> m * Q(v), velocity_sum))
        twice_kinetic += m * Q(speed_sum)
    end
    return _OpenHallExchange(count, mass, charge, momentum, twice_kinetic / 2)
end
# Q is a concrete scalar carrier, but Rational{BigInt}(n,0) can represent
# infinities. Validate every leaf of our known report/ledger records explicitly;
# this is not opaque metadata traversal or a serialization-alias policy.
function _open_hall_finite_scalars(value::_OpenHallQ)
    denominator(value) > 0 || throw(ArgumentError("open Hall exact scalar must be finite"))
    return nothing
end
function _open_hall_finite_scalars(value::Real)
    isfinite(value) || throw(ArgumentError("open Hall scalar record must be finite"))
    return nothing
end
function _open_hall_finite_scalars(values::Tuple)
    foreach(_open_hall_finite_scalars, values)
    return nothing
end
function _open_hall_finite_scalars(
    record::Union{
        _OpenHallExchange,
        _OpenHallFieldLedger,
        _OpenHallCumulative,
        OpenHallStepReport,
        _OpenHallThermalLedger,
        _OpenHallThermalHistory,
    },
)
    for i = 1:fieldcount(typeof(record))
        _open_hall_finite_scalars(getfield(record, i))
    end
    return nothing
end

function _open_hall_exchange_valid(a::_OpenHallExchange)
    _open_hall_finite_scalars(a)
    a.count >= 0 &&
        a.mass >= 0 &&
        a.charge >= 0 &&
        a.kinetic >= 0 &&
        sum(abs2, a.momentum) <= 2 * a.mass * a.kinetic || throw(
        ArgumentError("open Hall exchange has invalid count/mass/charge/kinetic or momentum bound"),
    )
    (a.mass != 0 || a.kinetic == 0) && (
        a.count != 0 || (a.mass == 0 && a.charge == 0 && a.kinetic == 0 && all(iszero, a.momentum))
    ) || throw(
        ArgumentError("open Hall zero-count/zero-mass exchange cannot carry physical event energy"),
    )
    return nothing
end
function _open_hall_field_ledger_valid(a::_OpenHallFieldLedger)
    _open_hall_finite_scalars(a)
    a.raw_power + a.current_work + a.outward_poynting == a.raw_identity_defect &&
        a.delta_magnetic ==
        a.raw_power +
        a.sat_work +
        a.assembly_work +
        a.rate_projection_work +
        a.rk_defect +
        a.endpoint_projection_work ||
        throw(ArgumentError("open Hall magnetic ledger identities are inconsistent"))
    return nothing
end

function _open_hall_report(st::OpenHallHybrid{D,T}, r, time, step, h, outward_heat) where {D,T}
    r isa OpenHallStepReport{T} && r.step == step && isequal(r.time, time) && isequal(r.dt, h) ||
        throw(ArgumentError("open Hall report must match its completed clock/history"))
    _open_hall_finite_scalars(r)
    c = st.controls
    0 <= r.level <= c.max_levels &&
        r.segments == Int(1) << r.level &&
        0 <= r.births <= c.max_births &&
        0 <= r.exits <= c.max_particles &&
        0 <= r.uniform_requests <= c.max_draws ||
        throw(ArgumentError("open Hall report counters exceed its fixed limits"))
    _open_hall_pair_duration(h, r.level)
    maximum_calls = 12 * (2r.segments - 1)
    8r.segments <= r.rhs_evaluations <= maximum_calls &&
        8r.segments <= r.field_projections <= maximum_calls &&
        8r.segments <= r.rate_projections <= maximum_calls &&
        0 <= r.error <= r.tolerance &&
        min(r.worst_constraint, r.worst_equation, r.worst_work) >= 0 ||
        throw(ArgumentError("open Hall report has invalid field-controller metrics"))
    for interval in
        (r.energy_before, r.energy_after, r.energy_change, r.electron_enthalpy, r.energy_residual)
        interval[1] <= interval[2] ||
            throw(ArgumentError("open Hall energy interval endpoints are reversed"))
    end
    _open_hall_field_ledger_valid(r.field)
    r.energy_after[1] - r.energy_before[2] <=
    r.energy_change[1] <=
    r.energy_change[2] <=
    r.energy_after[2] - r.energy_before[1] || throw(
        ArgumentError(
            "open Hall merged energy-change interval is inconsistent with endpoint bounds",
        ),
    )
    expected = (
        r.energy_change[1] - r.event_energy +
        r.field.outward_poynting +
        r.electron_enthalpy[1] +
        outward_heat,
        r.energy_change[2] - r.event_energy +
        r.field.outward_poynting +
        r.electron_enthalpy[2] +
        outward_heat,
    )
    r.energy_residual == expected || throw(
        ArgumentError("open Hall report residual differs from its signed reservoir definition"),
    )
    return nothing
end

function _open_hall_source_state(st::OpenHallHybrid)
    source = (
        alpha = st.alpha,
        next_index = st.next_index,
        initial_next_index = st.initial_next_index,
        initial_totals = st.initial_totals,
        births = st.births,
        exits = st.exits,
        last_births = st.last_births,
        last_exits = st.last_exits,
        source_elapsed = st.source_elapsed,
        cumulative = st.cumulative,
    )
    return st.ion_boundary === nothing ? source : merge(source, (ion_wall = st.ion_wall_history,))
end

function _open_hall_validate_wall_history(
    st,
    source,
    step,
    report,
    current,
    last_births,
    last_exits,
)
    walls = st.ion_boundary
    walls === nothing && return nothing
    history = get(source, :ion_wall, nothing)
    history isa _open_hall_ion_wall_history_type(walls) ||
        throw(ArgumentError("open Hall reflecting ions require the configured wall history"))
    _mixed_noalias(_open_hall_ion_wall_arrays(history), "open Hall ion wall history")
    _open_hall_finite_scalars(history.opening_momentum)

    last_supply = current.count + last_exits.count
    maximum_particles = st.controls.max_particles
    last_supply <= maximum_particles ||
        throw(ArgumentError("open Hall last wall supply exceeds its fixed particle limit"))
    extent = st.op.L[1]
    scalars = st._species_scalars
    _open_hall_validate_ion_wall(
        walls,
        history.last,
        source.last_exits,
        extent,
        last_supply,
        scalars,
    )
    _open_hall_validate_ion_wall(
        walls,
        history.cumulative,
        source.exits,
        extent,
        BigInt(step) * maximum_particles,
        scalars,
    )
    previous = map(
        (total, last) -> _open_hall_ion_wall_add(total, last, -1),
        history.cumulative,
        history.last,
    )
    previous_exits =
        _open_hall_wall_needs_factors(walls) ?
        map(
            (total, last) -> _open_hall_exchange_add(total, last, -1),
            source.exits,
            source.last_exits,
        ) : source.exits
    _open_hall_validate_ion_wall(
        walls,
        previous,
        previous_exits,
        extent,
        BigInt(max(step - 1, 0)) * maximum_particles,
        scalars,
    )

    if iszero(step)
        history.opening_momentum == current.momentum ||
            throw(ArgumentError("unstepped open Hall wall history differs from the seed momentum"))
    else
        last_loss = _open_hall_wall_loss(last_exits, history.last)
        supplied = map(
            (p, b, e) -> p + b - e,
            history.opening_momentum,
            last_births.momentum,
            last_loss.momentum,
        )
        expected = _open_hall_ion_momentum(supplied, report.kick_momentum, history.last)
        current.momentum == expected || throw(
            ArgumentError("open Hall latest ion momentum does not close with its wall impulse"),
        )
    end
    return history
end

function _open_hall_source_values(
    st::OpenHallHybrid{D,T},
    source,
    species,
    step;
    report = nothing,
) where {D,T}
    names = (
        :alpha,
        :next_index,
        :initial_next_index,
        :initial_totals,
        :births,
        :exits,
        :last_births,
        :last_exits,
        :source_elapsed,
        :cumulative,
    )
    st.ion_boundary === nothing || (names = (names..., :ion_wall))
    source isa NamedTuple && keys(source) == names ||
        throw(ArgumentError("open Hall source state has an unsupported layout"))
    ns = length(st.owners)
    source.alpha isa Vector{_OpenHallQ} &&
        length(source.alpha) == 2ns &&
        source.next_index isa Vector{UInt64} &&
        length(source.next_index) == ns &&
        source.initial_next_index isa Vector{UInt64} &&
        length(source.initial_next_index) == ns &&
        source.initial_totals isa Vector{_OpenHallExchange} &&
        length(source.initial_totals) == ns &&
        source.births isa Vector{_OpenHallExchange} &&
        length(source.births) == 2ns &&
        source.exits isa Vector{_OpenHallExchange} &&
        length(source.exits) == 2ns &&
        source.last_births isa Vector{_OpenHallExchange} &&
        length(source.last_births) == 2ns &&
        source.last_exits isa Vector{_OpenHallExchange} &&
        length(source.last_exits) == 2ns &&
        source.source_elapsed isa _OpenHallQ &&
        source.source_elapsed >= 0 &&
        source.cumulative isa _OpenHallCumulative ||
        throw(ArgumentError("open Hall source storage/types differ"))
    foreach(_open_hall_finite_scalars, source.alpha)
    _open_hall_finite_scalars(source.source_elapsed)
    _open_hall_finite_scalars(source.cumulative)
    source.cumulative.duration == source.source_elapsed ||
        throw(ArgumentError("open Hall exact source/controller duration differs"))
    for event in (
        source.initial_totals...,
        source.births...,
        source.exits...,
        source.last_births...,
        source.last_exits...,
    )
        _open_hall_exchange_valid(event)
    end
    for s = 1:ns
        initial, next = source.initial_next_index[s], source.next_index[s]
        1 <= initial <= next <= _PARTICLE_ID_MAX_INDEX + UInt64(1) ||
            throw(ArgumentError("open Hall provenance counter/exhausted sentinel is invalid"))
        source.initial_totals[s].count <= BigInt(initial) - 1 || throw(
            ArgumentError("open Hall initial population cannot fit below its initial next index"),
        )
        produced = BigInt(0)
        for face = 1:2
            i = 2(s - 1) + face
            a, birth, exit = source.alpha[i], source.births[i], source.exits[i]
            0 <= a < 1 || throw(ArgumentError("open Hall source fractional carry must lie in[0,1)"))
            last_birth, last_exit = source.last_births[i], source.last_exits[i]
            _open_hall_exchange_valid(_open_hall_exchange_add(birth, last_birth, -1))
            _open_hall_exchange_valid(_open_hall_exchange_add(exit, last_exit, -1))
            record = st.sources[s][face]
            rate =
                _exact_rational(record.density) *
                _exact_rational(st.fluxes[s][face]) *
                prod(_exact_rational, Base.tail(st.op.L)) / _exact_rational(record.weight)
            a + birth.count == rate * source.source_elapsed || throw(
                ArgumentError(
                    "open Hall fractional source/count/duration identity is inconsistent",
                ),
            )
            for event in (birth, last_birth)
                event.mass ==
                event.count *
                _exact_rational(record.weight) *
                _exact_rational(st._species_scalars[s][2]) &&
                    event.charge ==
                    event.count *
                    _exact_rational(record.weight) *
                    _exact_rational(st._species_scalars[s][1]) || throw(
                    ArgumentError(
                        "open Hall birth ledger differs from its fixed source weight/factors",
                    ),
                )
            end
            for event in (source.initial_totals[s], birth, exit, last_birth, last_exit)
                event.mass * _exact_rational(st._species_scalars[s][1]) ==
                event.charge * _exact_rational(st._species_scalars[s][2]) || throw(
                    ArgumentError(
                        "open Hall mass/charge ledger differs from cached original factors",
                    ),
                )
            end
            produced += birth.count
        end
        BigInt(next) == BigInt(initial) + produced ||
            throw(ArgumentError("open Hall next index differs from reserved births"))
        all(id -> (id & _PARTICLE_ID_MAX_INDEX) < next, species[s].id) ||
            throw(ArgumentError("open Hall retained ID is outside the consumed provenance range"))
    end
    initial = foldl(_open_hall_exchange_add, source.initial_totals; init = _OpenHallExchange())
    births = foldl(_open_hall_exchange_add, source.births; init = _OpenHallExchange())
    exits = foldl(_open_hall_exchange_add, source.exits; init = _OpenHallExchange())
    initial.count <= st.controls.max_particles &&
        births.count <= BigInt(step) * st.controls.max_births &&
        exits.count <= initial.count + births.count ||
        throw(ArgumentError("open Hall cumulative source counts exceed their fixed policy"))
    last_births = foldl(_open_hall_exchange_add, source.last_births; init = _OpenHallExchange())
    last_exits = foldl(_open_hall_exchange_add, source.last_exits; init = _OpenHallExchange())
    last_births.count <= st.controls.max_births && last_exits.count <= st.controls.max_particles ||
        throw(ArgumentError("open Hall last event counts exceed fixed per-step limits"))
    if step == 0
        last_births.count == 0 && last_exits.count == 0 ||
            throw(ArgumentError("unstepped open Hall cannot carry last-step events"))
    else
        report isa OpenHallStepReport{T} || throw(
            ArgumentError("open Hall advanced source history requires its completed step report"),
        )
    end
    current = _open_hall_particle_totals(species)
    cumulative = source.cumulative
    history =
        _open_hall_validate_wall_history(st, source, step, report, current, last_births, last_exits)
    wall = history === nothing ? nothing : history.cumulative
    if step > 0
        last_wall = history === nothing ? nothing : history.last
        last_loss = _open_hall_wall_loss(last_exits, last_wall)
        report.births == last_births.count &&
            report.exits == last_exits.count &&
            report.event_energy == last_births.kinetic - last_loss.kinetic || throw(
            ArgumentError("open Hall last per-face events differ from the completed scalar report"),
        )
    end
    loss = _open_hall_wall_loss(exits, wall)
    expected = _open_hall_exchange_add(_open_hall_exchange_add(initial, births), loss, -1)
    current.count == expected.count &&
        current.mass == expected.mass &&
        current.charge == expected.charge &&
        current.momentum ==
        _open_hall_ion_momentum(expected.momentum, cumulative.kick_momentum, wall) &&
        current.kinetic == expected.kinetic + cumulative.kick_energy &&
        cumulative.event_energy == births.kinetic - loss.kinetic ||
        throw(ArgumentError("open Hall retained-record/source/kick ledger identities differ"))
    _open_hall_field_ledger_valid(cumulative.field)
    cumulative.electron_enthalpy[1] <= cumulative.electron_enthalpy[2] &&
        cumulative.energy_residual[1] <= cumulative.energy_residual[2] ||
        throw(ArgumentError("open Hall cumulative interval endpoints are invalid"))
    if step == 0
        for s = 1:ns
            _open_hall_exchange_equal(
                source.initial_totals[s],
                _open_hall_particle_totals((species[s],)),
            ) || throw(ArgumentError("unstepped open Hall initial particle totals differ"))
            highest = maximum(id -> id & _PARTICLE_ID_MAX_INDEX, species[s].id; init = UInt64(0))
            source.initial_next_index[s] == highest + UInt64(1) || throw(
                ArgumentError("unstepped open Hall initial index does not follow its actual IDs"),
            )
        end
        source.source_elapsed == 0 &&
            births.count == 0 &&
            exits.count == 0 &&
            all(iszero, source.alpha) &&
            cumulative.kick_energy == 0 &&
            cumulative.kick_work == 0 &&
            all(iszero, cumulative.kick_momentum) &&
            cumulative.event_energy == 0 &&
            all(iszero, cumulative.electron_enthalpy) &&
            all(iszero, cumulative.energy_residual) &&
            all(i -> iszero(getfield(cumulative.field, i)), 1:11) ||
            throw(ArgumentError("unstepped open Hall source/ledgers must be zero"))
    else
        source.source_elapsed > 0 ||
            throw(ArgumentError("advanced open Hall requires positive accumulated exact duration"))
    end
    return nothing
end

function _open_hall_replacements(st::OpenHallHybrid{D,T}, incoming) where {D,T}
    prepared = _ElectrostaticHostParticle{D,T}[]
    counts = Int[]
    for (s, ps) in enumerate(incoming)
        isequal((ps.q, ps.m), st._species_scalars[s]) ||
            throw(ArgumentError("open Hall replacement original factors differ"))
        push!(prepared, _prepare_particle_replacement(ps, collect(eachindex(ps.weight))))
        push!(counts, nparticles(ps))
    end
    return prepared, counts
end
function _open_hall_reserve!(st::OpenHallHybrid, species)
    largest = maximum(nparticles, species)
    for a in (st.work.Ep..., st.work.Bp...)
        resize!(a, largest)
    end
    return nothing
end

# Inputs have passed all graph/storage/config/value checks and allocations.
function _open_hall_commit!(
    st::OpenHallHybrid,
    prepared,
    counts,
    fields,
    source,
    rng,
    initialized,
    time,
    step,
    last_dt,
    report,
    thermal_history = nothing,
    conduction_history = nothing,
    bath_history = nothing,
    thermostat_history = nothing,
    planar_witness = nothing,
    inertia_witness = nothing,
)
    for s in eachindex(st.owners)
        _publish_particle_replacement!(st.owners[s], prepared[s])
        st.owners[s].q, st.owners[s].m = st._species_scalars[s]
    end
    _copy_hybrid_fields!(st.fields, fields)
    copyto!(st._population_counts, counts)
    for name in (
        :alpha,
        :next_index,
        :initial_next_index,
        :initial_totals,
        :births,
        :exits,
        :last_births,
        :last_exits,
    )
        copyto!(getproperty(st, name), getproperty(source, name))
    end
    st.source_elapsed = source.source_elapsed
    st.cumulative = source.cumulative
    st.ion_wall_history = get(source, :ion_wall, nothing)
    rng === st.rng_candidate || copy!(st.rng_candidate, rng)
    rng === st.rng || copy!(st.rng, rng)
    st.last_report = report
    st.thermal === nothing || (st.thermal.history[] = thermal_history)
    conduction = _open_hall_conduction(st)
    conduction === nothing || (conduction.history[] = conduction_history)
    bath = _open_hall_electron_bath(st)
    bath === nothing || (bath.history[] = bath_history)
    thermostat = _open_hall_thermostat(st)
    thermostat === nothing || (thermostat.history[] = thermostat_history)
    donor_ref = _open_hall_donor_ref(_open_hall_pressure_policy(st))
    donor_ref === nothing || (donor_ref[] = planar_witness)
    inertia = _open_hall_inertia(st)
    inertia === nothing || (inertia.witness[] = inertia_witness)
    st.last_dt[] = last_dt
    st.time[] = time
    st.step[] = step
    st.initialized[] = initialized
    return st
end

function _open_hall_workspace(op::MixedShockOperators{D,T}, inertia) where {D,T}
    A() = zeros(T, op.n)
    V() = (A(), A(), A())
    return _OpenHallWorkspace(
        HybridFields{D,T}(op.n),
        HybridFields{D,T}(op.n),
        MixedHallWorkspace(op),
        MixedHallProjectionWorkspace(op),
        inertia,
        V(),
        V(),
        V(),
        V(),
        V(),
        V(),
        V(),
        V(),
        ntuple(_ -> V(), 4),
        ntuple(_ -> zeros(_OpenHallQ, op.n), 4),
        ntuple(_ -> T[], 3),
        ntuple(_ -> T[], 3),
        0,
        0,
        0,
        zero(_OpenHallQ),
        zero(_OpenHallQ),
        zero(_OpenHallQ),
    )
end

"""
    OpenHallHybrid(op, physics, species, sources; rng, max_levels, max_births,
        max_particles, max_draws, targets, sat_speeds, shape=CIC(), B=nothing, pe=nothing,
        ion_boundary=(:absorbing, :absorbing), max_ion_wall_contacts=4096,
        ion_sheath_potential=nothing, electron_inflow_pressure=nothing, electron_conductivity=nothing,
        electron_thermal_bath=nothing, electron_temperature_relaxation=nothing, ...)

CPU D2/3 positive-ion synchronous Hall numerical reservoir model. The default
CIC, TSC and PCS fold the normal stencil on the endpoint nodes.
`ion_boundary` independently selects `:absorbing`, `:specular` or a partial
absorption fraction for each x face. A reflecting face requires zero
represented injection. The contact limit bounds repeated partial trajectories.
A signed `ion_sheath_potential` can turn ions before collection at each x face.
It prescribes the material-minus-plasma potential. Active sheath faces need
zero represented injection and keep their material impact energy and sheath
work separate from the plasma-side loss receipts.
Magnetic and electron thermal conditions have independent settings.
Isothermal electrons are the default closure. On singleton transverse axes,
positive `HybridModel.de2` or `HybridModel.η` enables axial current inertia
or Ohmic induction with zero magnetic SAT and identically zero `Bx`.
Both terms may be active together. The axial SBP solve retains the ideal
tangential electric trace at each x face. Interior resistive work goes to
the isothermal reservoir, and the ion force excludes direct resistive drag.
With `EvolvingElectrons`, seed
positive stored pressure and supply both electron inlet pressures for the
default RK pressure policy. With `electron_pressure_transport=:planar_donor`,
nonnegative stored and inlet pressures are supported on a grid with singleton
transverse axes. This donor SSP method uses the accepted longitudinal ion
velocity throughout the field macro step. A positive scalar conductivity
joins those stages as insulated Fourier diffusion using the same frozen
density. Set `electron_conductivity=(scalar=κ, electron_mass=mₑ, alpha=α)`
to apply a hot-donor free-streaming cap to internal planar heat transfers.
On a resolved transverse grid, `electron_pressure_transport=:multidimensional_donor`
advances cold pressure and magnetic induction in the same projected SSP stages.
A constant scalar conductivity exchanges heat conservatively through the graph faces.
The same scalar hot-donor cap applies independently to each internal face.
A field-aligned tensor can use positive axial and diagonal exchanges when its
mesh-scaled tensor satisfies the donor stage bound. Its optional cap limits
the total outgoing flux magnitude per hot node across all of its links.
A finite-capacity Robin reservoir can join the same SSP stages at either
x face. It exchanges heat with each boundary node using that node's SBP
face area and the shared stage reservoir temperature. The accepted pressure
enters the ion kick and completed Ohm field.
Each inlet is sampled only when the electron velocity points into the domain.
A positive scalar `electron_conductivity` adds isotropic temperature diffusion.
A D-tuple sets separate nonnegative conductivities along the fixed grid axes.
A named tuple `(parallel=..., perpendicular=..., reference_temperature=...,
magnetic_scale=...)` enables capped Spitzer field-aligned diffusion. The
coefficients describe the high-magnetization limits, with a smooth isotropic
limit at zero magnetic field. The temperature cap bounds conductivity.
Adding `electron_mass=...` and `alpha=...` to that tuple saturates each node
sample's heat flux q by `q*c/(c+|q|₁)`, with `c = alpha*pe*sqrt(Θ/electron_mass)`.
A volumetric thermostat `electron_temperature_relaxation=(rate=ν, temperature=Θref)`
relaxes pressure toward `n*Θref` during the same stages. Its rate and reference
temperature can be scalars or grid arrays, and its net work is reported
separately from conduction and face heat.
Conductive edges have an insulated exterior by default. With `electron_thermal_bath`, each x face accepts
`nothing`, `(coefficient=..., temperature=...)` for local Robin heat exchange,
or `(outward_flux=...,)` for a signed prescribed heat flux per unit area.
A prescribed flux can be constant or `(intercept=..., slope=...)` in exact
physical source time. A Robin temperature can change from `initial` toward
`asymptote` using `(initial=..., asymptote=..., timescale=...)`. Both
temperatures and the half-transition time must be strictly positive.
Alternatively a Robin face accepts `(coefficient=..., temperature=...,
heat_capacity=...)` for a finite, uniform-temperature bath. The initial
temperature and the capacity of the complete face must be positive.
The intended perpendicular space has Bx=Jx=0 at both x faces; represented
residual gates apply.
Transverse axes are periodic. This is a restrictive
numerical boundary model, not transparent Hall outflow or a stability theorem.
`species` must have ordinary Vector leaves and distinct 16/48 provenance namespaces;
`sources[s]` is a same-precision `(left,right)` pair of OpenHallReservoir records.
The supplied stock RNG is transferred to model ownership; do not draw externally.
Call init! once after filling particle values. See docs/OPEN_HALL_HYBRID.md.
"""
function OpenHallHybrid(
    op::MixedShockOperators{D,T},
    physics::HybridModel,
    species::AbstractVector,
    sources::AbstractVector;
    rng,
    max_levels,
    max_births,
    max_particles,
    max_draws,
    namespaces = collect(0:(length(species)-1)),
    targets = ((zero(T), zero(T)), (zero(T), zero(T))),
    sat_speeds = (zero(T), zero(T)),
    shape::ShapeFunction = CIC(),
    ion_boundary = (:absorbing, :absorbing),
    max_ion_wall_contacts = _OPEN_HALL_DEFAULT_PARTIAL_CONTACT_LIMIT,
    ion_sheath_potential = nothing,
    B = nothing,
    pe = nothing,
    electron_inflow_pressure = nothing,
    electron_conductivity = nothing,
    electron_thermal_bath = nothing,
    electron_temperature_relaxation = nothing,
    electron_pressure_transport = nothing,
    pressure_rtol = nothing,
    pressure_atol = nothing,
    kwargs...,
) where {D,T}
    _mixed_storage(op)
    _open_hall_physics(physics, T)
    shape isa Union{CIC,TSC,PCS} ||
        throw(ArgumentError("open Hall particle shape must be CIC, TSC or PCS"))
    thermal = if physics.closure isa EvolvingElectrons{T}
        _open_hall_make_thermal(
            op,
            electron_inflow_pressure,
            pressure_rtol === nothing ? sqrt(eps(T)) : pressure_rtol,
            pressure_atol === nothing ? zero(T) : pressure_atol,
            electron_conductivity,
            electron_thermal_bath,
            electron_temperature_relaxation,
            electron_pressure_transport,
        )
    else
        all(
            isnothing,
            (
                pe,
                electron_inflow_pressure,
                pressure_rtol,
                pressure_atol,
                electron_conductivity,
                electron_thermal_bath,
                electron_temperature_relaxation,
                electron_pressure_transport,
            ),
        ) || throw(ArgumentError("open Hall thermal inputs require EvolvingElectrons"))
        nothing
    end
    1 <= length(species) <= 65536 && all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(
            ArgumentError(
                "open Hall requires 1..65536 same-grid-precision Vector-backed populations",
            ),
        )
    length(sources) == length(species) && all(s -> s isa NTuple{2,OpenHallReservoir{T}}, sources) ||
        throw(ArgumentError("open Hall requires one fixed same-precision source pair per species"))
    _open_hall_sat_parameters(T, targets, sat_speeds)
    inertia = _open_hall_make_inertia(op, physics, sat_speeds)
    length(namespaces) == length(species) ||
        throw(DimensionMismatch("open Hall namespace count differs"))
    ids = UInt64[_particle_species(s) for s in namespaces]
    length(unique(ids)) == length(ids) ||
        throw(ArgumentError("open Hall requires distinct species namespaces"))
    owners = _ElectrostaticHostParticle{D,T}[ps for ps in species]
    scalars = Tuple{T,T}[(ps.q, ps.m) for ps in species]
    for (q, m) in scalars
        _validated_charge_mass(q, m, T)
        _stored_positive(q) ||
            throw(ArgumentError("open Hall requires positive original ion charge"))
    end
    controls = _open_hall_controls(T; max_levels, max_births, max_particles, max_draws, kwargs...)
    counts = Int[nparticles(ps) for ps in species]
    sum(BigInt, counts) <= controls.max_particles ||
        throw(ArgumentError("open Hall initial population exceeds max_particles"))
    records = NTuple{2,OpenHallReservoir{T}}[pair for pair in sources]
    fluxes = NTuple{2,T}[map(_open_hall_source, pair) for pair in records]
    walls = _open_hall_ion_boundary(
        ion_boundary,
        T,
        max_ion_wall_contacts;
        sheath_potential = ion_sheath_potential,
    )
    if walls !== nothing
        area = prod(_exact_rational, Base.tail(op.L))
        for (record, flux) in zip(records, fluxes), side = 1:2
            _open_hall_ion_face_is_absorbing(walls, side) ||
                iszero(_open_hall_birth_rate(record[side], flux[side], area)) ||
                throw(
                    ArgumentError(
                        "open Hall reflecting or sheathed ion face requires zero injector rate",
                    ),
                )
        end
    end
    rng isa Union{Random.Xoshiro,Random.MersenneTwister} ||
        throw(ArgumentError("open Hall requires Xoshiro or MersenneTwister"))
    _validate_collisional_rng(rng)
    rngs = _open_hall_rng_pair(rng)
    _validate_collisional_rng_pair(rngs[1], rngs[2], "open Hall")
    fields = HybridFields{D,T}(op.n)
    if pe !== nothing
        _mixed_array(pe, op, "open Hall pressure seed"; finite = true)
        if thermal !== nothing && thermal.planar_donor !== nothing
            all(>=(zero(T)), pe) ||
                throw(ArgumentError("open Hall donor pressure seed must be nonnegative"))
        else
            all(>(zero(T)), pe) ||
                throw(ArgumentError("open Hall pressure seed must be strictly positive"))
        end
        copyto!(fields.pe, pe)
    end
    if B === nothing
        Q = _exact_rational
        for c = 1:3, I in CartesianIndices(fields.n)
            fraction = Q(op.coordinates[1][I[1]]) / Q(op.L[1])
            fields.B[c][I] =
                c == 1 ? zero(T) :
                _from_exact(T, (1 - fraction) * Q(targets[1][c-1]) + fraction * Q(targets[2][c-1]))
        end
    else
        B isa NTuple{3,Array{T,D}} ||
            throw(ArgumentError("open Hall seed B requires matching ordinary Arrays"))
        for c = 1:3
            _mixed_array(B[c], op, "open Hall magnetic seed"; finite = true)
            copyto!(fields.B[c], B[c])
        end
    end
    # Q-valued controls contain BigInts; cache their values independently rather
    # than letting a later mutable scalar edit change both sides of the binding.
    configuration = deepcopy(
        _open_hall_configuration(
            op,
            physics,
            scalars,
            ids,
            records,
            targets,
            sat_speeds,
            controls,
            shape,
            thermal,
            walls,
        ),
    )
    ns = length(owners)
    st = _open_hall_publish(
        (
            op,
            physics,
            shape,
            fields,
            owners::Vector{_ElectrostaticHostParticle{D,T}},
            scalars::Vector{Tuple{T,T}},
            counts::Vector{Int},
            ids::Vector{UInt64},
            records::Vector{NTuple{2,OpenHallReservoir{T}}},
            fluxes::Vector{NTuple{2,T}},
            targets::NTuple{2,NTuple{2,T}},
            sat_speeds::NTuple{2,T},
            controls,
            configuration,
        ),
        rngs,
        (
            zeros(_OpenHallQ, 2ns),
            ones(UInt64, ns),
            ones(UInt64, ns),
            [_OpenHallExchange() for _ = 1:ns],
            [_OpenHallExchange() for _ = 1:2ns],
            [_OpenHallExchange() for _ = 1:2ns],
            [_OpenHallExchange() for _ = 1:2ns],
            [_OpenHallExchange() for _ = 1:2ns],
            zero(_OpenHallQ),
            _OpenHallCumulative(),
            Ref(false),
            Ref(zero(T)),
            Ref(0),
            Ref(zero(T)),
            nothing,
            _open_hall_workspace(op, inertia),
            thermal,
            walls,
            nothing,
            false,
        ),
    )
    _open_hall_binding(st, species; values = false, counts = false)
    _open_hall_storage(st) # Original opaque RNG metadata is checked before use.
    return st
end

# The borrowed RNG and its detached candidate share one concrete type R. Keeping
# them as one Tuple{R,R} into a non-inlined publisher preserves that link for
# inference; the caller-side Union{Xoshiro,MersenneTwister} would split them.
_open_hall_rng_pair(rng::R) where {R} = (rng, deepcopy(rng)::R)
@noinline _open_hall_publish(before::Tuple, rngs::Tuple{R,R}, after::Tuple) where {R} =
    OpenHallHybrid(before, rngs, after)

function _open_hall_pair_duration(h::T, level::Int) where {T}
    delta = ldexp(h, -level)
    half = delta / T(2)
    isfinite(delta) &&
        isfinite(half) &&
        delta > 0 &&
        half > 0 &&
        (BigInt(1) << level) * _exact_rational(delta) == _exact_rational(h) &&
        2 * _exact_rational(half) == _exact_rational(delta) || throw(
        ArgumentError(
            "open Hall dyadic field durations must preserve the complete external interval",
        ),
    )
    _require_resolved_dt("OpenHallHybrid paired field trial", half)
    return delta, half
end

_open_hall_magnetic(B, op) = prod(_exact_rational, op.dx) * _mixed_qdot(B, B, op) / 2
_open_hall_power(B, rate, op) = prod(_exact_rational, op.dx) * _mixed_qdot(B, rate, op)

function _open_hall_projection_metrics!(w, report; field)
    # Keep the stored report quantity comparable to the full-row schema-1 history.
    equation = report.solve.full_equation
    constraint = report.solve.constraints
    w.worst_equation = max(w.worst_equation, equation.residual)
    w.worst_constraint =
        max(w.worst_constraint, constraint.scaled_divergence, constraint.scaled_normal_current)
    work = field ? report.orthogonality_work : report.power_change
    w.worst_work = max(w.worst_work, abs(work))
    return nothing
end
function _open_hall_project_field!(st, out, B)
    c, w = st.controls.projection, st.work
    w.field_projections += 1
    result = try
        project_mixed_field!(
            out,
            B,
            st.op,
            w.projection;
            rtol = c.rtol,
            atol = c.atol,
            work_rtol = c.work_rtol,
            work_atol = c.work_atol,
        )
    catch err
        err isa MixedHallProjectionError || rethrow()
        throw(_OpenHallRetry(:projection, err))
    end
    _open_hall_require_inertial_projection(st, out, B)
    _open_hall_projection_metrics!(w, result; field = true)
    return nothing
end

function _open_hall_stage_projection!(st, out, raw)
    if _open_hall_inertia(st) !== nothing
        _open_hall_project_field!(st, out, raw)
        return zero(_OpenHallQ)
    end
    before = _open_hall_magnetic(raw, st.op)
    _open_hall_project_field!(st, out, raw)
    return _open_hall_magnetic(out, st.op) - before
end

function _open_hall_project_rate!(st, out, rate, B)
    c, w = st.controls.projection, st.work
    w.rate_projections += 1
    result = try
        project_mixed_rate!(
            out,
            rate,
            B,
            st.op,
            w.projection;
            rtol = c.rtol,
            atol = c.atol,
            state_rtol = c.state_rtol,
            state_atol = c.state_atol,
            work_rtol = c.work_rtol,
            work_atol = c.work_atol,
        )
    catch err
        err isa MixedHallProjectionError || rethrow()
        throw(_OpenHallRetry(:projection, err))
    end
    _open_hall_require_inertial_projection(st, out, rate)
    _open_hall_projection_metrics!(w, result; field = false)
    return nothing
end

_open_hall_electron_internal(st, pressure) =
    _open_hall_electron_internal(st.op, st.model.closure.γ, pressure)

function _open_hall_electron_internal(op, gamma, pressure)
    Q = _exact_rational
    gamma_minus_one = Q(gamma) - 1
    area = prod(Q, Base.tail(op.dx))
    weighted = sum(Q(op.sbp.H[I[1]]) * Q(pressure[I]) for I in CartesianIndices(pressure))
    return area * weighted / gamma_minus_one
end

function _open_hall_thermal_ledger_valid(ledger, bath = nothing, thermostat = nothing)
    _open_hall_finite_scalars(ledger)
    ledger.delta_energy ==
    ledger.pressure_work - sum(ledger.outward_enthalpy) + ledger.spatial_defect + ledger.rk_defect -
    _open_hall_external_heat_outward(bath, thermostat) ||
        throw(ArgumentError("open Hall thermal ledger does not balance its represented channels"))
    return nothing
end

function _open_hall_validate_thermal_history(
    st,
    history,
    pressure,
    step,
    report,
    cumulative,
    bath_history = nothing,
    thermostat_history = nothing,
)
    history isa _OpenHallThermalHistory ||
        throw(ArgumentError("evolving open Hall requires completed thermal history"))
    _open_hall_finite_scalars((history.initial_energy, history.error, history.tolerance))
    _open_hall_thermal_ledger_valid(
        history.last,
        _open_hall_bath_last(bath_history),
        _open_hall_thermostat_last(thermostat_history),
    )
    _open_hall_thermal_ledger_valid(
        history.cumulative,
        _open_hall_bath_cumulative(bath_history),
        _open_hall_thermostat_cumulative(thermostat_history),
    )
    total_flux = sum(history.cumulative.outward_enthalpy)
    donor = _open_hall_pressure_policy(st) !== nothing
    initial_valid = donor ? history.initial_energy >= 0 : history.initial_energy > 0
    exact_channels = donor || bath_history !== nothing || thermostat_history !== nothing
    initial_valid &&
        0 <= history.error <= history.tolerance &&
        _open_hall_electron_internal(st, pressure) ==
        history.initial_energy + history.cumulative.delta_energy &&
        cumulative.electron_enthalpy == (total_flux, total_flux) ||
        throw(ArgumentError("open Hall field and cumulative thermal histories are inconsistent"))
    if exact_channels
        residual =
            cumulative.field.delta_magnetic +
            cumulative.kick_energy +
            history.cumulative.delta_energy +
            cumulative.field.outward_poynting +
            total_flux +
            _open_hall_external_heat_outward(
                _open_hall_bath_cumulative(bath_history),
                _open_hall_thermostat_cumulative(thermostat_history),
            )
        cumulative.energy_residual == (residual, residual) || throw(
            ArgumentError(
                "open Hall cumulative energy residual disagrees with its thermal channels",
            ),
        )
    end
    if step == 0
        for ledger in (history.last, history.cumulative)
            all(
                iszero,
                (
                    ledger.delta_energy,
                    ledger.pressure_work,
                    ledger.outward_enthalpy...,
                    ledger.spatial_defect,
                    ledger.rk_defect,
                ),
            ) || throw(ArgumentError("unadvanced open Hall thermal ledger must be zero"))
        end
        iszero(history.error) && iszero(history.tolerance) ||
            throw(ArgumentError("unadvanced open Hall thermal controller history must be zero"))
    else
        flux = sum(history.last.outward_enthalpy)
        report.electron_enthalpy == (flux, flux) ||
            throw(ArgumentError("open Hall last thermal flux differs from the accepted report"))
        if exact_channels
            change =
                report.field.delta_magnetic +
                report.kick_energy +
                report.event_energy +
                history.last.delta_energy
            report.energy_change == (change, change) || throw(
                ArgumentError("open Hall thermal report energy differs from its physical channels"),
            )
        end
        if step == 1
            for field in fieldnames(_OpenHallThermalLedger)
                getfield(history.last, field) == getfield(history.cumulative, field) || throw(
                    ArgumentError("first open Hall step must match cumulative thermal receipt"),
                )
            end
        end
    end
    return nothing
end

@inline function _open_hall_electron_velocity(ui, w, d, I)
    return _open_hall_electron_velocity(ui[d][I], w.J[d][I], w.ninv[I])
end

@inline function _open_hall_electron_velocity(ion, current, reciprocal)
    Q = _exact_rational
    return Q(ion) - Q(current) * Q(reciprocal)
end

# The electron velocity ui - J/n as a double-double, with the size of its terms.
@inline function _open_hall_velocity_pair(ion, current, reciprocal)
    product, low = _eft_two_product(Float64(current), Float64(reciprocal))
    velocity, rest = _eft_two_sum(Float64(ion), -product)
    return velocity, rest - low, abs(Float64(ion)) + abs(product)
end

# The flux p*(ui - J/n), with whether it is certainly rounded once from the exact
# value. Neglected roundings stay below 81 * 2^-106 times the size of the terms
# while products are far from the ends of the range. `bound` is four times that.
@inline function _open_hall_certified_flux(
    pressure::T,
    ion::T,
    current::T,
    reciprocal::T,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || return zero(T), false
    velocity, rest, size = _open_hall_velocity_pair(ion, current, reciprocal)
    factor = Float64(pressure)
    magnitude = abs(factor) * size
    iszero(magnitude) &&
        return zero(T), iszero(pressure) || (iszero(ion) && iszero(current))
    0x1p-400 <= magnitude <= 0x1p500 && abs(factor) <= 0x1p500 || return zero(T), false
    head, low = _eft_two_product(factor, velocity)
    value, tail = _eft_two_sum(head, fma(factor, rest, low))
    bound = 4 * 81 * 0x1p-106 * magnitude
    return _certain_rounding(T, value, value + (tail - bound), value + (tail + bound))
end
_open_hall_certified_flux(pressure::T, ion, current, reciprocal) where {T} = zero(T), false

@inline function _open_hall_pressure_flux(pressure::T, ion, current, reciprocal) where {T}
    value, certified = _open_hall_certified_flux(pressure, ion, current, reciprocal)
    certified && return value
    velocity = _open_hall_electron_velocity(ion, current, reciprocal)
    return _from_exact(T, _exact_rational(pressure) * velocity)
end

# The advective rate -gamma*divergence + (gamma - 1)*sum(ue .* gradient), certified
# like the flux with (D + 8)^2 in place of 81.
@inline function _open_hall_certified_rate(
    gamma::Union{Float32,Float64},
    divergence::T,
    ions::NTuple{D,T},
    currents::NTuple{D,T},
    reciprocal::T,
    gradients::NTuple{D,T},
) where {D,T<:Union{Float32,Float64}}
    _boris_accuracy_mode() && 1 < gamma <= 0x1p100 || return zero(T), false
    head = tail = size = largest = 0.0
    resting = true
    for d = 1:D
        velocity, rest, terms = _open_hall_velocity_pair(ions[d], currents[d], reciprocal)
        gradient = Float64(gradients[d])
        product, low = _eft_two_product(velocity, gradient)
        head, carry = _eft_two_sum(head, product)
        tail += carry + fma(rest, gradient, low)
        size += terms * abs(gradient)
        largest = max(largest, abs(gradient))
        resting &= iszero(gradient) || (iszero(ions[d]) && iszero(currents[d]))
    end
    factor, factor_rest = _eft_two_sum(Float64(gamma), -1.0)
    work, work_low = _eft_two_product(factor, head)
    work_rest = fma(factor, tail, fma(factor_rest, head, work_low))
    flow, flow_rest = _eft_two_product(-Float64(gamma), Float64(divergence))
    magnitude = abs(flow) + factor * size
    iszero(magnitude) && return zero(T), resting && iszero(divergence)
    0x1p-400 <= magnitude <= 0x1p500 && size <= 0x1p500 && largest <= 0x1p500 ||
        return zero(T), false
    total, low = _eft_two_sum(flow, work)
    value, rest = _eft_two_sum(total, low + (flow_rest + work_rest))
    bound = 4 * (D + 8)^2 * 0x1p-106 * magnitude
    return _certain_rounding(T, value, value + (rest - bound), value + (rest + bound))
end
_open_hall_certified_rate(gamma, divergence::T, ions, currents, reciprocal, gradients) where {T} =
    zero(T), false

# Exact sums of ue .* grad(pe) and of the stored pressure rate, over both x faces
# and over the interior. Cells in one region share their quadrature weight.
struct _OpenHallPressureSums
    work::NTuple{2,_ExactTripleSum}
    rate::NTuple{2,_ExactProductSum}
end
_OpenHallPressureSums() = _OpenHallPressureSums(
    (_ExactTripleSum(), _ExactTripleSum()),
    (_ExactProductSum(), _ExactProductSum()),
)

@inline function _open_hall_add_pressure!(
    sums,
    face::Bool,
    ions::NTuple{D,T},
    currents::NTuple{D,T},
    reciprocal::T,
    gradients::NTuple{D,T},
    rate::T,
) where {D,T}
    region = face ? 1 : 2
    for d = 1:D
        _add_product!(sums.work[region].products, ions[d], gradients[d])
        _add_product!(sums.work[region], -currents[d], reciprocal, gradients[d])
    end
    _add_product!(sums.rate[region], rate, one(T))
    return nothing
end

# Pressure work and electron internal power over the summed cells.
function _open_hall_pressure_totals(sums, area, gamma_minus_one, H)
    faces, interior = area * _exact_rational(H[1]), area * _exact_rational(H[2])
    weighted(pair) = faces * _exact_rational(pair[1]) + interior * _exact_rational(pair[2])
    return weighted(sums.work), weighted(sums.rate) / gamma_minus_one
end

@inline _open_hall_advective_pressure_rate(gamma, gamma_minus_one, divergence, work) =
    -gamma * _exact_rational(divergence) + gamma_minus_one * work

@inline function _open_hall_upwind_pressure(
    gamma,
    velocity,
    pressure,
    inflow,
    stored_flux,
    weight,
    normal,
)
    outward = normal * velocity
    boundary = outward * _exact_rational(outward < 0 ? inflow : pressure)
    interior = normal * _exact_rational(stored_flux)
    return gamma * (interior - boundary) / weight, boundary
end

_open_hall_conduction_history(::Nothing) = nothing
_open_hall_conduction_history(work) = work.history[]

_open_hall_empty_conduction(::_OpenHallConduction, op) = _OpenHallConductionLedger()
_open_hall_donor_heat_count(::_OpenHallPlanarConduction, op) = op.n[1] - 1
_open_hall_donor_heat_count(
    work::Union{_OpenHallMultidimConduction,_OpenHallMultidimTensorConduction},
    op,
) = length(work.faces)

function _open_hall_empty_conduction(work::_OpenHallDonorConduction, op)
    count = _open_hall_donor_heat_count(work, op)
    return _OpenHallPlanarHeatLedger(zeros(_OpenHallQ, count), zeros(_OpenHallQ, count))
end

_open_hall_validate_conduction_history(::_OpenHallConduction, history, step, op) =
    _open_hall_validate_conduction_history(history, step)

function _open_hall_validate_conduction_history(work::_OpenHallDonorConduction, history, step, op)
    history isa _OpenHallPlanarHeatHistory ||
        throw(ArgumentError("open Hall donor conduction requires its oriented heat history"))
    arrays = _open_hall_planar_heat_arrays(history)
    _mixed_noalias(arrays, "open Hall donor heat history")
    count = _open_hall_donor_heat_count(work, op)
    for channel in arrays
        length(channel) == count && all(x -> isfinite(x) && x >= 0, channel) ||
            throw(ArgumentError("open Hall donor heat receipt has invalid link energy"))
        step == 0 &&
            !all(iszero, channel) &&
            throw(ArgumentError("unadvanced open Hall donor heat receipts must be zero"))
    end
    last, total = history.last, history.cumulative
    for (a, b) in ((last.forward, total.forward), (last.backward, total.backward))
        all(i -> a[i] <= b[i], eachindex(a)) && (step != 1 || a == b) ||
            throw(ArgumentError("open Hall latest donor heat exceeds its cumulative link receipt"))
    end
    return nothing
end

function _open_hall_validate_conduction_history(history, step)
    history isa _OpenHallConductionHistory ||
        throw(ArgumentError("conducting open Hall requires a completed diffusion history"))
    for ledger in (history.last, history.cumulative)
        values = (ledger.energy_defect, ledger.ideal_entropy, ledger.represented_entropy)
        _open_hall_finite_scalars(values)
        ledger.ideal_entropy >= 0 ||
            throw(ArgumentError("open Hall ideal conductive entropy cannot be negative"))
        if iszero(ledger.ideal_entropy)
            iszero(ledger.energy_defect) && iszero(ledger.represented_entropy) || throw(
                ArgumentError("zero ideal diffusion cannot produce represented conductive work"),
            )
        end
        step == 0 &&
            !all(iszero, values) &&
            throw(ArgumentError("unadvanced open Hall conductive history must be zero"))
    end
    last, total = history.last, history.cumulative
    last.ideal_entropy <= total.ideal_entropy || throw(
        ArgumentError("last open Hall ideal conductive entropy exceeds the cumulative history"),
    )
    if step == 1
        all(
            name -> getfield(last, name) == getfield(total, name),
            fieldnames(_OpenHallConductionLedger),
        ) || throw(
            ArgumentError("first open Hall conductive receipt must equal its cumulative history"),
        )
    end
    return nothing
end

function _open_hall_validate_bath_history(
    bath::_OpenHallElectronBath{F,_OpenHallPlanarBathHistory},
    history,
    step,
) where {F}
    step isa Int && step >= 0 && history isa _OpenHallPlanarBathHistory ||
        throw(ArgumentError("open Hall donor finite bath requires a completed heat history"))
    last, total = history.last, history.cumulative
    for side = 1:2
        channels = (last.inward[side], last.outward[side], total.inward[side], total.outward[side])
        _open_hall_finite_scalars(channels)
        0 <= channels[1] <= channels[3] && 0 <= channels[2] <= channels[4] ||
            throw(ArgumentError("invalid or unordered open Hall donor bath heat channels"))
        if iszero(step) || bath.faces[side] === nothing
            all(iszero, channels) ||
                throw(ArgumentError("unadvanced or insulated open Hall donor bath carries heat"))
        end
        if step == 1
            channels[1] == channels[3] && channels[2] == channels[4] || throw(
                ArgumentError("first open Hall donor bath step must equal its cumulative heat"),
            )
        end
    end
    _open_hall_donor_bath_opening(bath, history)
    return nothing
end

# The accepted current and previous reservoir energies have one owner:
# the initial finite inventory and the respective cumulative heat receipt.
function _open_hall_donor_bath_opening(bath, history)
    closing = _open_hall_finite_bath_energies(bath, history.cumulative)
    closing === nothing && throw(ArgumentError("open Hall donor bath lacks a finite reservoir"))
    opening = ntuple(Val(2)) do side
        energy = closing[side]
        energy === nothing && return nothing
        start = energy - _open_hall_bath_face_work(history.last, side)
        energy > 0 && start > 0 ||
            throw(ArgumentError("open Hall donor finite bath needs positive accepted energies"))
        start
    end
    return (; opening, closing)
end

function _open_hall_validate_bath_history(bath, history, step)
    if bath === nothing
        history === nothing ||
            throw(ArgumentError("open Hall bath history requires an active face"))
        return nothing
    end
    step isa Int && step >= 0 ||
        throw(ArgumentError("open Hall bath history requires a nonnegative Int step"))
    history isa _OpenHallBathHistory ||
        throw(ArgumentError("open Hall bath requires a completed thermal boundary history"))
    finite_bath = _open_hall_has_finite_bath(bath)
    for ledger in (history.last, history.cumulative)
        values = (
            ledger.inward...,
            ledger.outward...,
            ledger.represented_inward...,
            ledger.ideal_joint_entropy,
            ledger.represented_joint_entropy,
        )
        _open_hall_finite_scalars(values)
        all(>=(0), ledger.inward) &&
            all(>=(0), ledger.outward) &&
            ledger.ideal_joint_entropy >= 0 &&
            (finite_bath || ledger.represented_joint_entropy >= 0) ||
            throw(ArgumentError("invalid open Hall boundary heat or entropy history"))
        (
            _open_hall_has_robin_heat(bath) ||
            (iszero(ledger.ideal_joint_entropy) && iszero(ledger.represented_joint_entropy))
        ) || throw(ArgumentError("open Hall prescribed heat has no Robin entropy receipt"))
        for side = 1:2
            face = bath.faces[side]
            if face === nothing ||
               (!_open_hall_prescribed_heat(face) && iszero(ledger.ideal_joint_entropy))
                all(
                    iszero,
                    (ledger.inward[side], ledger.outward[side], ledger.represented_inward[side]),
                ) || throw(
                    ArgumentError("inactive or zero-jump open Hall thermal face carries heat"),
                )
            end
        end
        if step == 0
            all(iszero, values) ||
                throw(ArgumentError("unadvanced open Hall boundary heat history must be zero"))
        elseif iszero(ledger.ideal_joint_entropy) && !iszero(ledger.represented_joint_entropy)
            throw(
                ArgumentError(
                    "open Hall heat history has represented Robin entropy without an ideal jump",
                ),
            )
        end
    end
    last, total = history.last, history.cumulative
    all(
            side ->
                last.inward[side] <= total.inward[side] &&
                    last.outward[side] <= total.outward[side],
            1:2,
        ) &&
        last.ideal_joint_entropy <= total.ideal_joint_entropy &&
        (finite_bath || last.represented_joint_entropy <= total.represented_joint_entropy) ||
        throw(ArgumentError("open Hall cumulative boundary heat or entropy channels decrease"))
    if step == 1
        all(
            name -> getfield(last, name) == getfield(total, name),
            fieldnames(_OpenHallBathLedger),
        ) || throw(
            ArgumentError(
                "first open Hall boundary heat receipt must equal its cumulative history",
            ),
        )
    end
    energies = _open_hall_finite_bath_energies(bath, total)
    if energies !== nothing
        for side = 1:2
            energy = energies[side]
            energy === nothing && continue
            energy > 0 && energy - _open_hall_bath_face_work(last, side) > 0 ||
                throw(ArgumentError("finite open Hall bath needs positive accepted energies"))
        end
    end
    return nothing
end

function _open_hall_positive_progression(first, increment, count)
    last = first + (count - 1) * increment
    if increment < 0
        first, last, increment = last, first, -increment
    end
    last <= 0 && return zero(first)
    if first < 0
        # Here the positive tail is nonempty, so the offset fits in the row count.
        offset = floor(Int, -first / increment) + 1
        first += offset * increment
        count -= offset
    end
    return count * (first + last) / 2
end

function _open_hall_affine_outward_quadrature(flux, opening, width, count)
    first = _open_hall_flux_at(flux, opening)
    increment = _exact_rational(flux.slope) * width
    # The accepted path uses two RK4 halves per base interval. Group the
    # left, middle (twice) and right stage nodes into arithmetic progressions.
    left = _open_hall_positive_progression(first, increment, count)
    middle = _open_hall_positive_progression(first + increment / 2, increment, count)
    right = _open_hall_positive_progression(first + increment, increment, count)
    return width * (left + 4middle + right) / 6
end

function _open_hall_validate_affine_heat(st, faces, history, dt, elapsed, report, area)
    Q = _exact_rational
    duration = Q(dt)
    0 <= duration <= elapsed ||
        throw(ArgumentError("open Hall affine heat has an invalid completed source interval"))
    if iszero(duration)
        iszero(elapsed) && report === nothing ||
            throw(ArgumentError("open Hall affine heat seed has an advanced clock"))
        return nothing
    end
    report isa OpenHallStepReport &&
        isequal(report.dt, dt) &&
        0 <= report.level <= st.controls.max_levels ||
        throw(ArgumentError("open Hall affine heat requires its accepted dyadic level"))
    _, half = _open_hall_pair_duration(dt, report.level)
    width = Q(half)
    count = Base.checked_mul(2, Int(1) << report.level)
    opening = elapsed - duration
    for (side, face) in enumerate(faces)
        _open_hall_affine_heat(face) || continue
        flux = face.outward_flux
        finish = _open_hall_flux_at(flux, elapsed)
        outward = area * _open_hall_affine_outward_quadrature(flux, opening, width, count)
        for (ledger, start) in ((history.last, opening), (history.cumulative, zero(elapsed)))
            first = _open_hall_flux_at(flux, start)
            net = area * (elapsed - start) * (first + finish) / 2
            ledger.outward[side] - ledger.inward[side] == net ||
                throw(ArgumentError("open Hall affine heat differs from its analytic integral"))
            if first >= 0 && finish >= 0
                iszero(ledger.inward[side]) && ledger.represented_inward[side] <= 0 ||
                    throw(ArgumentError("open Hall outward affine heat carries inward work"))
            elseif first <= 0 && finish <= 0
                iszero(ledger.outward[side]) && ledger.represented_inward[side] >= 0 ||
                    throw(ArgumentError("open Hall inward affine heat carries outward work"))
            end
        end
        history.last.outward[side] == outward ||
            throw(ArgumentError("open Hall affine heat differs from its accepted stage quadrature"))
    end
    return nothing
end

function _open_hall_validate_prescribed_heat(st, bath, history, dt, elapsed, report)
    bath === nothing && return nothing
    _open_hall_has_prescribed_heat(bath) || return nothing
    history isa _OpenHallBathHistory ||
        throw(ArgumentError("prescribed heat requires a centered bath history"))
    Q = _exact_rational
    area = prod(Q, Base.tail(st.op.dx)) * prod(Base.tail(st.op.n))
    for (ledger, duration) in ((history.last, Q(dt)), (history.cumulative, elapsed))
        for (side, face) in enumerate(bath.faces)
            _open_hall_prescribed_heat(face) || continue
            _open_hall_affine_heat(face) && continue
            outward = area * duration * Q(face.outward_flux)
            ledger.outward[side] == max(outward, 0) &&
                ledger.inward[side] == max(-outward, 0) &&
                ledger.represented_inward[side] * Q(face.outward_flux) <= 0 || throw(
                ArgumentError(
                    "open Hall prescribed heat receipt differs from its flux and elapsed time",
                ),
            )
        end
    end
    _open_hall_has_affine_heat(bath) &&
        _open_hall_validate_affine_heat(st, bath.faces, history, dt, elapsed, report, area)
    return nothing
end

function _open_hall_heat_rowsum(st::OpenHallHybrid{D}, work, bath) where {D}
    thermostat = _open_hall_thermostat(st)
    work === nothing &&
        thermostat === nothing &&
        !_open_hall_has_robin_heat(bath) &&
        return zero(_OpenHallQ)
    op, density = st.op, st.fields.n
    Q = _exact_rational
    normal, transverse = _open_hall_heat_loss_coefficients(op, work)
    γm1 = Q(st.model.closure.γ) - 1
    bath_conductance =
        bath === nothing ? nothing :
        map(
            face ->
                face === nothing || _open_hall_prescribed_heat(face) ? zero(_OpenHallQ) :
                Q(face.coefficient),
            bath.faces,
        )
    bound = zero(_OpenHallQ)
    for I in CartesianIndices(density)
        ix = I[1]
        H = Q(op.sbp.H[ix])
        neighbors = Int(ix > 1) + Int(ix < op.n[1])
        coefficient = normal * neighbors / H + transverse
        if bath_conductance !== nothing && (ix == 1 || ix == op.n[1])
            coefficient += bath_conductance[ix == 1 ? 1 : 2] / H
        end
        diagonal = γm1 * coefficient / Q(density[I]) + _open_hall_thermostat_rate(thermostat, I)
        bound = max(bound, diagonal)
    end
    if _open_hall_has_finite_bath(bath)
        # The bath capacity is for an entire transverse face. Its loss rate
        # uses the sum of the same nodal area weights used in stage exchange.
        area = prod(BigInt(op.n[d]) * Q(op.dx[d]) for d = 2:D)
        for face in bath.faces
            _open_hall_finite_bath(face) || continue
            bound = max(bound, area * Q(face.coefficient) / Q(face.heat_capacity))
        end
    end
    return bound
end

function _open_hall_heat_loss_coefficients(op::MixedShockOperators{D}, work) where {D}
    work isa Union{Nothing,_OpenHallConduction} ||
        throw(ArgumentError("donor heat has a separate positivity bound from centered RK heat"))
    Q = _exact_rational
    if _open_hall_aligned_conduction(work)
        return _open_hall_aligned_heat_loss_coefficients(op, work.coefficient.parallel)
    end
    κ = _open_hall_conductivity_axes(work, Val(D))
    transverse = sum((2 * κ[d] / Q(op.dx[d])^2 for d = 2:D if op.n[d] > 1); init = zero(_OpenHallQ))
    return κ[1] / Q(op.dx[1]), transverse
end

function _open_hall_aligned_heat_loss_coefficients(op, parallel)
    Q = _exact_rational
    D = length(op.n)
    inverse_spacing = map(h -> inv(Q(h)), op.dx)
    # At either endpoint harmonic mean temperature is at most twice the
    # endpoint temperature. The normalized gradient has magnitude at
    # most 2/h. Each absolute tensor entry is bounded by κ_parallel.
    bound = 4 * Q(parallel) * sum(inverse_spacing[d] for d = 1:D if op.n[d] > 1)
    transverse = sum((2 * inverse_spacing[d] for d = 2:D if op.n[d] > 1); init = zero(_OpenHallQ))
    return bound, bound * transverse
end

# Every cell has its own temperature denominator, so sums of exact heat terms would grow
# with the grid and with every step. Round each term once to 128 bits and add exactly.
# Both cells of an edge use the same rounded transfer, so their powers still cancel.
_open_hall_heat_term(x::_OpenHallQ) = _round_significant(x, 128)

function _open_hall_conduction_prepare!(work, pe, density)
    Q = _exact_rational
    for I in CartesianIndices(pe)
        work.temperature[I] = Q(pe[I]) / Q(density[I])
    end
    fill!(work.power, zero(_OpenHallQ))
    return work.temperature, work.power
end

function _open_hall_conductive_edges!(st::OpenHallHybrid{D}, work, pe, density) where {D}
    op = st.op
    Q = _exact_rational
    temperature, power = _open_hall_conduction_prepare!(work, pe, density)
    area = prod(Q, Base.tail(op.dx))
    κ = _open_hall_conductivity_axes(work, Val(D))
    entropy = zero(_OpenHallQ)
    for d = 1:D
        count = op.n[d]
        count > 1 && !iszero(κ[d]) || continue
        area_coefficient = area * κ[d]
        metric = d == 1 ? area_coefficient / Q(op.dx[d]) : area_coefficient / Q(op.dx[d])^2
        for I in CartesianIndices(pe)
            # There is no exterior x edge. The transverse last edge wraps.
            i = I[d]
            d == 1 && i == count && continue
            j = i == count ? 1 : i + 1
            J = CartesianIndex(Base.setindex(Tuple(I), j, d))
            conductance = d == 1 ? metric : metric * Q(op.sbp.H[I[1]])
            left, right = temperature[I], temperature[J]
            difference = right - left
            iszero(difference) && continue
            transfer = _open_hall_heat_term(conductance * difference)
            power[I] += transfer
            power[J] -= transfer
            entropy += _open_hall_heat_term(transfer * difference / (left * right))
        end
    end
    return entropy
end

@inline function _open_hall_heat_direction(i, n, dimension, direction)
    if dimension == 1 && ((i == 1 && direction < 0) || (i == n && direction > 0))
        return -direction
    end
    return direction
end

@inline function _open_hall_entropy_edge(left, right, direction, inverse_spacing)
    # m*G(-1/Θ), where m = 2Θ_iΘ_j/(Θ_i+Θ_j). Keep the cancellation
    # explicit to avoid two divisions by small temperatures.
    scale = (2 * direction * inverse_spacing) / (left + right)
    return (weight = scale * left * right, gradient = scale * (right - left))
end

@inline function _open_hall_entropy_edge(temperature, I, d, direction, n, inverse_spacing)
    if n[d] == 1
        zero_q = zero(_OpenHallQ)
        return (node = I, weight = zero_q, gradient = zero_q)
    end
    i = I[d]
    direction = _open_hall_heat_direction(i, n[d], d, direction)
    j = i + direction
    j = j < 1 ? n[d] : j > n[d] ? 1 : j
    J = CartesianIndex(Base.setindex(Tuple(I), j, d))
    return (;
        node = J,
        _open_hall_entropy_edge(temperature[I], temperature[J], direction, inverse_spacing[d])...,
    )
end

function _open_hall_aligned_coefficients(config)
    Q = _exact_rational
    parallel = Q(config.parallel)
    return (
        parallel = parallel,
        difference = parallel - Q(config.perpendicular),
        reference = Q(config.reference_temperature),
        magnetic_scale2 = Q(config.magnetic_scale)^2,
    )
end

@inline function _open_hall_aligned_tensor(
    ::Type{T},
    temperature,
    fields,
    I,
    coefficients,
) where {T}
    theta_scale = if temperature >= coefficients.reference
        one(_OpenHallQ)
    else
        ratio = temperature / coefficients.reference
        ratio^2 * _scaled_positive_rational_root(T, ratio, RoundDown)
    end
    field =
        iszero(coefficients.difference) ? ntuple(_ -> zero(_OpenHallQ), 3) :
        map(a -> _exact_rational(a[I]), fields)
    norm2 = sum(abs2, field)
    tensor_factor =
        iszero(norm2) ? zero(_OpenHallQ) :
        coefficients.difference / (norm2 + coefficients.magnetic_scale2)
    return (;
        field,
        isotropic = coefficients.parallel - tensor_factor * norm2,
        tensor_factor,
        theta_scale,
    )
end

@inline function _open_hall_aligned_fluxes(edges::NTuple{D}, tensor, half_volume) where {D}
    projection =
        iszero(tensor.tensor_factor) ? zero(_OpenHallQ) :
        sum(tensor.field[d] * edges[d].gradient for d = 1:D)
    measure = half_volume * tensor.theta_scale
    return ntuple(Val(D)) do d
        iszero(edges[d].weight) && return zero(_OpenHallQ)
        measure *
        (tensor.isotropic * edges[d].gradient + tensor.tensor_factor * tensor.field[d] * projection)
    end
end

# Saturation constants of the flux-limited law, or nothing when unlimited.
function _open_hall_heat_limit(coefficient)
    haskey(coefficient, :alpha) || return nothing
    Q = _exact_rational
    return (alpha = Q(coefficient.alpha), inverse_mass = inv(Q(coefficient.electron_mass)))
end

# Free-streaming cap alpha*p*sqrt(Θ/m_e) at one node. The downward-rounded
# root is part of the law, like the Spitzer temperature factor.
function _open_hall_heat_cap(::Type{T}, limit, pressure, temperature) where {T}
    root = _scaled_positive_rational_root(T, temperature * limit.inverse_mass, RoundDown)
    return limit.alpha * _exact_rational(pressure) * root
end

# One factor cap/(cap+|q|_1) scales a whole node sample. With face flux
# q[d] = m[d]*s*(K*v)[d] = |weight[d]*flux[d]|*dx[d]/half_volume, the limited
# Euclidean flux stays strictly below the cap and each edge stays antisymmetric.
@inline function _open_hall_limited_fluxes(
    edges::NTuple{D},
    fluxes::NTuple{D},
    half_volume,
    spacing,
    cap,
) where {D}
    magnitude = sum(abs(edges[d].weight) * abs(fluxes[d]) * spacing[d] for d = 1:D) / half_volume
    iszero(magnitude) && return fluxes
    factor = cap / (cap + magnitude)
    return map(flux -> factor * flux, fluxes)
end

function _open_hall_aligned_edges!(st::OpenHallHybrid{D,T}, work, pe, density, B) where {D,T}
    op = st.op
    Q = _exact_rational
    temperature, power = _open_hall_conduction_prepare!(work, pe, density)
    coefficients = _open_hall_aligned_coefficients(work.coefficient)
    limit = _open_hall_heat_limit(work.coefficient)
    spacing = map(Q, op.dx)
    inverse_spacing = map(inv, spacing)
    area_half = prod(Base.tail(spacing)) / 2
    entropy = zero(_OpenHallQ)
    for I in CartesianIndices(pe)
        samples = map((-1, 1)) do direction
            ntuple(Val(D)) do d
                _open_hall_entropy_edge(temperature, I, d, direction, op.n, inverse_spacing)
            end
        end
        any(edges -> any(edge -> !iszero(edge.gradient), edges), samples) || continue
        tensor = _open_hall_aligned_tensor(T, temperature[I], B, I, coefficients)
        half_volume = area_half * Q(op.sbp.H[I[1]])
        cap = limit === nothing ? nothing : _open_hall_heat_cap(T, limit, pe[I], temperature[I])
        for edges in samples
            fluxes = _open_hall_aligned_fluxes(edges, tensor, half_volume)
            if cap !== nothing
                fluxes = _open_hall_limited_fluxes(edges, fluxes, half_volume, spacing, cap)
            end
            for d = 1:D
                edge = edges[d]
                iszero(edge.weight) && continue
                flux = fluxes[d]
                transfer = _open_hall_heat_term(edge.weight * flux)
                power[I] += transfer
                power[edge.node] -= transfer
                entropy += _open_hall_heat_term(edge.gradient * flux)
            end
        end
    end
    return entropy
end

function _open_hall_conduction_integral(powers, coefficients)
    powers[1] === nothing && return nothing
    return _OpenHallConductionLedger(
        sum(coefficients[i] * powers[i].energy_defect for i = 1:4),
        sum(coefficients[i] * powers[i].ideal_entropy for i = 1:4),
        sum(coefficients[i] * powers[i].represented_entropy for i = 1:4),
    )
end

function _open_hall_bath_integral(powers, coefficients)
    powers[1] === nothing && return nothing
    integrate(name) = sum(coefficients[i] * getproperty(powers[i], name) for i = 1:4)
    faces(name) =
        ntuple(side -> sum(coefficients[i] * getproperty(powers[i], name)[side] for i = 1:4), 2)
    return _OpenHallBathLedger(
        faces(:inward),
        faces(:outward),
        faces(:represented_inward),
        integrate(:ideal_joint_entropy),
        integrate(:represented_joint_entropy),
    )
end

_open_hall_bath_stage_faces(::Nothing, area, source_time = nothing, energies = nothing) = nothing
function _open_hall_bath_stage_faces(faces::Tuple, area, source_time = nothing, energies = nothing)
    Q = _exact_rational
    return ntuple(Val(2)) do side
        face = faces[side]
        face === nothing && return nothing
        _open_hall_prescribed_heat(face) &&
            return (inward = -area * _open_hall_flux_at(face.outward_flux, source_time),)
        temperature = if _open_hall_finite_bath(face)
            energies === nothing && throw(ArgumentError("finite open Hall bath needs stage energy"))
            energies[side] / Q(face.heat_capacity)
        else
            _open_hall_temperature_at(face.temperature, source_time)
        end
        return (
            conductance = area * Q(face.coefficient),
            temperature = temperature,
            reciprocal = inv(temperature),
        )
    end
end

@inline function _open_hall_bath_stage_power(face, pe, density, conductive_temperature)
    haskey(face, :inward) && return face.inward, zero(_OpenHallQ)
    Q = _exact_rational
    temperature = conductive_temperature === nothing ? Q(pe) / Q(density) : conductive_temperature
    power = _open_hall_heat_term(face.conductance * (face.temperature - temperature))
    affinity = iszero(power) ? zero(_OpenHallQ) : inv(temperature) - face.reciprocal
    return power, affinity
end

_open_hall_pressure_rate!(st, ::Nothing, pressure, density, ui, B, source_time, bath_energy) =
    nothing
function _open_hall_pressure_rate!(
    st::OpenHallHybrid{D,T},
    out::Array{T,D},
    pressure,
    density,
    ui,
    B,
    source_time,
    bath_energy,
) where {D,T}
    op, w, thermal = st.op, st.work.hall, st.thermal
    conduction = thermal.conduction
    conduction isa Union{Nothing,_OpenHallConduction} ||
        throw(ArgumentError("open Hall donor conduction requires the donor pressure step"))
    Q = _exact_rational
    gamma = Q(st.model.closure.γ)
    gamma_minus_one = gamma - 1
    area = prod(Q, Base.tail(op.dx))
    face_coefficient = area * gamma / gamma_minus_one
    for d = 1:D, I in CartesianIndices(pressure)
        value = _open_hall_pressure_flux(pressure[I], ui[d][I], w.J[d][I], w.ninv[I])
        isfinite(value) || throw(_OpenHallRetry(:pressure_flux_range, (axis = d, index = I)))
        thermal.flux[d][I] = value
    end
    _mixed_divergence!(thermal.divergence, thermal.flux, op)
    faces = (zero(_OpenHallQ), zero(_OpenHallQ))
    ideal_entropy = if conduction === nothing
        zero(_OpenHallQ)
    elseif _open_hall_aligned_conduction(conduction)
        _open_hall_aligned_edges!(st, conduction, pressure, density, B)
    else
        _open_hall_conductive_edges!(st, conduction, pressure, density)
    end
    bath = thermal.bath
    bath_faces = _open_hall_bath_stage_faces(
        bath === nothing ? nothing : bath.faces,
        area,
        source_time,
        bath_energy,
    )
    bath_inward = bath_outward = bath_represented = faces
    bath_ideal_entropy = bath_represented_entropy = zero(_OpenHallQ)
    thermostat_heat = thermostat_cool = thermostat_represented = zero(_OpenHallQ)
    thermostat = thermal.thermostat
    conductive_power = represented_entropy = zero(_OpenHallQ)
    sums = _OpenHallPressureSums()
    for I in CartesianIndices(pressure)
        on_face = I[1] == 1 || I[1] == op.n[1]
        ions, currents = ntuple(d -> ui[d][I], Val(D)), ntuple(d -> w.J[d][I], Val(D))
        gradients = ntuple(d -> w.gradp[d][I], Val(D))
        row = (ions, currents, w.ninv[I], gradients)
        if !on_face &&
           thermostat === nothing &&
           (conduction === nothing || iszero(conduction.power[I]))
            value, certified =
                _open_hall_certified_rate(st.model.closure.γ, thermal.divergence[I], row...)
            if certified
                out[I] = value
                _open_hall_add_pressure!(sums, false, row..., value)
                continue
            end
        end
        weight = Q(op.sbp.H[I[1]])
        volume = area * weight
        work = sum(_open_hall_electron_velocity(ui, w, d, I) * Q(w.gradp[d][I]) for d = 1:D)
        rate =
            _open_hall_advective_pressure_rate(gamma, gamma_minus_one, thermal.divergence[I], work)
        if on_face
            side, normal = I[1] == 1 ? (1, -1) : (2, 1)
            # Replace the normal stored p*u trace by the upwind reservoir trace.
            correction, flux = _open_hall_upwind_pressure(
                gamma,
                _open_hall_electron_velocity(ui, w, 1, I),
                pressure[I],
                thermal.faces[side],
                thermal.flux[1][I],
                weight,
                normal,
            )
            rate += correction
            faces = Base.setindex(faces, faces[side] + face_coefficient * flux, side)
        end
        represented = _from_exact(T, rate)
        isfinite(represented) || throw(_OpenHallRetry(:pressure_rate_range, I))
        if conduction !== nothing && !iszero(conduction.power[I])
            # Isolate the added conduction using the actual rounded combined
            # and counterfactual advective rates at this same stored stage.
            rate += gamma_minus_one * conduction.power[I] / volume
            combined = _from_exact(T, rate)
            isfinite(combined) || throw(_OpenHallRetry(:conductive_rate_range, I))
            transfer = volume * (Q(combined) - Q(represented)) / gamma_minus_one
            conductive_power += transfer
            represented_entropy += _open_hall_heat_term(transfer / conduction.temperature[I])
            represented = combined
        end
        if bath_faces !== nothing && on_face
            side = I[1] == 1 ? 1 : 2
            face = bath_faces[side]
            if face !== nothing
                temperature = conduction === nothing ? nothing : conduction.temperature[I]
                inward, affinity =
                    _open_hall_bath_stage_power(face, pressure[I], density[I], temperature)
                if !iszero(inward)
                    rate += gamma_minus_one * inward / volume
                    combined = _from_exact(T, rate)
                    isfinite(combined) ||
                        throw(_OpenHallRetry(:bath_rate_range, (side = side, index = I)))
                    transfer = volume * (Q(combined) - Q(represented)) / gamma_minus_one
                    if !iszero(affinity)
                        bath_ideal_entropy += _open_hall_heat_term(inward * affinity)
                        bath_represented_entropy += _open_hall_heat_term(transfer * affinity)
                        if _open_hall_finite_bath(bath.faces[side])
                            haskey(face, :reciprocal) ||
                                throw(ArgumentError("finite bath lacks a stage temperature"))
                            # The gas receives the rounded work. The bath
                            # loses the ideal power used by its evolution.
                            bath_represented_entropy +=
                                _open_hall_heat_term((transfer - inward) * face.reciprocal)
                        end
                    end
                    bath_inward =
                        Base.setindex(bath_inward, bath_inward[side] + max(inward, 0), side)
                    bath_outward =
                        Base.setindex(bath_outward, bath_outward[side] + max(-inward, 0), side)
                    bath_represented =
                        Base.setindex(bath_represented, bath_represented[side] + transfer, side)
                    represented = combined
                end
            end
        end
        if thermostat !== nothing
            source_rate = _open_hall_thermostat_source(thermostat, I, density[I], pressure[I])
            if !iszero(source_rate)
                combined = _from_exact(T, rate + source_rate)
                isfinite(combined) || throw(_OpenHallRetry(:thermostat_rate_range, I))
                scale = volume / gamma_minus_one
                ideal = scale * source_rate
                thermostat_heat += max(ideal, 0)
                thermostat_cool += max(-ideal, 0)
                thermostat_represented += scale * (Q(combined) - Q(represented))
                represented = combined
            end
        end
        out[I] = represented
        _open_hall_add_pressure!(sums, on_face, row..., represented)
    end
    pressure_work, power = _open_hall_pressure_totals(sums, area, gamma_minus_one, op.sbp.H)
    receipt =
        conduction === nothing ? nothing :
        _OpenHallConductionLedger(conductive_power, ideal_entropy, represented_entropy)
    bath_receipt =
        bath === nothing ? nothing :
        _OpenHallBathLedger(
            bath_inward,
            bath_outward,
            bath_represented,
            bath_ideal_entropy,
            bath_represented_entropy,
        )
    return (
        power = power,
        work = pressure_work,
        faces = faces,
        conduction = receipt,
        bath = bath_receipt,
        thermostat = thermostat === nothing ? nothing :
                     _OpenHallThermostatLedger(
            thermostat_heat,
            thermostat_cool,
            thermostat_represented,
        ),
    )
end

_open_hall_pressure_affine!(::Nothing, args...) = nothing
function _open_hall_pressure_affine!(out::Array{T}, input, h, divisor, rates, weights) where {T}
    affine = _RK4Affine(h, divisor)
    for I in CartesianIndices(out)
        values = map(k -> k[I], rates)
        value = _rk4_affine_exact(affine, input[I], values, weights)
        isfinite(value) && value > zero(T) || throw(_OpenHallRetry(:pressure_positivity, I))
        out[I] = value
    end
    return nothing
end

function _open_hall_thermal_integral(st, input, output, powers, coefficients, bath, thermostat)
    input === nothing && return nothing
    delta = _open_hall_electron_internal(st, output) - _open_hall_electron_internal(st, input)
    work = sum(coefficients[i] * powers[i].work for i = 1:4)
    power = sum(coefficients[i] * powers[i].power for i = 1:4)
    faces = ntuple(side -> sum(coefficients[i] * powers[i].faces[side] for i = 1:4), 2)
    spatial_defect = power - work + sum(faces) + _open_hall_external_heat_outward(bath, thermostat)
    ledger = _OpenHallThermalLedger(delta, work, faces, spatial_defect, delta - power)
    _open_hall_thermal_ledger_valid(ledger, bath, thermostat)
    return ledger
end

function _open_hall_sat_parameters(::Type{T}, targets, speeds) where {T}
    targets isa NTuple{2,NTuple{2,T}} &&
        speeds isa NTuple{2,T} &&
        all(isfinite, (targets[1]..., targets[2]..., speeds...)) &&
        all(>=(zero(T)), speeds) || throw(
        ArgumentError(
            "open Hall tangent targets/speeds must be finite at grid precision; speeds nonnegative",
        ),
    )
    return targets, speeds
end

@inline function _open_hall_sat_row(B::T, target::T, speed::T, H::T) where {T}
    Q = _exact_rational
    ideal = -Q(speed) * (Q(B) - Q(target)) / Q(H)
    return ideal, _from_exact(T, ideal)
end

@inline function _open_hall_sat_assemble(raw::T, sat::T) where {T}
    return _from_exact(T, _exact_rational(raw) + _exact_rational(sat))
end

function _open_hall_rate!(
    st::OpenHallHybrid{D,T},
    out,
    B,
    n,
    ui,
    pressure,
    pressure_rate,
    source_time,
    bath_energy,
    donor_gradient = nothing,
) where {D,T}
    w, op = st.work, st.op
    w.rhs_evaluations += 1
    planar_pressure = _open_hall_planar_donor(st) !== nothing
    inertia = _open_hall_inertia(st)
    raw = if inertia === nothing
        result = mixed_hall_rhs!(
            w.combined,
            B,
            n,
            ui,
            st.model,
            op,
            w.hall;
            pressure,
            planar_pressure,
            donor_gradient,
        )
        result.budget
    else
        _open_hall_inertial_raw_rate!(st, inertia, B, n, ui)
    end
    thermal =
        _open_hall_pressure_rate!(st, pressure_rate, pressure, n, ui, B, source_time, bath_energy)
    sat, assembled = if inertia === nothing
        for a in w.sat
            fill!(a, zero(T))
        end
        for side = 1:2, I in CartesianIndices(Base.tail(op.n)), c = 2:3
            ix = side == 1 ? 1 : op.n[1]
            index = CartesianIndex((ix, Tuple(I)...))
            _, value = _open_hall_sat_row(
                B[c][index],
                st.targets[side][c-1],
                st.sat_speeds[side],
                op.sbp.H[ix],
            )
            w.sat[c][index] = value
        end
        foreach(a -> _mixed_finite(a, "open Hall materialized SAT"), w.sat)
        for c = 1:3, I in CartesianIndices(w.raw[c])
            w.raw[c][I] = _open_hall_sat_assemble(w.combined[c][I], w.sat[c][I])
        end
        foreach(a -> _mixed_finite(a, "open Hall materialized combined rate"), w.raw)
        _open_hall_power(B, w.sat, op), _open_hall_power(B, w.raw, op)
    else
        # The axial induction branch admits zero SAT and checks that projection
        # preserves the Faraday rows, so all three stage powers agree.
        foreach(copyto!, w.raw, w.combined)
        zero(_OpenHallQ), raw.magnetic_power
    end
    _open_hall_project_rate!(st, out, w.raw, B)
    projected = inertia === nothing ? _open_hall_power(B, out, op) : assembled
    return (
        raw = raw.magnetic_power,
        current = raw.current_work,
        poynting = raw.outward_poynting,
        identity = raw.identity_residual,
        sat = sat,
        assembly = assembled - raw.magnetic_power - sat,
        projection = projected - assembled,
        total = projected,
        thermal = thermal,
        inertia = get(raw, :inertia, nothing),
    )
end

function _open_hall_affine!(out, initial, h, divisor, rates, weights)
    affine = _RK4Affine(h, divisor)
    for c = 1:3, I in CartesianIndices(out[c])
        values = map(k -> k[c][I], rates)
        value = _rk4_affine_exact(affine, initial[c][I], values, weights)
        isfinite(value) || throw(_OpenHallRetry(:affine_range, (component = c, index = I)))
        out[c][I] = value
    end
    return nothing
end

function _open_hall_advance_bath(energies, ledger, scale)
    energies === nothing && return nothing
    return ntuple(Val(2)) do side
        initial = energies[side]
        initial === nothing && return nothing
        updated = initial + scale * _open_hall_bath_face_work(ledger, side)
        isfinite(updated) && updated > 0 ||
            throw(_OpenHallRetry(:bath_energy, (side = side, energy = updated)))
        updated
    end
end

function _open_hall_rk4!(
    st,
    out,
    input,
    h,
    n,
    ui,
    pressure_out,
    pressure_in,
    source_start,
    bath_opening,
    donor_geometry = nothing,
)
    w, op, thermal = st.work, st.op, st.thermal
    planar = donor_geometry !== nothing
    donor =
        planar ? _open_hall_planar_pressure_step(st, pressure_in, h, donor_geometry, bath_opening) :
        nothing
    # The planar bath is advanced with the donor pressure. The magnetic
    # stages do not take a second reservoir step.
    planar && (bath_opening = nothing)
    k = w.rates
    evolve_rk4 = thermal !== nothing && !planar
    rates = evolve_rk4 ? thermal.rates : (nothing, nothing, nothing, nothing)
    pstage = evolve_rk4 ? thermal.stage : nothing
    # On singleton transverse axes E_pressure has only an x component.
    # Its curl and Ampère work are exactly zero, so the magnetic RK stages
    # can use the opening pressure while the donor step evolves the gas.
    stage_pressure = planar ? pressure_in : pstage
    duration = _exact_rational(h)
    half_duration = source_start === nothing && bath_opening === nothing ? nothing : duration / 2
    midpoint = source_start === nothing ? nothing : source_start + half_duration
    finish = source_start === nothing ? nothing : source_start + duration
    p1 = _open_hall_rate!(st, k[1], input, n, ui, pressure_in, rates[1], source_start, bath_opening)
    stage_energy = zero(_OpenHallQ)
    _open_hall_affine!(w.raw, input, h, 2, (k[1],), (1,))
    _open_hall_pressure_affine!(pstage, pressure_in, h, 2, (rates[1],), (1,))
    stage_energy += _open_hall_stage_projection!(st, w.stage, w.raw)
    bath_second =
        bath_opening === nothing ? nothing :
        _open_hall_advance_bath(bath_opening, p1.thermal.bath, half_duration)
    p2 = _open_hall_rate!(st, k[2], w.stage, n, ui, stage_pressure, rates[2], midpoint, bath_second)
    _open_hall_affine!(w.raw, input, h, 2, (k[2],), (1,))
    _open_hall_pressure_affine!(pstage, pressure_in, h, 2, (rates[2],), (1,))
    stage_energy += _open_hall_stage_projection!(st, w.stage, w.raw)
    bath_third =
        bath_opening === nothing ? nothing :
        _open_hall_advance_bath(bath_opening, p2.thermal.bath, half_duration)
    p3 = _open_hall_rate!(st, k[3], w.stage, n, ui, stage_pressure, rates[3], midpoint, bath_third)
    _open_hall_affine!(w.raw, input, h, 1, (k[3],), (1,))
    _open_hall_pressure_affine!(pstage, pressure_in, h, 1, (rates[3],), (1,))
    stage_energy += _open_hall_stage_projection!(st, w.stage, w.raw)
    bath_fourth =
        bath_opening === nothing ? nothing :
        _open_hall_advance_bath(bath_opening, p3.thermal.bath, duration)
    p4 = _open_hall_rate!(st, k[4], w.stage, n, ui, stage_pressure, rates[4], finish, bath_fourth)
    _open_hall_affine!(w.raw, input, h, 6, k, (1, 2, 2, 1))
    if planar
        copyto!(pressure_out, donor.pressure)
    else
        _open_hall_pressure_affine!(pressure_out, pressure_in, h, 6, rates, (1, 2, 2, 1))
    end
    raw_final = _open_hall_weighted_field_energy(st, w.raw)
    initial = _open_hall_weighted_field_energy(st, input)
    _open_hall_project_field!(st, out, w.raw)
    final = _open_hall_inertia(st) === nothing ? _open_hall_magnetic(out, op) : raw_final
    coefficients = (duration / 6, duration / 3, duration / 3, duration / 6)
    powers = (p1, p2, p3, p4)
    integral(name) = sum(coefficients[i] * getproperty(powers[i], name) for i = 1:4)
    ledger = _OpenHallFieldLedger(
        final - initial,
        integral(:raw),
        integral(:current),
        integral(:poynting),
        integral(:identity),
        integral(:sat),
        integral(:assembly),
        integral(:projection),
        raw_final - initial - integral(:total),
        final - raw_final,
        stage_energy,
    )
    _open_hall_field_ledger_valid(ledger)
    if planar
        donor === nothing && throw(ArgumentError("open Hall planar step lacks a pressure result"))
        return (
            field = ledger,
            thermal = donor.ledger,
            conduction = get(donor, :conduction, nothing),
            bath = get(donor, :bath, nothing),
            bath_energy = get(donor, :bath_energy, nothing),
            thermostat = nothing,
        )
    end
    thermal_powers = map(p -> p.thermal, powers)
    bath =
        pressure_in === nothing ? nothing :
        _open_hall_bath_integral(map(p -> p.bath, thermal_powers), coefficients)
    bath_energy = _open_hall_advance_bath(bath_opening, bath, 1)
    thermostat =
        pressure_in === nothing ? nothing :
        _open_hall_thermostat_integral(map(p -> p.thermostat, thermal_powers), coefficients)
    heat = _open_hall_thermal_integral(
        st,
        pressure_in,
        pressure_out,
        thermal_powers,
        coefficients,
        bath,
        thermostat,
    )
    conduction =
        pressure_in === nothing ? nothing :
        _open_hall_conduction_integral(map(p -> p.conduction, thermal_powers), coefficients)
    inertia = _open_hall_inertia_quadrature(powers, coefficients)
    return (; field = ledger, thermal = heat, conduction, bath, bath_energy, thermostat, inertia)
end

function _open_hall_bath_pressure_scales(st, bath, energies, opening_density = st.fields.n)
    energies === nothing && return nothing
    Q = _exact_rational
    # n_max E_b/C has pressure units, so the existing pressure tolerances apply.
    return ntuple(Val(2)) do side
        energies[side] === nothing && return nothing
        ix = side == 1 ? 1 : st.op.n[1]
        density = maximum(selectdim(opening_density, 1, ix))
        Q(density) / Q(bath.faces[side].heat_capacity)
    end
end

function _open_hall_bath_discrepancy(thermal, scales, opening, coarse, fine)
    scales === nothing && return nothing
    atol, rtol = _exact_rational(thermal.atol), _exact_rational(thermal.rtol)
    for side = 1:2
        scale = scales[side]
        scale === nothing && continue
        error = scale * abs(coarse[side] - fine[side])
        tolerance = atol + rtol * scale * max(opening[side], fine[side])
        error <= tolerance || return (bath_face = side, bath_error = error, tolerance = tolerance)
    end
    return nothing
end

function _open_hall_pressure_gate(thermal, opening, coarse, fine)
    Q = _exact_rational
    discrepancy = _exact_max_difference(coarse, fine)
    scale = Q(max(maximum(opening), maximum(fine)))
    return discrepancy, Q(thermal.atol) + Q(thermal.rtol) * scale
end

_open_hall_planar_needs_density(st) =
    _open_hall_conduction(st) !== nothing || _open_hall_electron_bath(st) !== nothing

function _open_hall_planar_geometry(st, velocity, density)
    transport = _open_hall_pressure_transport_geometry(st.op, velocity)
    if !_open_hall_planar_needs_density(st)
        return (transport = transport, diffusion = nothing, bath = nothing, saturation = nothing)
    end
    Q = _exact_rational
    area = prod(Q, Base.tail(st.op.dx))
    gamma_minus_one = Q(st.model.closure.γ) - 1
    # Multiply Uᵢ by this inverse capacity to recover Θᵢ without
    # dividing by pressure or temperature, including at a cold node.
    inverse_capacity = map((V, n) -> gamma_minus_one / (V * Q(n)), transport.volume, density)
    conduction = _open_hall_conduction(st)
    diffusion = if conduction === nothing
        nothing
    else
        interior_conductance = Q(conduction.coefficient) * area / Q(st.op.dx[1])
        map(c -> interior_conductance * c, inverse_capacity)
    end
    bath = _open_hall_electron_bath(st)
    bath_faces = if bath === nothing
        nothing
    else
        ntuple(Val(2)) do side
            face = bath.faces[side]
            face === nothing && return nothing
            node = side == 1 ? 1 : st.op.n[1]
            conductance = Q(face.coefficient) * area
            return (
                node = node,
                plasma_loss = conductance * inverse_capacity[node],
                reservoir_loss = conductance / Q(face.heat_capacity),
            )
        end
    end
    cap = _open_hall_donor_saturation(conduction)
    saturation = if cap === nothing
        nothing
    else
        limit = _open_hall_heat_limit(cap)
        # Integrate the flux over the SBP face here and over each leg in
        # the pressure step. Pressure and temperature use that leg's U.
        (
            alpha = area * limit.alpha,
            inverse_mass = limit.inverse_mass,
            pressure_per_energy = map(V -> gamma_minus_one / V, transport.volume),
            temperature_per_energy = inverse_capacity,
        )
    end
    return (
        transport = transport,
        diffusion = diffusion,
        bath = bath_faces,
        saturation = saturation,
    )
end

function _open_hall_planar_pressure_step(st, pressure, h, geometry, bath_opening, entropy = nothing)
    gamma = st.model.closure.γ
    gamma_minus_one = _exact_rational(gamma) - 1
    inflow = map(p -> _exact_rational(p) / gamma_minus_one, st.thermal.faces)
    return _open_hall_pressure_transport_step(
        st.op,
        pressure,
        h,
        gamma,
        inflow,
        geometry.transport,
        geometry.diffusion,
        geometry.bath,
        bath_opening,
        geometry.saturation,
        entropy,
    )
end

function _open_hall_validate_planar_witness(st::OpenHallHybrid{D,T}, witness, step) where {D,T}
    planar = _open_hall_planar_donor(st) !== nothing
    planar &&
        !(step isa Int && step >= 0) &&
        throw(ArgumentError("open Hall donor pressure witness requires a nonnegative Int step"))
    if !planar || iszero(step)
        witness === nothing || throw(
            ArgumentError("open Hall inactive donor pressure phase carries an opening witness"),
        )
        return nothing
    end
    needs_density = _open_hall_planar_needs_density(st)
    required = needs_density ? _OpenHallDensityDonorWitness{D,T} : _OpenHallDonorWitness{D,T}
    witness isa required ||
        throw(ArgumentError("open Hall planar donor pressure needs its latest opening witness"))
    _mixed_array(witness.opening_pressure, st.op, "open Hall opening donor pressure"; finite = true)
    _mixed_array(
        witness.opening_velocity_x,
        st.op,
        "open Hall opening donor velocity";
        finite = true,
    )
    all(>=(zero(T)), witness.opening_pressure) ||
        throw(ArgumentError("open Hall donor witness pressure must be nonnegative"))
    if needs_density
        density = witness.opening_density
        _mixed_array(density, st.op, "open Hall opening donor density"; finite = true)
        floor = _open_hall_physics(st.model, T)
        all(>=(floor), density) ||
            throw(ArgumentError("open Hall donor witness requires positive density at its floor"))
    end
    _mixed_noalias(
        (_open_hall_planar_arrays(witness)..., st.fields.pe, st.fields.ui[1], st.fields.n),
        "open Hall donor pressure witness",
    )
    return nothing
end

function _open_hall_same_thermal_work(a::_OpenHallThermalLedger, b::_OpenHallThermalLedger)
    return all(name -> getfield(a, name) == getfield(b, name), fieldnames(_OpenHallThermalLedger))
end

function _open_hall_replay_planar_pressure(
    st,
    witness,
    closing,
    h,
    report,
    history,
    conduction_history,
    bath_history,
    entropy = nothing,
)
    witness === nothing && return nothing
    opening = witness.opening_pressure
    original_energy = _open_hall_electron_internal(st, opening)
    original_energy ==
    history.initial_energy + history.cumulative.delta_energy - history.last.delta_energy || throw(
        ArgumentError("open Hall donor witness energy differs from the preceding thermal state"),
    )
    velocity = witness.opening_velocity_x
    density = get(witness, :opening_density, nothing)
    geometry = _open_hall_planar_geometry(st, (velocity, velocity, velocity), density)
    conduction = _open_hall_conduction(st)
    heat = conduction === nothing ? nothing : _open_hall_empty_conduction(conduction, st.op)
    bath = _open_hall_electron_bath(st)
    bath_phase = bath === nothing ? nothing : _open_hall_donor_bath_opening(bath, bath_history)
    bath_energy = bath_phase === nothing ? nothing : bath_phase.opening
    bath_scales = _open_hall_bath_pressure_scales(st, bath, bath_energy, density)
    bath_ledger = bath === nothing ? nothing : _open_hall_empty_bath(bath)
    delta, half = _open_hall_pair_duration(h, report.level)
    accepted = opening
    ledger = _OpenHallThermalLedger()
    error = tolerance = zero(_OpenHallQ)
    for _ = 1:report.segments
        coarse, first, fine = try
            a = _open_hall_planar_pressure_step(st, accepted, delta, geometry, bath_energy)
            b = _open_hall_planar_pressure_step(st, accepted, half, geometry, bath_energy, entropy)
            c = _open_hall_planar_pressure_step(
                st,
                b.pressure,
                half,
                geometry,
                get(b, :bath_energy, nothing),
                entropy,
            )
            a, b, c
        catch err
            err isa _OpenHallRetry || rethrow()
            throw(ArgumentError("open Hall checkpoint donor replay rejected its pressure step"))
        end
        difference, limit =
            _open_hall_pressure_gate(st.thermal, accepted, coarse.pressure, fine.pressure)
        difference <= limit || throw(
            ArgumentError("open Hall checkpoint donor replay failed pressure discrepancy gate"),
        )
        if difference >= error
            error, tolerance = difference, limit
        end
        ledger = _open_hall_thermal_add(ledger, _open_hall_thermal_add(first.ledger, fine.ledger))
        if conduction !== nothing
            heat = _open_hall_conduction_add(
                heat,
                _open_hall_conduction_add(first.conduction, fine.conduction),
            )
        end
        if bath !== nothing
            discrepancy = _open_hall_bath_discrepancy(
                st.thermal,
                bath_scales,
                bath_energy,
                coarse.bath_energy,
                fine.bath_energy,
            )
            discrepancy === nothing || throw(
                ArgumentError("open Hall checkpoint donor replay failed bath discrepancy gate"),
            )
            bath_ledger =
                _open_hall_bath_add(bath_ledger, _open_hall_bath_add(first.bath, fine.bath))
            bath_energy = fine.bath_energy
        end
        accepted = fine.pressure
    end
    isequal(accepted, closing) &&
        (error, tolerance) == (history.error, history.tolerance) &&
        _open_hall_same_thermal_work(ledger, history.last) ||
        throw(ArgumentError("open Hall checkpoint pressure or work differs from its donor replay"))
    if conduction !== nothing
        expected = conduction_history.last
        heat isa _OpenHallPlanarHeatLedger ||
            throw(ArgumentError("open Hall planar replay needs directional heat receipts"))
        expected isa _OpenHallPlanarHeatLedger ||
            throw(ArgumentError("open Hall planar history lacks directional heat receipts"))
        heat.forward == expected.forward && heat.backward == expected.backward ||
            throw(ArgumentError("open Hall checkpoint face heat differs from its donor replay"))
    end
    if bath !== nothing
        expected = bath_history.last
        bath_ledger.inward == expected.inward &&
            bath_ledger.outward == expected.outward &&
            bath_energy == bath_phase.closing || throw(
            ArgumentError(
                "open Hall checkpoint reservoir energies or heat differ from donor replay",
            ),
        )
    end
    return nothing
end

function _open_hall_field_gate(st, base, coarse, fine)
    Q = _exact_rational
    discrepancy = maximum(c -> _exact_max_difference(coarse[c], fine[c]), 1:3)
    scale = max(Q(_mixed_vector_maxabs(base)), Q(_mixed_vector_maxabs(fine)))
    return discrepancy, Q(st.controls.field_atol) + Q(st.controls.field_rtol) * scale
end

function _open_hall_field_flow!(st, h)
    w, thermal = st.work, st.thermal
    multidim = _open_hall_multidim_donor(st)
    advance! = multidim === nothing ? _open_hall_rk4! : _open_hall_multidim_ssp!
    planar = _open_hall_planar_donor(st)
    donor_geometry = if multidim !== nothing
        _open_hall_multidim_thermal_geometry(st, multidim.graph, st.fields.n)
    elseif planar !== nothing
        _open_hall_planar_geometry(st, st.fields.ui, st.fields.n)
    else
        nothing
    end
    conduction = _open_hall_conduction(st)
    centered_conduction = planar === nothing && multidim === nothing ? conduction : nothing
    bath = _open_hall_electron_bath(st)
    centered_bath = planar === nothing && multidim === nothing ? bath : nothing
    source_clock = _open_hall_has_timed_heat(centered_bath) ? st.source_elapsed : nothing
    thermostat = _open_hall_thermostat(st)
    strict_heat_bound =
        thermostat !== nothing ||
        _open_hall_has_robin_heat(centered_bath) ||
        _open_hall_aligned_conduction(centered_conduction)
    heat_rowsum = _open_hall_heat_rowsum(st, centered_conduction, centered_bath)
    axial = _open_hall_inertia(st)
    bath_initial = _open_hall_finite_bath_energies(
        bath,
        _open_hall_bath_cumulative(_open_hall_bath_history(bath)),
    )
    bath_scales = _open_hall_bath_pressure_scales(st, bath, bath_initial)
    pressure =
        thermal === nothing ? (base = nothing, coarse = nothing, half = nothing, fine = nothing) :
        thermal
    w.rhs_evaluations = w.field_projections = w.rate_projections = 0
    w.worst_constraint = w.worst_equation = w.worst_work = zero(_OpenHallQ)
    detail = nothing
    for level = 0:st.controls.max_levels
        delta, half = try
            _open_hall_pair_duration(h, level)
        catch err
            err isa ArgumentError || rethrow()
            throw(OpenHallControllerError(level, :duration, err))
        end
        # Classical RK4 is contractive on the negative real interval [-2,0].
        # Check the coarse proposal as well as both accepted half segments.
        if axial !== nothing &&
           !iszero(axial.resistivity) &&
           _exact_rational(delta) * axial.diffusion_bound > 2
            detail = (induction_interval = delta, ohmic_rate_bound = axial.diffusion_bound)
            continue
        elseif strict_heat_bound && _exact_rational(delta) * heat_rowsum >= 1
            detail = (conduction_interval = delta, heat_rowsum = heat_rowsum)
            continue
        elseif centered_conduction !== nothing && _exact_rational(delta) * heat_rowsum > 1
            detail = (conduction_interval = delta, diffusion_rowsum = heat_rowsum)
            continue
        end
        for c = 1:3
            copyto!(w.base[c], st.fields.B[c])
        end
        thermal === nothing || copyto!(pressure.base, st.fields.pe)
        ledger = _OpenHallFieldLedger()
        heat = thermal === nothing ? nothing : _OpenHallThermalLedger()
        donor_work = multidim === nothing ? nothing : _open_hall_donor_work_zero()
        inertia_work = axial === nothing ? nothing : _open_hall_inertia_zero_work(st)
        conduction_receipt =
            conduction === nothing ? nothing : _open_hall_empty_conduction(conduction, st.op)
        bath_receipt = bath === nothing ? nothing : _open_hall_empty_bath(bath)
        thermostat_receipt = thermostat === nothing ? nothing : _OpenHallThermostatLedger()
        bath_opening = bath_initial
        error = tolerance = pressure_error = pressure_tolerance = zero(_OpenHallQ)
        accepted = true
        for segment = 1:(Int(1)<<level)
            source_start =
                source_clock === nothing ? nothing :
                source_clock + (segment - 1) * _exact_rational(delta)
            next_half = source_start === nothing ? nothing : source_start + _exact_rational(half)
            trial = try
                n, ui = st.fields.n, st.fields.ui
                coarse = advance!(
                    st,
                    w.coarse,
                    w.base,
                    delta,
                    n,
                    ui,
                    pressure.coarse,
                    pressure.base,
                    source_start,
                    bath_opening,
                    donor_geometry,
                )
                first = advance!(
                    st,
                    w.half,
                    w.base,
                    half,
                    n,
                    ui,
                    pressure.half,
                    pressure.base,
                    source_start,
                    bath_opening,
                    donor_geometry,
                )
                second = advance!(
                    st,
                    w.fine,
                    w.half,
                    half,
                    n,
                    ui,
                    pressure.fine,
                    pressure.half,
                    next_half,
                    first.bath_energy,
                    donor_geometry,
                )
                (
                    field = _open_hall_field_add(first.field, second.field),
                    thermal = _open_hall_thermal_add(first.thermal, second.thermal),
                    pressure_work = _open_hall_donor_work_add(
                        get(first, :pressure_work, nothing),
                        get(second, :pressure_work, nothing),
                    ),
                    inertia = _open_hall_inertia_add(
                        get(first, :inertia, nothing),
                        get(second, :inertia, nothing),
                    ),
                    conduction = _open_hall_conduction_add(first.conduction, second.conduction),
                    bath = _open_hall_bath_add(first.bath, second.bath),
                    thermostat = _open_hall_thermostat_add(first.thermostat, second.thermostat),
                    coarse_bath_energy = coarse.bath_energy,
                    bath_energy = second.bath_energy,
                )
            catch err
                err isa _OpenHallRetry || rethrow()
                detail = err
                accepted = false
                break
            end
            difference, threshold = _open_hall_field_gate(st, w.base, w.coarse, w.fine)
            if difference >= error
                error, tolerance = difference, threshold
            end
            if difference > threshold
                detail = (segment = segment, error = difference, tolerance = threshold)
                accepted = false
                break
            end
            bath_error = _open_hall_bath_discrepancy(
                thermal,
                bath_scales,
                bath_opening,
                trial.coarse_bath_energy,
                trial.bath_energy,
            )
            if bath_error !== nothing
                detail = merge((segment = segment,), bath_error)
                accepted = false
                break
            end
            if thermal !== nothing
                discrepancy, limit =
                    _open_hall_pressure_gate(thermal, pressure.base, pressure.coarse, pressure.fine)
                if discrepancy >= pressure_error
                    pressure_error, pressure_tolerance = discrepancy, limit
                end
                if discrepancy > limit
                    detail = (segment = segment, pressure_error = discrepancy, tolerance = limit)
                    accepted = false
                    break
                end
                heat = _open_hall_thermal_add(heat, trial.thermal)
                copyto!(pressure.base, pressure.fine)
            end
            ledger = _open_hall_field_add(ledger, trial.field)
            donor_work = _open_hall_donor_work_add(donor_work, trial.pressure_work)
            inertia_work = _open_hall_inertia_add(inertia_work, trial.inertia)
            conduction_receipt = _open_hall_conduction_add(conduction_receipt, trial.conduction)
            bath_receipt = _open_hall_bath_add(bath_receipt, trial.bath)
            thermostat_receipt = _open_hall_thermostat_add(thermostat_receipt, trial.thermostat)
            bath_opening = trial.bath_energy
            for c = 1:3
                copyto!(w.base[c], w.fine[c])
            end
        end
        accepted && return (
            B = w.base,
            ledger = ledger,
            level = level,
            error = error,
            tolerance = tolerance,
            pressure = pressure.base,
            thermal = heat,
            pressure_work = donor_work,
            inertia = inertia_work,
            pressure_error = pressure_error,
            pressure_tolerance = pressure_tolerance,
            conduction = conduction_receipt,
            bath = bath_receipt,
            bath_energy = bath_opening,
            thermostat = thermostat_receipt,
        )
    end
    throw(OpenHallControllerError(st.controls.max_levels, :trial_limit, detail))
end

function _open_hall_candidate_storage(st, prepared)
    arrays = _open_hall_particle_arrays(prepared)
    owned = _open_hall_owned_arrays(st)
    for i in eachindex(arrays)
        for j = 1:(i-1)
            _particle_arrays_mightalias(arrays[i], arrays[j]) &&
                throw(ArgumentError("open Hall candidate particle leaves must be independent"))
        end
        for live in owned
            _particle_arrays_mightalias(arrays[i], live) && throw(
                ArgumentError(
                    "open Hall candidate particles must be detached from live/private storage",
                ),
            )
        end
    end
    return nothing
end

"Initialize one synchronous open Hall boundary without drawing or priming particles."
function init!(st::OpenHallHybrid{D,T}, species = st.owners) where {D,T}
    _acquire_open_hall!(st)
    try
        _open_hall_binding(st, species; values = true, counts = false)
        !st.initialized[] ||
            throw(ArgumentError("open Hall init! is one-time; construct a fresh model to reset"))
        _open_hall_phase_values(st, false, st.time[], st.step[], st.last_dt[], st.last_report)
        st.step[] == 0 ||
            throw(ArgumentError("open Hall initialization requires its unadvanced clock"))
        _validate_collisional_rng(st.rng)
        for a in st.fields.B
            _mixed_finite(a, "open Hall seed B")
        end
        _open_hall_direct_state(st, st.fields.B)
        endpoint = st.work.endpoint
        for c = 1:3
            copyto!(endpoint.B[c], st.fields.B[c])
        end
        _open_hall_moments!(st, endpoint, species)
        st.thermal === nothing || copyto!(endpoint.pe, st.fields.pe)
        _open_hall_complete_fields!(st, endpoint)
        _open_hall_fields(st, endpoint)
        prepared, counts = _open_hall_replacements(st, species)
        _open_hall_reserve!(st, prepared)
        _open_hall_candidate_storage(st, prepared)
        initial = [_open_hall_particle_totals((ps,)) for ps in prepared]
        indices = UInt64[
            maximum(id -> id & _PARTICLE_ID_MAX_INDEX, ps.id; init = UInt64(0)) + UInt64(1) for
            ps in prepared
        ]
        ns = length(prepared)
        source = (
            alpha = zeros(_OpenHallQ, 2ns),
            next_index = copy(indices),
            initial_next_index = indices,
            initial_totals = initial,
            births = [_OpenHallExchange() for _ = 1:2ns],
            exits = [_OpenHallExchange() for _ = 1:2ns],
            last_births = [_OpenHallExchange() for _ = 1:2ns],
            last_exits = [_OpenHallExchange() for _ = 1:2ns],
            source_elapsed = zero(_OpenHallQ),
            cumulative = _OpenHallCumulative(),
        )
        if st.ion_boundary !== nothing
            total = foldl(_open_hall_exchange_add, initial; init = _OpenHallExchange())
            wall = _open_hall_ion_wall_history_type(st.ion_boundary)(
                _open_hall_empty_ion_wall(st.ion_boundary, 2ns),
                _open_hall_empty_ion_wall(st.ion_boundary, 2ns),
                total.momentum,
            )
            source = merge(source, (ion_wall = wall,))
        end
        _open_hall_source_values(st, source, prepared, 0)
        bath = _open_hall_electron_bath(st)
        bath_history = if bath === nothing
            nothing
        else
            empty = _open_hall_empty_bath(bath)
            _open_hall_bath_history(empty, empty)
        end
        _open_hall_validate_bath_history(bath, bath_history, 0)
        thermostat = _open_hall_thermostat(st)
        empty_thermostat = _OpenHallThermostatLedger()
        thermostat_history =
            thermostat === nothing ? nothing :
            _OpenHallThermostatHistory(empty_thermostat, empty_thermostat)
        _open_hall_validate_thermostat_history(thermostat, thermostat_history, 0)
        history = nothing
        if st.thermal !== nothing
            energy = _open_hall_electron_internal(st, endpoint.pe)
            history = _OpenHallThermalHistory(
                energy,
                _OpenHallThermalLedger(),
                _OpenHallThermalLedger(),
                zero(_OpenHallQ),
                zero(_OpenHallQ),
            )
            _open_hall_validate_thermal_history(
                st,
                history,
                endpoint.pe,
                0,
                nothing,
                source.cumulative,
                bath_history,
                thermostat_history,
            )
        end
        conduction = _open_hall_conduction(st)
        conduction_history = nothing
        if conduction !== nothing
            conduction_history = _open_hall_conduction_history(
                _open_hall_empty_conduction(conduction, st.op),
                _open_hall_empty_conduction(conduction, st.op),
            )
            _open_hall_validate_conduction_history(conduction, conduction_history, 0, st.op)
        end
        _open_hall_phase_values(st, true, zero(T), 0, zero(T), nothing)
        return _open_hall_commit!(
            st,
            prepared,
            counts,
            endpoint,
            source,
            st.rng,
            true,
            zero(T),
            0,
            zero(T),
            nothing,
            history,
            conduction_history,
            bath_history,
            thermostat_history,
        )
    finally
        st.busy = false
    end
end

"""
    step!(model::OpenHallHybrid, species, dt)

Advance the complete synchronous first-order Lie map: frozen-moment projected
Hall field -> original-factor Boris velocities -> full-time ballistic exits and
bounded reservoir births -> strict endpoint moments/Ohm. Only a completely
prepared finite boundary publishes; source/RNG/counters roll back by staging.
True zero validates read-only state and performs no transforms or source draws.
"""
function step!(st::OpenHallHybrid{D,T}, species::AbstractVector, dt::Real) where {D,T}
    _acquire_open_hall!(st)
    try
        _open_hall_boundary(st, species; differentiated = false)
        isfinite(dt) && dt >= zero(dt) ||
            throw(ArgumentError("open Hall dt must be originally finite and nonnegative"))
        h = _validated_nonnegative_dt(T, dt; name = "open Hall step!")
        _particle_stored_zero(dt) ||
            !_particle_stored_zero(h) ||
            throw(ArgumentError("open Hall nonzero original dt disappears at grid precision"))
        _particle_stored_zero(h) && return st
        next_time, next_step = _validated_step_clock(st.time[], st.step[], h)
        next_time > st.time[] ||
            throw(ArgumentError("open Hall clock must strictly advance at grid precision"))
        _open_hall_pair_duration(h, 0)
        plan = _open_hall_birth_plan(st, h)
        _open_hall_reserve!(st, species)
        _open_hall_direct_state(st, st.fields.B)
        field = _open_hall_field_flow!(st, h)
        planar_witness = if _open_hall_multidim_donor(st) !== nothing
            (
                opening_pressure = copy(st.fields.pe),
                opening_density = copy(st.fields.n),
                opening_velocity = map(copy, st.fields.ui),
                opening_magnetic = map(copy, st.fields.B),
                pressure_work = field.pressure_work,
            )
        elseif _open_hall_planar_donor(st) !== nothing
            opening = (
                opening_pressure = copy(st.fields.pe),
                opening_velocity_x = copy(st.fields.ui[1]),
            )
            _open_hall_planar_needs_density(st) ?
            merge(opening, (opening_density = copy(st.fields.n),)) : opening
        else
            nothing
        end
        _open_hall_validate_donor_witness(st, planar_witness, next_step)
        inertia_witness = if field.inertia === nothing
            nothing
        else
            axial_witness = (
                opening_magnetic = map(copy, st.fields.B),
                opening_density = copy(st.fields.n),
                opening_velocity = map(copy, st.fields.ui),
                work = field.inertia,
            )
            if haskey(field.inertia, :joule)
                previous_joule = _open_hall_total_joule(_open_hall_inertia_witness(st))
                merge(axial_witness, (cumulative_joule = previous_joule + field.inertia.joule,))
            else
                axial_witness
            end
        end
        _open_hall_validate_inertia_witness(st, inertia_witness, next_step)
        force, endpoint = st.work.force, st.work.endpoint
        _copy_hybrid_fields!(force, st.fields)
        for c = 1:3
            copyto!(force.B[c], field.B[c])
        end
        field.pressure === nothing || copyto!(force.pe, field.pressure)
        _open_hall_complete_fields!(st, force; ion_force = true)
        _open_hall_fields(st, force)
        transport = _open_hall_transport!(st, h, plan)
        _open_hall_candidate_storage(st, transport.particles)
        for c = 1:3
            copyto!(endpoint.B[c], field.B[c])
        end
        _open_hall_moments!(st, endpoint, transport.particles)
        field.pressure === nothing || copyto!(endpoint.pe, field.pressure)
        _open_hall_complete_fields!(st, endpoint)
        _open_hall_fields(st, endpoint)
        _open_hall_direct_state(st, endpoint.B)
        energy_before = _open_hall_energy_interval(st, st.fields, species)
        energy_after = _open_hall_energy_interval(st, endpoint, transport.particles)
        energy_change = if field.thermal === nothing
            _open_hall_energy_change_interval(st, st.fields, endpoint, species, transport.particles)
        else
            delta = energy_after[1] - energy_before[1]
            (delta, delta)
        end
        enthalpy = if field.thermal === nothing
            _open_hall_enthalpy_interval(st, st.fields, endpoint, h)
        else
            flux = sum(field.thermal.outward_enthalpy)
            (flux, flux)
        end
        outward_heat =
            _open_hall_external_heat_outward(field.bath, field.thermostat) +
            _open_hall_joule(inertia_witness)
        residual = ntuple(
            i ->
                energy_change[i] - transport.event_energy +
                field.ledger.outward_poynting +
                enthalpy[i] +
                outward_heat,
            2,
        )
        report = OpenHallStepReport(
            next_step,
            next_time,
            h,
            field.level,
            Int(1) << field.level,
            st.work.rhs_evaluations,
            st.work.field_projections,
            st.work.rate_projections,
            transport.draws,
            transport.births,
            transport.exits,
            field.error,
            field.tolerance,
            st.work.worst_constraint,
            st.work.worst_equation,
            st.work.worst_work,
            field.ledger,
            transport.kick_energy,
            transport.kick_work,
            transport.kick_momentum,
            transport.event_energy,
            energy_before,
            energy_after,
            energy_change,
            enthalpy,
            residual,
            _open_hall_grid_charge(st, st.fields),
            _open_hall_grid_charge(st, endpoint),
            transport.old_totals.charge,
            transport.new_totals.charge,
            _exact_rational(next_time) - _exact_rational(st.time[]) - _exact_rational(h),
        )
        old = st.cumulative
        cumulative = _OpenHallCumulative(
            old.duration + _exact_rational(h),
            _open_hall_field_add(old.field, field.ledger),
            old.kick_energy + transport.kick_energy,
            old.kick_work + transport.kick_work,
            ntuple(c -> old.kick_momentum[c] + transport.kick_momentum[c], 3),
            old.event_energy + transport.event_energy,
            ntuple(i -> old.electron_enthalpy[i] + enthalpy[i], 2),
            ntuple(i -> old.energy_residual[i] + residual[i], 2),
        )
        source = (
            alpha = plan.alpha,
            next_index = plan.next_index,
            initial_next_index = copy(st.initial_next_index),
            initial_totals = copy(st.initial_totals),
            births = [
                _open_hall_exchange_add(st.births[i], transport.born[i]) for
                i in eachindex(st.births)
            ],
            exits = [
                _open_hall_exchange_add(st.exits[i], transport.exited[i]) for
                i in eachindex(st.exits)
            ],
            last_births = transport.born,
            last_exits = transport.exited,
            source_elapsed = st.source_elapsed + _exact_rational(h),
            cumulative = cumulative,
        )
        if st.ion_boundary !== nothing
            previous = st.ion_wall_history
            receipt = transport.ion_wall
            previous !== nothing && typeof(receipt) === typeof(previous.cumulative) ||
                throw(ArgumentError("open Hall ion wall history and receipt must match"))
            wall = typeof(previous)(
                receipt,
                _open_hall_ion_wall_add(previous.cumulative, receipt),
                transport.old_totals.momentum,
            )
            source = merge(source, (ion_wall = wall,))
        end
        bath = _open_hall_electron_bath(st)
        bath_history = if bath === nothing
            nothing
        else
            previous = bath.history[]
            receipt = field.bath
            previous !== nothing && typeof(receipt) === typeof(previous.last) || throw(
                ArgumentError("open Hall electron bath requires its prior and staged receipts"),
            )
            _open_hall_bath_history(receipt, _open_hall_bath_add(previous.cumulative, receipt))
        end
        _open_hall_validate_bath_history(bath, bath_history, next_step)
        if bath_history !== nothing && _open_hall_multidim_donor(st) !== nothing
            energies = _open_hall_finite_bath_energies(bath, bath_history.cumulative)
            energies == field.bath_energy || throw(
                ArgumentError(
                    "open Hall accepted mixed donor bath endpoint differs from its history",
                ),
            )
        end
        thermostat = _open_hall_thermostat(st)
        thermostat_history = if thermostat === nothing
            nothing
        else
            previous = thermostat.history[]
            receipt = field.thermostat
            previous isa _OpenHallThermostatHistory && receipt isa _OpenHallThermostatLedger ||
                throw(ArgumentError("open Hall thermostat requires prior and staged receipts"))
            _OpenHallThermostatHistory(
                receipt,
                _open_hall_thermostat_add(previous.cumulative, receipt),
            )
        end
        _open_hall_validate_thermostat_history(thermostat, thermostat_history, next_step)
        if field.bath_energy !== nothing
            accepted = _open_hall_finite_bath_energies(bath, bath_history.cumulative)
            field.bath_energy == accepted ||
                throw(ArgumentError("open Hall accepted bath energy differs from the work ledger"))
        end
        _open_hall_validate_prescribed_heat(
            st,
            bath,
            bath_history,
            h,
            source.source_elapsed,
            report,
        )
        history = nothing
        if field.thermal !== nothing
            previous = st.thermal.history[]
            history = _OpenHallThermalHistory(
                previous.initial_energy,
                field.thermal,
                _open_hall_thermal_add(previous.cumulative, field.thermal),
                field.pressure_error,
                field.pressure_tolerance,
            )
            _open_hall_validate_thermal_history(
                st,
                history,
                endpoint.pe,
                next_step,
                report,
                cumulative,
                bath_history,
                thermostat_history,
            )
        end
        conduction_history = nothing
        if field.conduction !== nothing
            conduction = _open_hall_conduction(st)
            previous = _open_hall_conduction_history(conduction)
            conduction_history = _open_hall_conduction_history(
                field.conduction,
                _open_hall_conduction_add(previous.cumulative, field.conduction),
            )
            _open_hall_validate_conduction_history(conduction, conduction_history, next_step, st.op)
        end
        _open_hall_source_values(st, source, transport.particles, next_step; report)
        _open_hall_phase_values(st, true, next_time, next_step, h, report, outward_heat)
        return _open_hall_commit!(
            st,
            transport.particles,
            transport.counts,
            endpoint,
            source,
            st.rng_candidate,
            true,
            next_time,
            next_step,
            h,
            report,
            history,
            conduction_history,
            bath_history,
            thermostat_history,
            planar_witness,
            inertia_witness,
        )
    finally
        st.busy = false
    end
end
step!(st::OpenHallHybrid, dt::Real) = step!(st, st.owners, dt)
