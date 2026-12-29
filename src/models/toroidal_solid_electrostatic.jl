include("toroidal_solid_electrostatic_orbits.jl")
include("toroidal_solid_specular.jl")
include("toroidal_solid_thermal.jl")

struct _TSEMotion{T}
    x::NTuple{3,Vector{T}}
    radial::Vector{T}
    axial::Vector{T}
end

struct _TSEPhase{T}
    motion::Vector{_TSEMotion{T}}
    potential::Vector{T}
    charge::Vector{_CompositeQ}
    field::NamedTuple
end

const _TSEStepReport = @NamedTuple{
    before::NTuple{2,_CompositeQ},
    after::NTuple{2,_CompositeQ},
    ideal_kick::_CompositeQ,
    kick_rounding::_CompositeQ,
    drift_rounding::_CompositeQ,
    field_change::_CompositeQ,
    wall_work::_CompositeQ,
}

const _TSEWallReport = @NamedTuple{
    contacts::Int,
    rounding::_CompositeQ,
    max_time_width::_CompositeQ,
    max_meridian_error::_CompositeQ,
    max_omitted_displacement::_CompositeQ,
    max_endpoint_snap::_CompositeQ,
}

const _TSESpecularStepReport = @NamedTuple{base::_TSEStepReport, specular::_TSEWallReport}

const _TSERestitutionFacet = @NamedTuple{
    contacts::Int,
    impulse::NTuple{2,_CompositeQ},
    ideal_heat::_CompositeQ,
    represented_heat::_CompositeQ,
}

const _TSERestitutionStepReport = @NamedTuple{
    base::_TSEStepReport,
    specular::_TSEWallReport,
    restitution::Vector{_TSERestitutionFacet},
}

const _TSETangentialFacet = @NamedTuple{
    contacts::Int,
    impulse::NTuple{3,_CompositeQ},
    angular_impulse::_CompositeQ,
    heat_components::NTuple{3,_CompositeQ},
    represented_heat::_CompositeQ,
}

const _TSETangentialStepReport = @NamedTuple{
    base::_TSEStepReport,
    specular::_TSEWallReport,
    restitution::Vector{_TSETangentialFacet},
}

const _TSEThermalStepReport{T} = @NamedTuple{
    base::_TSEStepReport,
    specular::_TSEWallReport,
    restitution::Vector{_TSETangentialFacet},
    duration::_CompositeQ,
    contacts::Vector{_TSEThermalContact{T}},
}

const _TSEAbsorbedMarker{T} = @NamedTuple{
    population::Int,
    slot::Int,
    id::UInt64,
    tag::UInt32,
    facet::Int,
    ordinal::Int,
    elapsed::_CompositeQ,
    time_width::_CompositeQ,
    meridian::NTuple{2,_CompositeQ},
    turn::T,
    velocity::NTuple{3,_CompositeQ},
    ell::_CompositeQ,
}

const _TSEAbsorptionFacet = @NamedTuple{
    count::Int,
    charge::_CompositeQ,
    absolute_charge::_CompositeQ,
    surface_charge::NTuple{2,_CompositeQ},
    mass::_CompositeQ,
    impulse::NTuple{3,_CompositeQ},
    angular_impulse::_CompositeQ,
    kinetic::_CompositeQ,
}

const _TSEAbsorptionStepReport{T} = @NamedTuple{
    base::_TSEStepReport,
    specular::_TSEWallReport,
    duration::_CompositeQ,
    absorbed::Vector{_TSEAbsorbedMarker{T}},
    facets::Vector{_TSEAbsorptionFacet},
    surface_charge::Vector{_CompositeQ},
    weak_charge_transport::Vector{_CompositeQ},
}

const _TSEThermoCollectorStepReport{T} = @NamedTuple{
    base::_TSEStepReport,
    specular::_TSEWallReport,
    duration::_CompositeQ,
    absorbed::Vector{_TSEAbsorbedMarker{T}},
    facets::Vector{_TSEAbsorptionFacet},
    surface_charge::Vector{_CompositeQ},
    weak_charge_transport::Vector{_CompositeQ},
    restitution::Vector{_TSETangentialFacet},
    thermal_contacts::Vector{_TSEThermoCollectorContact{T}},
    collection_rounding::_CompositeQ,
}

const _TSEProvenance = @NamedTuple{id::Vector{UInt64}, tag::Vector{UInt32}}

struct _TSEAbsorptionState
    slots::Vector{Vector{Int}}
    opening_slots::Union{Nothing,Vector{Vector{Int}}}
    opening_ell::Union{Nothing,Vector{Vector{_CompositeQ}}}
    seed_provenance::Vector{_TSEProvenance}
    facets::Vector{_TSEAbsorptionFacet}
    surface_charge::Vector{_CompositeQ}
    initial_angular_momentum::_CompositeQ

    function _TSEAbsorptionState(
        slots::Vector{Vector{Int}},
        opening_slots::Union{Nothing,Vector{Vector{Int}}},
        opening_ell::Union{Nothing,Vector{Vector{_CompositeQ}}},
        seed_provenance::Vector{_TSEProvenance},
        facets::Vector{_TSEAbsorptionFacet},
        surface_charge::Vector{_CompositeQ},
        initial_angular_momentum::_CompositeQ,
    )
        return new(
            slots,
            opening_slots,
            opening_ell,
            seed_provenance,
            facets,
            surface_charge,
            initial_angular_momentum,
        )
    end
end

const _TSEReflectionReport = Union{
    _TSESpecularStepReport,
    _TSERestitutionStepReport,
    _TSETangentialStepReport,
    _TSEThermalStepReport,
    _TSEAbsorptionStepReport,
    _TSEThermoCollectorStepReport,
}

struct _TSETangentialHistory
    opening_ell::Union{Nothing,Vector{Vector{_CompositeQ}}}
    initial_angular_momentum::_CompositeQ

    function _TSETangentialHistory(
        opening_ell::Union{Nothing,Vector{Vector{_CompositeQ}}},
        initial_angular_momentum::_CompositeQ,
    )
        return new(opening_ell, initial_angular_momentum)
    end
end

"""
    ToroidalSolidElectrostaticPIC(mesh, species;
        permittivity=1, rtol=sqrt(eps(T)), atol=0,
        particle_boundary=:reject, max_wall_contacts=4096, normal_restitution=1,
        poloidal_restitution=1, toroidal_restitution=1,
        wall_temperature=nothing, wall_seed=nothing, absorbing_facets=nothing)

Synchronous axisymmetric electrostatic PIC on a solid toroidal meridian.
Particles use regular `(R-R0,Z-Z0,toroidal_turn)` chart positions and
Cartesian velocity views. The mover carries exact specific axial angular
momentum through grounded Poisson solves and free flight. Use
`particle_boundary=:specular` for stationary meridian-facet reflections.
A finite `normal_restitution` in `(0,1]` contracts the reflected normal
velocity. The two tangential coefficients retain fractions of the poloidal
and toroidal tangential velocities in `[0,1]`. Toroidal contraction transfers
axial angular momentum to the wall. The default policy rejects outward flights.
Use `particle_boundary=:thermal` with positive `wall_temperature` and an
integer `wall_seed` for stationary diffuse emission. Supply one temperature
for all facets or one per poloidal facet in canonical order.
Use `particle_boundary=:absorbing` to remove markers at first contact.
An optional Boolean vector or tuple `absorbing_facets` selects collectors
in canonical poloidal order. The other facets reflect specularly by default
or re-emit diffusely if `wall_temperature` and `wall_seed` are supplied.
"""
mutable struct ToroidalSolidElectrostaticPIC{T<:Union{Float32,Float64}} <: AbstractModel
    const mesh::ToroidalSolidGrid{T}
    const owners::Vector{_ElectrostaticHostParticle{3,T}}
    const potential::Vector{T}
    const charge::Vector{_CompositeQ}
    const epsilon::T
    const rtol::T
    const atol::T
    const particle_boundary::Symbol
    const max_wall_contacts::Int
    const normal_restitution::T
    const tangential_restitution::NTuple{2,T}
    const _thermal_wall::Union{Nothing,_TSEThermalWall{T}}
    const _absorbing_facets::Union{Nothing,Tuple{Vararg{Bool}}}
    const _columns::Vector{Tuple}
    const _factors::Vector{NTuple{2,T}}
    const _weights::Vector{Vector{T}}
    const _walls::_TSEWalls
    const _configuration::NamedTuple
    _ell::Vector{Vector{_CompositeQ}}
    _current::Union{Nothing,_TSEPhase{T}}
    _opening::Union{Nothing,_TSEPhase{T}}
    time::T
    step::Int
    last_dt::T
    opening_time::T
    _accepted_clock::Tuple{T,Int,T,T}
    initial_energy::_CompositeQ
    cumulative_work::NTuple{4,_CompositeQ}
    cumulative_wall_rounding::_CompositeQ
    wall_contacts::Int
    _restitution::Union{Nothing,Vector{_TSERestitutionFacet},Vector{_TSETangentialFacet}}
    _tangential_history::Union{Nothing,_TSETangentialHistory}
    _absorption::Union{Nothing,_TSEAbsorptionState}
    last_report::Union{
        Nothing,
        _TSEStepReport,
        _TSESpecularStepReport,
        _TSERestitutionStepReport,
        _TSETangentialStepReport,
        _TSEThermalStepReport{T},
        _TSEAbsorptionStepReport{T},
        _TSEThermoCollectorStepReport{T},
    }
    const _busy::Threads.Atomic{Bool}

    function ToroidalSolidElectrostaticPIC{T}(
        owned::ToroidalSolidGrid{T},
        owners::Vector{_ElectrostaticHostParticle{3,T}},
        epsilon::T,
        relative::T,
        absolute::T,
        particle_boundary::Symbol,
        contacts::Int,
        restitution::T,
        tangential::NTuple{2,T},
        thermal::Union{Nothing,_TSEThermalWall{T}},
        absorbers::Union{Nothing,Tuple{Vararg{Bool}}},
        columns::Vector{Tuple},
        factors::Vector{NTuple{2,T}},
        weights::Vector{Vector{T}},
        configuration::NamedTuple,
    ) where {T<:Union{Float32,Float64}}
        n = first(gridsize(owned))
        return new{T}(
            owned,
            owners,
            fill(zero(T), n),
            zeros(_CompositeQ, n),
            epsilon,
            relative,
            absolute,
            particle_boundary,
            contacts,
            restitution,
            tangential,
            thermal,
            absorbers,
            columns,
            factors,
            weights,
            _tse_polygon_walls(owned),
            configuration,
            [zeros(_CompositeQ, length(w)) for w in weights],
            nothing,
            nothing,
            zero(T),
            0,
            zero(T),
            zero(T),
            (zero(T), 0, zero(T), zero(T)),
            zero(_CompositeQ),
            _tse_zero_work(),
            zero(_CompositeQ),
            0,
            nothing,
            nothing,
            nothing,
            nothing,
            Threads.Atomic{Bool}(false),
        )
    end
end

_tse_zero_work() = ntuple(_ -> zero(_CompositeQ), Val(4))
_tse_base_report(r::_TSEStepReport) = r
_tse_base_report(r::_TSEReflectionReport) = r.base
_tse_reflects(st) = st.particle_boundary !== :reject
_tse_has_tangential(st) = !all(isone, st.tangential_restitution)
_tse_mixed_thermal(st) = st._thermal_wall !== nothing && st._absorbing_facets !== nothing
_tse_has_angular_wall(st) =
    _tse_has_tangential(st) || (st._thermal_wall !== nothing && st._absorbing_facets === nothing)
_tse_has_restitution(st) =
    !isone(st.normal_restitution) || _tse_has_tangential(st) || st._thermal_wall !== nothing
function _tse_report_type(st::ToroidalSolidElectrostaticPIC{T}) where {T}
    _tse_reflects(st) || return _TSEStepReport
    _tse_mixed_thermal(st) && return _TSEThermoCollectorStepReport{T}
    st._absorbing_facets === nothing || return _TSEAbsorptionStepReport{T}
    st._thermal_wall === nothing || return _TSEThermalStepReport{T}
    _tse_has_tangential(st) && return _TSETangentialStepReport
    return _tse_has_restitution(st) ? _TSERestitutionStepReport : _TSESpecularStepReport
end
_tse_wall_totals(::_TSEStepReport) = (zero(_CompositeQ), 0)
_tse_wall_totals(r::_TSEReflectionReport) = (r.specular.rounding, r.specular.contacts)

function _tse_empty_restitution(st)
    _tse_has_restitution(st) || return nothing
    z = zero(_CompositeQ)
    if _tse_has_angular_wall(st) || _tse_mixed_thermal(st)
        return fill(
            (
                contacts = 0,
                impulse = (z, z, z),
                angular_impulse = z,
                heat_components = (z, z, z),
                represented_heat = z,
            ),
            st.mesh.poloidal_cells,
        )
    end
    return fill(
        (contacts = 0, impulse = (z, z), ideal_heat = z, represented_heat = z),
        st.mesh.poloidal_cells,
    )
end

function _tse_restitution_add(a::_TSERestitutionFacet, b::_TSERestitutionFacet)
    return (
        contacts = Base.checked_add(a.contacts, b.contacts),
        impulse = map(+, a.impulse, b.impulse),
        ideal_heat = a.ideal_heat + b.ideal_heat,
        represented_heat = a.represented_heat + b.represented_heat,
    )
end

function _tse_restitution_add(a::_TSETangentialFacet, b::_TSETangentialFacet, sign = 1)
    return (
        contacts = Base.checked_add(a.contacts, sign * b.contacts),
        impulse = map((u, v) -> u + sign * v, a.impulse, b.impulse),
        angular_impulse = a.angular_impulse + sign * b.angular_impulse,
        heat_components = map((u, v) -> u + sign * v, a.heat_components, b.heat_components),
        represented_heat = a.represented_heat + sign * b.represented_heat,
    )
end

_tse_cumulative_restitution(st, report) = nothing
_tse_cumulative_restitution(st, report::_TSERestitutionStepReport) =
    map(_tse_restitution_add, st._restitution::Vector{_TSERestitutionFacet}, report.restitution)
_tse_cumulative_restitution(
    st,
    report::Union{_TSETangentialStepReport,_TSEThermalStepReport,_TSEThermoCollectorStepReport},
) = map(_tse_restitution_add, st._restitution::Vector{_TSETangentialFacet}, report.restitution)

function _tse_record_restitution!(wall, face, exchange)
    mass = wall.mass
    impulse = map(v -> mass * v, exchange.impulse)
    current = if wall.transfers isa Vector{_TSERestitutionFacet}
        (
            contacts = 1,
            impulse = impulse,
            ideal_heat = mass * exchange.heat,
            represented_heat = mass * exchange.actual,
        )
    else
        haskey(exchange, :angular_impulse) ||
            throw(ArgumentError("solid toroidal tangential exchange lacks angular impulse"))
        (
            contacts = 1,
            impulse = impulse,
            angular_impulse = mass * exchange.angular_impulse,
            heat_components = map(v -> mass * v, exchange.heat),
            represented_heat = mass * exchange.actual,
        )
    end
    wall.transfers[face] = _tse_restitution_add(wall.transfers[face], current)
    return nothing
end

_tse_ideal_impact_heat(heat::_CompositeQ) = heat
_tse_ideal_impact_heat(heat::NTuple{3,_CompositeQ}) = sum(heat)
_tse_wall_heat(::Nothing) = zero(_CompositeQ)
_tse_wall_heat(transfers::Vector{_TSERestitutionFacet}) =
    sum(row -> row.ideal_heat, transfers; init = zero(_CompositeQ))
_tse_wall_heat(transfers::Vector{_TSETangentialFacet}) =
    sum(row -> sum(row.heat_components), transfers; init = zero(_CompositeQ))
_tse_wall_angular_impulse(::Nothing) = zero(_CompositeQ)
_tse_wall_angular_impulse(transfers::Vector{_TSETangentialFacet}) =
    sum(row -> row.angular_impulse, transfers; init = zero(_CompositeQ))
_tse_wall_energy(rounding, transfers) = rounding - _tse_wall_heat(transfers)

function _tse_restitution_impulse_valid(wall, impulse, ideal_heat, represented_heat)
    if iszero(ideal_heat)
        return all(iszero, impulse) && iszero(represented_heat)
    end
    return wall[1] * impulse[1] + wall[2] * impulse[2] > 0
end

function _tse_check_restitution_facets(st, transfers, rounding, contacts)
    transfers isa Vector{_TSERestitutionFacet} ||
        throw(ArgumentError("solid toroidal restitution wall lacks its facet receipts"))
    length(transfers) == st.mesh.poloidal_cells ||
        throw(ArgumentError("solid toroidal restitution receipts must match the facets"))
    for (row, wall) in zip(transfers, st._walls)
        scalars = (row.impulse..., row.ideal_heat, row.represented_heat)
        row.contacts >= 0 &&
            all(_sce_q_finite, scalars) &&
            row.ideal_heat >= 0 &&
            row.represented_heat >= 0 &&
            _tse_restitution_impulse_valid(
                wall,
                row.impulse,
                row.ideal_heat,
                row.represented_heat,
            ) &&
            (row.contacts > 0 || all(iszero, scalars)) ||
            throw(ArgumentError("invalid solid toroidal restitution facet receipts"))
    end
    sum(row -> BigInt(row.contacts), transfers) == contacts &&
        sum(row -> row.ideal_heat - row.represented_heat, transfers) == rounding || throw(
        ArgumentError("solid toroidal restitution does not close its contact and energy ledgers"),
    )
    return nothing
end

function _tse_check_restitution_history(st, report, rounding, contacts, transfers)
    if !_tse_has_restitution(st)
        transfers === nothing ||
            throw(ArgumentError("elastic solid toroidal phase carries restitution receipts"))
        return nothing
    end
    if _tse_mixed_thermal(st)
        return _tse_check_thermo_collector_heat(st, report, rounding, contacts, transfers)
    elseif st._thermal_wall !== nothing
        return _tse_check_thermal_history(st, report, rounding, contacts, transfers)
    elseif _tse_has_tangential(st)
        return _tse_check_tangential_history(st, report, rounding, contacts, transfers)
    end
    _tse_check_restitution_facets(st, transfers, rounding, contacts)
    report === nothing && return nothing
    report isa _TSERestitutionStepReport && transfers isa Vector{_TSERestitutionFacet} ||
        throw(ArgumentError("solid toroidal normal restitution history differs"))
    last_rounding, last_contacts = _tse_wall_totals(report)
    _tse_check_restitution_facets(st, report.restitution, last_rounding, last_contacts)
    report.base.wall_work == -_tse_wall_heat(report.restitution) ||
        throw(ArgumentError("solid toroidal latest signed wall work differs from its ideal heat"))
    for (latest, total, wall) in zip(report.restitution, transfers, st._walls)
        prior_impulse = map(-, total.impulse, latest.impulse)
        prior_ideal = total.ideal_heat - latest.ideal_heat
        prior_heat = total.represented_heat - latest.represented_heat
        latest.contacts <= total.contacts &&
            prior_ideal >= 0 &&
            prior_heat >= 0 &&
            _tse_restitution_impulse_valid(wall, prior_impulse, prior_ideal, prior_heat) &&
            (latest.contacts < total.contacts || latest == total) ||
            throw(ArgumentError("solid toroidal latest facet exchange exceeds its history"))
    end
    return nothing
end

function _tse_check_tangential_row(st, wall, row::_TSETangentialFacet)
    ep, et = st.tangential_restitution
    heat = row.heat_components
    values = (row.impulse..., row.angular_impulse, heat..., row.represented_heat)
    row.contacts >= 0 &&
        all(_sce_q_finite, values) &&
        all(>=(0), heat) &&
        row.represented_heat >= 0 &&
        (!isone(st.normal_restitution) || iszero(heat[1])) &&
        (!isone(ep) || iszero(heat[2])) &&
        (!isone(et) || iszero(heat[3])) &&
        (!iszero(heat[3]) || (iszero(row.impulse[3]) && iszero(row.angular_impulse))) &&
        (
            all(iszero, values) ||
            (row.contacts > 0 && wall[1] * row.impulse[1] + wall[2] * row.impulse[2] > 0)
        ) || throw(ArgumentError("invalid solid toroidal tangential restitution facet receipt"))
    return nothing
end

function _tse_check_tangential_facets(st, transfers, rounding, contacts)
    transfers isa Vector{_TSETangentialFacet} ||
        throw(ArgumentError("solid toroidal tangential wall lacks its facet receipts"))
    length(transfers) == length(st._walls) ||
        throw(ArgumentError("solid toroidal tangential receipts must match the facets"))
    foreach((wall, row) -> _tse_check_tangential_row(st, wall, row), st._walls, transfers)
    sum(row -> BigInt(row.contacts), transfers) == contacts &&
        _tse_wall_heat(transfers) - sum(row -> row.represented_heat, transfers) == rounding ||
        throw(ArgumentError("solid toroidal tangential contact and energy ledgers do not close"))
    return nothing
end

function _tse_check_tangential_history(st, report, rounding, contacts, transfers)
    _tse_check_tangential_facets(st, transfers, rounding, contacts)
    transfers isa Vector{_TSETangentialFacet} ||
        throw(ArgumentError("solid toroidal wall requires tangential facet receipts"))
    total_facets = transfers
    report === nothing && return nothing
    report isa _TSETangentialStepReport ||
        throw(ArgumentError("solid toroidal tangential report differs from wall policy"))
    latest = report
    last_rounding, last_contacts = _tse_wall_totals(latest)
    _tse_check_tangential_facets(st, latest.restitution, last_rounding, last_contacts)
    latest.base.wall_work == -_tse_wall_heat(latest.restitution) ||
        throw(ArgumentError("solid toroidal tangential work differs from ideal heat"))
    for (current, total, wall) in zip(latest.restitution, total_facets, st._walls)
        current.contacts <= total.contacts ||
            throw(ArgumentError("solid toroidal latest facet count exceeds its history"))
        prior = _tse_restitution_add(total, current, -1)
        _tse_check_tangential_row(st, wall, prior)
    end
    return nothing
end

function _tse_check_thermal_row(wall, row::_TSETangentialFacet)
    values = (row.impulse..., row.angular_impulse, row.heat_components..., row.represented_heat)
    row.contacts >= 0 &&
        all(_sce_q_finite, values) &&
        (
            all(iszero, values) ||
            (row.contacts > 0 && wall[1] * row.impulse[1] + wall[2] * row.impulse[2] > 0)
        ) || throw(ArgumentError("invalid solid toroidal thermal facet receipt"))
    return nothing
end

function _tse_check_thermal_facets(st, transfers, rounding, contacts)
    transfers isa Vector{_TSETangentialFacet} ||
        throw(ArgumentError("solid toroidal thermal wall lacks its facet receipts"))
    length(transfers) == length(st._walls) ||
        throw(ArgumentError("solid toroidal thermal receipts must match the facets"))
    foreach(_tse_check_thermal_row, st._walls, transfers)
    sum(row -> BigInt(row.contacts), transfers) == contacts &&
        _tse_wall_heat(transfers) - sum(row -> row.represented_heat, transfers) == rounding ||
        throw(ArgumentError("solid toroidal thermal contact and energy ledgers do not close"))
    return nothing
end

function _tse_check_thermal_contacts(st, report::_TSEThermalStepReport)
    _sce_q_finite(report.duration) &&
        report.duration > 0 &&
        length(report.contacts) == report.specular.contacts || throw(
        ArgumentError(
            "solid toroidal thermal samples differ from the step duration or contact count",
        ),
    )
    counts = zeros(Int, length(st._walls))
    previous = (0, 0)
    ordinal, elapsed = 0, zero(_CompositeQ)
    for hit in report.contacts
        marker = (hit.population, hit.slot)
        1 <= hit.population <= length(st._weights) &&
            1 <= hit.slot <= length(st._weights[hit.population]) &&
            1 <= hit.facet <= length(counts) &&
            1 <= hit.ordinal <= st.max_wall_contacts &&
            _sce_q_finite(hit.elapsed) &&
            hit.elapsed >= 0 &&
            _sce_q_finite(hit.time_width) &&
            0 <= hit.time_width <= report.specular.max_time_width &&
            hit.elapsed + hit.time_width <= report.duration &&
            all(isfinite, hit.sample) &&
            hit.sample[1] > 0 || throw(
            ArgumentError("solid toroidal thermal sample has an invalid contact address or value"),
        )
        ordered =
            marker == previous ? (hit.ordinal == ordinal + 1 && hit.elapsed > elapsed) :
            (isless(previous, marker) && hit.ordinal == 1)
        ordered || throw(
            ArgumentError("solid toroidal thermal sample order differs from its trajectories"),
        )
        counts[hit.facet] += 1
        previous, ordinal, elapsed = marker, hit.ordinal, hit.elapsed
    end
    all(item -> item[1] == item[2].contacts, zip(counts, report.restitution)) ||
        throw(ArgumentError("solid toroidal thermal sample counts differ by facet"))
    return nothing
end

function _tse_check_thermal_history(
    st::ToroidalSolidElectrostaticPIC{T},
    report,
    rounding,
    contacts,
    transfers,
) where {T}
    _tse_check_thermal_facets(st, transfers, rounding, contacts)
    report === nothing && return nothing
    report isa _TSEThermalStepReport ||
        throw(ArgumentError("solid toroidal thermal report differs from wall policy"))
    report.contacts isa Vector{_TSEThermalContact{T}} ||
        throw(ArgumentError("solid toroidal thermal contact precision differs"))
    latest = report
    last_rounding, last_contacts = _tse_wall_totals(latest)
    _tse_check_thermal_facets(st, latest.restitution, last_rounding, last_contacts)
    _tse_check_thermal_contacts(st, latest)
    latest.base.wall_work == -_tse_wall_heat(latest.restitution) ||
        throw(ArgumentError("solid toroidal thermal wall work differs from ideal heat"))
    transfers isa Vector{_TSETangentialFacet} ||
        throw(ArgumentError("solid toroidal wall requires tangential facet receipts"))
    total_facets = transfers
    for (current, total, wall) in zip(latest.restitution, total_facets, st._walls)
        current.contacts <= total.contacts ||
            throw(ArgumentError("solid toroidal latest thermal facet count exceeds its history"))
        _tse_check_thermal_row(wall, _tse_restitution_add(total, current, -1))
    end
    return nothing
end

function _tse_check_wall_history(st, step, report, rounding, contacts, restitution)
    _sce_q_finite(rounding) && contacts isa Int && contacts >= 0 ||
        throw(ArgumentError("solid toroidal wall ledger has invalid totals"))
    if iszero(step)
        report === nothing && iszero(contacts) && iszero(rounding) ||
            throw(ArgumentError("unadvanced solid toroidal state has a wall history"))
        return _tse_check_restitution_history(st, report, rounding, contacts, restitution)
    end
    step > 0 && report isa _tse_report_type(st) ||
        throw(ArgumentError("solid toroidal step and wall policy disagree"))
    last_rounding, last_count = _tse_wall_totals(report)
    0 <= last_count <= contacts &&
        _sce_q_finite(last_rounding) &&
        (last_count > 0 || iszero(last_rounding)) &&
        (contacts > last_count || rounding == last_rounding) ||
        throw(ArgumentError("solid toroidal wall ledger differs from the latest step"))
    if !iszero(contacts)
        limit = BigInt(st.max_wall_contacts) * sum(length, st._weights)
        last_count <= limit && contacts - last_count <= (step - 1) * limit ||
            throw(ArgumentError("solid toroidal wall history exceeds its contact budget"))
    end
    return _tse_check_restitution_history(st, report, rounding, contacts, restitution)
end

function _tse_work(report)
    r = _tse_base_report(report)
    return r.ideal_kick, r.kick_rounding, r.drift_rounding, r.field_change
end
_tse_point(row, i) = ntuple(d -> row.x[d][i], Val(3))

function _tse_geometry_record(mesh)
    elements = [
        (nodes = e.nodes, gradient = e.gradient, volume = e.volume, lump = e.lump) for
        e in mesh._elements
    ]
    geometry = (;
        mesh.R0,
        mesh.a,
        mesh.Z0,
        mesh.radial_rings,
        mesh.poloidal_cells,
        mesh.free,
        meridian = mesh._meridian,
        elements,
        volume = mesh._volume,
        scale = mesh._operator_scale,
    )
    imported = mesh._imported
    imported === nothing && return geometry
    return merge(
        geometry,
        (;
            policy = :imported_convex_meridian_p1_v1,
            imported.input_vertex,
            imported.axis_elements,
            imported.wall_plane,
            imported.order,
            imported.tree,
        ),
    )
end

function _tse_configuration(
    mesh,
    factors,
    weights,
    epsilon,
    rtol,
    atol,
    boundary,
    max_wall_contacts,
    normal_restitution,
    tangential_restitution,
    thermal_wall,
    absorbing_facets,
)
    configuration = (;
        geometry = _tse_geometry_record(mesh),
        factors,
        weights,
        epsilon,
        rtol,
        atol,
        field = :grounded_axisymmetric_p1_torus,
        orbits = :carried_axial_momentum_grounded_polygon_reject,
    )
    boundary === :reject && return configuration
    if absorbing_facets !== nothing
        collection = merge(
            configuration,
            (
                orbits = :carried_axial_momentum_grounded_polygon_collect_or_reflect_v1,
                max_wall_contacts = max_wall_contacts,
                absorbing_facets = absorbing_facets,
            ),
        )
        thermal_wall === nothing && return collection
        return merge(
            collection,
            (;
                orbits = :carried_axial_momentum_grounded_polygon_collect_or_thermal_v1,
                thermal_wall = _tse_thermal_policy_record(thermal_wall),
            ),
        )
    end
    if thermal_wall !== nothing
        return merge(
            configuration,
            (
                orbits = :carried_axial_momentum_grounded_polygon_stationary_thermal,
                max_wall_contacts = max_wall_contacts,
                thermal_wall = _tse_thermal_policy_record(thermal_wall),
            ),
        )
    end
    if !all(isone, tangential_restitution)
        return merge(
            configuration,
            (
                orbits = :carried_axial_momentum_grounded_polygon_tangential_restitution,
                max_wall_contacts = max_wall_contacts,
                normal_restitution = normal_restitution,
                tangential_restitution = tangential_restitution,
            ),
        )
    end
    if !isone(normal_restitution)
        return merge(
            configuration,
            (
                orbits = :carried_axial_momentum_grounded_polygon_passive_restitution,
                max_wall_contacts = max_wall_contacts,
                normal_restitution = normal_restitution,
            ),
        )
    end
    return merge(
        configuration,
        (; orbits = :carried_axial_momentum_grounded_polygon_specular, max_wall_contacts),
    )
end

_tse_thermal_policy_record(wall) = (
    temperature = wall.temperature,
    seed = wall.seed,
    stream = :xoshiro_step_population_slot_facet_contact_lane_v1,
    runtime = _collisional_runtime(),
)

function _tse_tangential_coefficient(name, value, ::Type{T}) where {T}
    0 <= value <= 1 || throw(ArgumentError("solid toroidal $name must lie in [0,1]"))
    stored = _tah_initial_scalar("solid toroidal $name", value, T)
    iszero(stored) == iszero(value) && isone(stored) == isone(value) ||
        throw(ArgumentError("solid toroidal $name must preserve its interior value"))
    return iszero(stored) ? zero(T) : stored
end

function ToroidalSolidElectrostaticPIC(
    mesh::ToroidalSolidGrid{T},
    species::AbstractVector;
    permittivity = 1,
    rtol = sqrt(eps(T)),
    atol = 0,
    particle_boundary::Symbol = :reject,
    max_wall_contacts::Integer = 4096,
    normal_restitution::Real = 1,
    poloidal_restitution::Real = 1,
    toroidal_restitution::Real = 1,
    wall_temperature = nothing,
    wall_seed = nothing,
    absorbing_facets = nothing,
) where {T}
    _mixed_mode(T)
    Base.require_one_based_indexing(species)
    isempty(species) && throw(ArgumentError("solid toroidal PIC requires at least one population"))
    for p in species
        _tah_particle_storage(p, T)
        isfinite(p.q) && isfinite(p.m) && p.m > 0 && all(w -> isfinite(w) && w >= 0, p.weight) ||
            throw(
                ArgumentError(
                    "solid toroidal PIC requires finite charge, positive mass and nonnegative weights",
                ),
            )
    end
    owners = _ElectrostaticHostParticle{3,T}[p for p in species]
    columns = Tuple[_tah_particle_arrays(p) for p in owners]
    _tah_independent(Any[array for row in columns for array in row])
    factors = NTuple{2,T}[(p.q, p.m) for p in owners]
    weights = [copy(p.weight) for p in owners]
    epsilon = _tah_initial_scalar("solid toroidal permittivity", permittivity, T; positive = true)
    relative = _tah_initial_scalar("solid toroidal relative tolerance", rtol, T)
    absolute = _tah_initial_scalar("solid toroidal absolute tolerance", atol, T)
    0 <= relative < 1 && absolute >= 0 && (relative > 0 || absolute > 0) ||
        throw(ArgumentError("solid toroidal PIC requires a positive Poisson residual tolerance"))
    particle_boundary in (:reject, :specular, :thermal, :absorbing) || throw(
        ArgumentError(
            "solid toroidal particle boundary must be :reject, :specular, :thermal or :absorbing",
        ),
    )
    contacts =
        particle_boundary === :reject ? 0 :
        _require_positive_intlike("solid toroidal wall contact budget", max_wall_contacts)
    0 < normal_restitution <= 1 ||
        throw(ArgumentError("solid toroidal normal restitution must lie in (0,1]"))
    restitution = _tah_initial_scalar(
        "solid toroidal normal restitution",
        normal_restitution,
        T;
        positive = true,
    )
    isone(restitution) == isone(normal_restitution) ||
        throw(ArgumentError("solid toroidal restitution must preserve its nonunit value"))
    tangential = (
        _tse_tangential_coefficient("poloidal restitution", poloidal_restitution, T),
        _tse_tangential_coefficient("toroidal restitution", toroidal_restitution, T),
    )
    particle_boundary === :specular ||
        (isone(restitution) && all(isone, tangential)) ||
        throw(
            ArgumentError(
                "solid toroidal restitution coefficients require particle_boundary=:specular",
            ),
        )
    absorbers = _tse_absorbing_policy(particle_boundary, absorbing_facets, mesh.poloidal_cells)
    thermal_boundary =
        absorbers !== nothing && (wall_temperature !== nothing || wall_seed !== nothing) ?
        :thermal : particle_boundary
    thermal =
        _tse_thermal_wall(T, thermal_boundary, wall_temperature, wall_seed, mesh.poloidal_cells)
    owned = deepcopy(mesh)
    configuration = deepcopy(
        _tse_configuration(
            owned,
            factors,
            weights,
            epsilon,
            relative,
            absolute,
            particle_boundary,
            contacts,
            restitution,
            tangential,
            thermal,
            absorbers,
        ),
    )
    return ToroidalSolidElectrostaticPIC{T}(
        owned,
        owners,
        epsilon,
        relative,
        absolute,
        particle_boundary,
        contacts,
        restitution,
        tangential,
        thermal,
        absorbers,
        columns,
        factors,
        weights,
        configuration,
    )
end

function _tse_acquire(st)
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("solid toroidal PIC already has an active operation"))
    return nothing
end

function _tse_storage(st::ToroidalSolidElectrostaticPIC{T}, species) where {T}
    _mixed_mode(T)
    Base.require_one_based_indexing(species)
    length(species) == length(st.owners) ||
        throw(DimensionMismatch("solid toroidal population count changed"))
    active_slots = _tse_absorption_slots(st._absorption)
    active_slots === nothing || _tse_validate_absorption_slots(st, active_slots)
    for (k, p) in enumerate(species)
        _tah_particle_storage(p, T)
        weight = active_slots === nothing ? st._weights[k] : view(st._weights[k], active_slots[k])
        p === st.owners[k] &&
            isequal((p.q, p.m), st._factors[k]) &&
            isequal(p.weight, weight) &&
            all(pair -> first(pair) === last(pair), zip(_tah_particle_arrays(p), st._columns[k])) ||
            throw(
                ArgumentError(
                    "solid toroidal fixed population storage, charge, mass or weights changed",
                ),
            )
    end
    configuration = _tse_configuration(
        st.mesh,
        st._factors,
        st._weights,
        st.epsilon,
        st.rtol,
        st.atol,
        st.particle_boundary,
        st.max_wall_contacts,
        st.normal_restitution,
        st.tangential_restitution,
        st._thermal_wall,
        st._absorbing_facets,
    )
    isequal(configuration, st._configuration) && st._walls == _tse_polygon_walls(st.mesh) ||
        throw(ArgumentError("solid toroidal geometry or configuration changed"))
    length(st.potential) == length(st.charge) == first(gridsize(st.mesh)) ||
        throw(DimensionMismatch("solid toroidal public field storage changed"))
    return nothing
end

@inline _tse_slot(::Nothing, k, i) = i
@inline _tse_slot(slots, k, i) = slots[k][i]

function _tse_charge(st, motion, slots = nothing)
    Q = _exact_rational
    charge = zeros(_CompositeQ, first(gridsize(st.mesh)))
    for (k, row) in enumerate(motion)
        q = Q(st._factors[k][1])
        for i in eachindex(row.radial)
            meridian = (Q(row.x[1][i]), Q(row.x[2][i]))
            _tsm_deposit_marker!(
                charge,
                st.mesh,
                meridian,
                q * Q(st._weights[k][_tse_slot(slots, k, i)]),
            )
        end
    end
    return charge
end

function _tse_refresh(st::ToroidalSolidElectrostaticPIC{T}, motion, slots = nothing) where {T}
    charge = _tse_charge(st, motion, slots)
    potential = fill(zero(T), length(charge))
    field = toroidal_solid_poisson!(
        potential,
        st.mesh,
        charge;
        permittivity = st.epsilon,
        rtol = st.rtol,
        atol = st.atol,
    )
    return _TSEPhase(motion, potential, charge, field)
end

function _tse_initial_motion(st::ToroidalSolidElectrostaticPIC{T}) where {T}
    Q = _exact_rational
    motion = _TSEMotion{T}[]
    angular = Vector{_CompositeQ}[]
    for p in st.owners
        v_r, v_z = similar(p.v[1]), copy(p.v[3])
        ell = Vector{_CompositeQ}(undef, length(v_r))
        for i in eachindex(v_r)
            point = ntuple(d -> p.x[d][i], Val(3))
            meridian, turn = _tsm_chart_point(st.mesh, point)
            _tsm_locate_index(st.mesh, meridian)
            velocity = ntuple(d -> p.v[d][i], Val(3))
            all(isfinite, velocity) ||
                throw(ArgumentError("solid toroidal velocity must be finite"))
            vx, vy, _ = map(Q, velocity)
            sine, cosine = _exact_unit_circle(_tah_trig(turn)...)
            v_r[i] =
                _tah_round(T, cosine * vx + sine * vy, "solid toroidal initial radial velocity")
            ell[i] = (Q(st.mesh.R0) + meridian[1]) * (cosine * vy - sine * vx)
        end
        push!(motion, _TSEMotion(map(copy, p.x), v_r, v_z))
        push!(angular, ell)
    end
    return motion, angular
end

_tse_cartesian_velocity(mesh::ToroidalSolidGrid, row, ell, i) =
    _tsm_cartesian_velocity(mesh, row, ell[i], i)

function _tsm_cartesian_velocity(mesh::ToroidalSolidGrid{T}, row, ell, i) where {T}
    Q = _exact_rational
    sine, cosine = _exact_unit_circle(_tah_trig(row.x[3][i])...)
    radial = Q(row.radial[i])
    toroidal = ell / (Q(mesh.R0) + Q(row.x[1][i]))
    return (
        _tah_round(T, radial * cosine - toroidal * sine, "solid toroidal Cartesian velocity"),
        _tah_round(T, radial * sine + toroidal * cosine, "solid toroidal Cartesian velocity"),
        row.axial[i],
    )
end

# The two Float64 parts of a marker's work or energy normally give
# about 106 bits. Outside their exponent range keep that precision as
# a dyadic term in the accumulator's wide part. This also lets an MPI
# rank contribute a term smaller than the smallest positive Float64.
function _tse_add_short!(total::_ExactTripleSum, formula::F, nearest) where {F}
    certified = nearest ? formula(_BoundedNumber()) : _BOUNDED_UNDECIDED
    if _bounded_decided(certified)
        parts = certified.value
    else
        value = formula(_ExactNumber())
        iszero(value) && return nothing
        power = ndigits(numerator(value); base = 2) - ndigits(denominator(value); base = 2)
        if !(-968 <= power <= 1022)
            term = _round_significant(value, 106)
            _dyadic_add!(total.rest, numerator(term), -Int(trailing_zeros(denominator(term))))
            return nothing
        end
        parts = _rational_pair(value)
    end
    foreach(part -> _add_product!(total.products, part, 1.0), parts)
    return nothing
end

# Each marker enters with about a hundred bits. The major radii are different divisors, and an
# exact sum would grow with every marker.
function _tse_kinetic(st, motion, angular, slots = nothing)
    total, nearest = _ExactTripleSum(), _boris_accuracy_mode()
    for (k, row) in enumerate(motion), i in eachindex(row.radial)
        weight, mass = st._weights[k][_tse_slot(slots, k, i)], st._factors[k][2]
        ell = _PreparedRational(angular[k][i])
        function energy(number::N) where {N}
            radial, axial = number(row.radial[i]), number(row.axial[i])
            toroidal = number(ell) / (number(st.mesh.R0) + number(row.x[1][i]))
            speed2 = radial * radial + axial * axial + toroidal * toroidal
            return number(weight) * number(mass) * speed2 / number(2.0)
        end
        _tse_add_short!(total, energy, nearest)
    end
    return _exact_rational(total)
end

function _tse_angular_momentum(st, angular, slots = nothing)
    Q = _exact_rational
    total = zero(_CompositeQ)
    for k in eachindex(st._weights)
        mass = Q(st._factors[k][2])
        for i in eachindex(angular[k])
            total += mass * Q(st._weights[k][_tse_slot(slots, k, i)]) * angular[k][i]
        end
    end
    return total
end

function _tse_angular_storage(st, angular, slots = nothing)
    angular isa Vector{Vector{_CompositeQ}} && length(angular) == length(st._weights) ||
        throw(ArgumentError("solid toroidal carried angular momentum populations differ"))
    for (k, row) in enumerate(angular)
        expected = length(slots === nothing ? st._weights[k] : slots[k])
        length(row) == expected && all(_sce_q_finite, row) ||
            throw(ArgumentError("solid toroidal carried angular momentum storage differs"))
    end
    return nothing
end

function _tse_check_angular_history(st, step, angular, history, report, transfers)
    if !_tse_has_angular_wall(st)
        history === nothing ||
            throw(ArgumentError("solid toroidal elastic phase carries angular wall history"))
        return nothing
    end
    history isa _TSETangentialHistory && _sce_q_finite(history.initial_angular_momentum) || throw(
        ArgumentError("solid toroidal tangential phase lacks a finite angular momentum history"),
    )
    _tse_angular_storage(st, angular)
    current = _tse_angular_momentum(st, angular)
    transfers isa Vector{_TSETangentialFacet} ||
        throw(ArgumentError("solid toroidal wall requires tangential facet receipts"))
    total_facets = transfers
    current + _tse_wall_angular_impulse(total_facets) == history.initial_angular_momentum ||
        throw(ArgumentError("solid toroidal cumulative wall torque does not close axial momentum"))
    opening = history.opening_ell
    if iszero(step)
        opening === nothing || throw(
            ArgumentError("unadvanced solid toroidal phase has a previous angular momentum state"),
        )
        return nothing
    end
    _tse_angular_storage(st, opening)
    opening isa Vector{Vector{_CompositeQ}} ||
        throw(ArgumentError("solid toroidal angular history lacks opening momentum"))
    if st._thermal_wall === nothing
        if isone(st.tangential_restitution[2])
            isequal(angular, opening) ||
                throw(ArgumentError("solid toroidal poloidal wall response changed axial momentum"))
        else
            for (current_row, opening_row) in zip(angular, opening), i in eachindex(current_row)
                previous, next = opening_row[i], current_row[i]
                min(previous, 0) <= next <= max(previous, 0) ||
                    throw(ArgumentError("solid toroidal wall amplified or reversed axial momentum"))
            end
        end
    end
    report isa Union{_TSETangentialStepReport,_TSEThermalStepReport} ||
        throw(ArgumentError("solid toroidal angular momentum report differs from wall policy"))
    latest = report
    _tse_angular_momentum(st, opening) - current == _tse_wall_angular_impulse(latest.restitution) ||
        throw(ArgumentError("solid toroidal latest wall torque does not close axial momentum"))
    return nothing
end

# The kick by the field and its work before the velocities are rounded. The work of a marker
# enters with about a hundred bits, like its energy.
function _tse_kick!(st, motion, field, half, slots = nothing)
    Q = _exact_rational
    total, nearest = _ExactTripleSum(), _boris_accuracy_mode()
    for (k, row) in enumerate(motion)
        charge, mass = st._factors[k]
        ratio = _PreparedRational(-half * Q(charge) / Q(mass))
        for i in eachindex(row.radial)
            meridian = (Q(row.x[1][i]), Q(row.x[2][i]))
            gradient = _tse_gather_gradient(st.mesh, field, meridian)
            velocity = (row.radial[i], row.axial[i])
            weight = st._weights[k][_tse_slot(slots, k, i)]
            kick(number::N) where {N} = map(d -> number(ratio) * number(d), gradient)
            function work(number::N) where {N}
                gain = map(velocity, kick(number)) do v, dv
                    dv * (number(2.0) * number(v) + dv)
                end
                return number(mass) * number(weight) * (gain[1] + gain[2]) / number(2.0)
            end
            _tse_add_short!(total, work, nearest)
            row.radial[i], row.axial[i] =
                _tah_settle(eltype(row.radial), "solid toroidal velocity after a kick") do number
                    map((v, dv) -> number(v) + dv, velocity, kick(number))
                end
        end
    end
    return _exact_rational(total)
end

function _tse_advance(
    st::ToroidalSolidElectrostaticPIC{T},
    old,
    angular,
    duration;
    thermal_step::Int = 0,
) where {T}
    h = _exact_rational(duration)
    motion = deepcopy(old.motion)
    initial = _tse_kinetic(st, motion, angular)
    opening = _tse_kick!(st, motion, _tse_gradient(st.mesh, old.potential), h / 2)
    after_kick = _tse_kinetic(st, motion, angular)
    reflects = _tse_reflects(st)
    transfers = _tse_empty_restitution(st)
    coefficient = _exact_rational(st.normal_restitution)
    tangential = _tse_has_tangential(st) ? map(_exact_rational, st.tangential_restitution) : nothing
    thermal = st._thermal_wall
    thermal === nothing ||
        thermal_step > 0 ||
        throw(ArgumentError("solid toroidal thermal orbit requires its accepted step address"))
    events = thermal === nothing ? nothing : _TSEThermalContact{T}[]
    angular_exchange = thermal !== nothing || tangential !== nothing
    next_angular = angular_exchange ? map(copy, angular) : angular
    contacts = 0
    time_width =
        meridian_error = omitted_displacement = endpoint_snap = wall_rounding = zero(_CompositeQ)
    for (k, row) in enumerate(motion), i in eachindex(row.radial)
        if reflects
            particle_mass = _exact_rational(st._factors[k][2])
            mass = particle_mass * _exact_rational(st._weights[k][i])
            restitution = if transfers === nothing
                nothing
            elseif thermal !== nothing
                (;
                    thermal,
                    step = thermal_step,
                    population = k,
                    slot = i,
                    mass,
                    particle_mass,
                    transfers = transfers::Vector{_TSETangentialFacet},
                    events = events::Vector{_TSEThermalContact{T}},
                )
            elseif transfers isa Vector{_TSETangentialFacet}
                (; coefficient, tangential = tangential::NTuple{2,_CompositeQ}, transfers, mass)
            else
                (; coefficient, tangential = nothing, transfers, mass)
            end
            point, radial, axial, wall = _tse_specular_drift(
                st.mesh,
                st._walls,
                _tse_point(row, i),
                row.radial[i],
                row.axial[i],
                angular[k][i],
                h,
                st.max_wall_contacts,
                restitution,
            )
            contacts = Base.checked_add(contacts, wall.count)
            wall_rounding += mass * wall.work
            time_width = max(time_width, wall.time_width)
            meridian_error = max(meridian_error, wall.position_bound)
            omitted_displacement = max(omitted_displacement, wall.omitted)
            endpoint_snap = max(endpoint_snap, wall.endpoint_snap)
            row.axial[i] = axial
            if angular_exchange
                next_angular[k][i] = wall.ell
            end
        else
            point, radial = _tse_free_drift(
                st.mesh,
                st._walls,
                _tse_point(row, i),
                row.radial[i],
                row.axial[i],
                angular[k][i],
                h,
            )
        end
        for d = 1:3
            row.x[d][i] = point[d]
        end
        row.radial[i] = radial
    end
    after_drift = _tse_kinetic(st, motion, next_angular)
    next = _tse_refresh(st, motion)
    sum(next.charge) == sum(old.charge) ||
        throw(ArgumentError("solid toroidal source-free particle charge changed"))
    closing = _tse_kick!(st, motion, _tse_gradient(st.mesh, next.potential), h / 2)
    final = _tse_kinetic(st, motion, next_angular)
    ideal = opening + closing
    kick_rounding = after_kick - initial + final - after_drift - ideal
    wall_work = -_tse_wall_heat(transfers)
    drift_rounding = after_drift - after_kick - wall_rounding - wall_work
    base = _TSEStepReport((
        (initial, old.field.energy),
        (final, next.field.energy),
        ideal,
        kick_rounding,
        drift_rounding,
        next.field.energy - old.field.energy,
        wall_work,
    ))
    reflects || return next, next_angular, base
    specular = _TSEWallReport((
        contacts,
        wall_rounding,
        time_width,
        meridian_error,
        omitted_displacement,
        endpoint_snap,
    ))
    if events !== nothing
        transfers isa Vector{_TSETangentialFacet} ||
            throw(ArgumentError("solid toroidal thermal contacts lack facet transfers"))
        report = _TSEThermalStepReport{T}((base, specular, transfers, h, events))
        return next, next_angular, report
    end
    if transfers !== nothing
        return next, next_angular, (base = base, specular = specular, restitution = transfers)
    end
    return next, next_angular, (; base, specular)
end

function _tse_prepared_velocities(st, phase, angular)
    return map(phase.motion, angular) do row, ell
        [_tse_cartesian_velocity(st.mesh, row, ell, i) for i in eachindex(ell)]
    end
end

# Summing signed field changes telescopes to U_now - U_initial.
# Both the initial electric and particle energies must be nonnegative.
function _tse_field_history(phase, initial, work)
    0 <= phase.field.energy - work[4] <= initial ||
        throw(ArgumentError("solid toroidal work implies negative initial energy in a reservoir"))
    return nothing
end

function _tse_ready(st, species)
    _tse_storage(st, species)
    phase = st._current
    phase === nothing && throw(ArgumentError("initialize the solid toroidal PIC before evolution"))
    isequal((st.time, st.step, st.last_dt, st.opening_time), st._accepted_clock) ||
        throw(ArgumentError("solid toroidal clock changed since publication"))
    _tse_check_wall_history(
        st,
        st.step,
        st.last_report,
        st.cumulative_wall_rounding,
        st.wall_contacts,
        st._restitution,
    )
    if st.last_report isa _TSEThermalStepReport
        st.last_report.duration == _exact_rational(st.last_dt) || throw(
            ArgumentError("solid toroidal thermal report differs from its completed timestep"),
        )
    end
    _tse_check_angular_history(
        st,
        st.step,
        st._ell,
        st._tangential_history,
        st.last_report,
        st._restitution,
    )
    absorption = st._absorption
    if st._absorbing_facets !== nothing
        absorption === nothing &&
            throw(ArgumentError("solid toroidal absorbing wall lacks its inventory"))
        _tse_check_absorption(
            st,
            phase,
            st._opening,
            st._ell,
            absorption,
            st.last_report,
            st.step,
            st.last_dt,
            st.wall_contacts,
            st._restitution,
        )
        _tse_check_absorption_provenance(absorption, st.owners)
    end
    velocity = _tse_prepared_velocities(st, phase, st._ell)
    for (k, p) in enumerate(st.owners)
        isequal(p.x, phase.motion[k].x) && all(
            i -> isequal(ntuple(d -> p.v[d][i], Val(3)), velocity[k][i]),
            eachindex(p.weight),
        ) || throw(ArgumentError("solid toroidal particle views changed; call init!"))
    end
    isequal(st.potential, phase.potential) && isequal(st.charge, phase.charge) ||
        throw(ArgumentError("solid toroidal public field views changed"))
    slots = _tse_absorption_slots(absorption)
    _tse_kinetic(st, phase.motion, st._ell, slots) + phase.field.energy - st.initial_energy ==
    sum(st.cumulative_work) +
    _tse_total_wall_energy(st.cumulative_wall_rounding, st._restitution, absorption) ||
        throw(ArgumentError("solid toroidal energy ledger changed"))
    _tse_field_history(phase, st.initial_energy, st.cumulative_work)
    return phase
end

function _tse_publish!(
    st,
    phase,
    angular::Vector{Vector{_CompositeQ}},
    velocity,
    opening,
    time,
    count,
    h,
    opening_time,
    initial,
    work,
    wall_totals,
    report,
    restitution,
    tangential_history,
    absorption = nothing,
)
    if absorption !== nothing
        _tse_reserve_absorption!(st, absorption)
    end
    for (k, p) in enumerate(st.owners)
        if absorption !== nothing
            _tse_resize_absorption!(st, p, k, absorption)
        end
        foreach(copyto!, p.x, phase.motion[k].x)
        for i in eachindex(p.weight), d = 1:3
            p.v[d][i] = velocity[k][i][d]
        end
    end
    copyto!(st.potential, phase.potential)
    copyto!(st.charge, phase.charge)
    st._current, st._opening, st._ell = phase, opening, angular
    st.time, st.step, st.last_dt = time, count, h
    st.opening_time = opening_time
    st._accepted_clock = (time, count, h, opening_time)
    st.initial_energy, st.cumulative_work, st.last_report = initial, work, report
    st.cumulative_wall_rounding, st.wall_contacts = wall_totals
    st._restitution = restitution
    st._tangential_history = tangential_history
    st._absorption = absorption
    return st
end

function init!(st::ToroidalSolidElectrostaticPIC{T}, species::AbstractVector = st.owners) where {T}
    _tse_acquire(st)
    try
        _tse_storage(st, species)
        if st._absorbing_facets !== nothing &&
           any(k -> length(st.owners[k].weight) != length(st._weights[k]), eachindex(st.owners))
            throw(
                ArgumentError(
                    "reinitializing solid toroidal absorption requires the original marker inventory",
                ),
            )
        end
        motion, angular = _tse_initial_motion(st)
        phase = _tse_refresh(st, motion)
        velocity = _tse_prepared_velocities(st, phase, angular)
        initial = _tse_kinetic(st, motion, angular) + phase.field.energy
        angular_history =
            _tse_has_angular_wall(st) ?
            _TSETangentialHistory(nothing, _tse_angular_momentum(st, angular)) : nothing
        absorption = st._absorbing_facets === nothing ? nothing : _tse_init_absorption(st, angular)
        return _tse_publish!(
            st,
            phase,
            angular,
            velocity,
            nothing,
            zero(T),
            0,
            zero(T),
            zero(T),
            initial,
            _tse_zero_work(),
            (zero(_CompositeQ), 0),
            nothing,
            _tse_empty_restitution(st),
            angular_history,
            absorption,
        )
    finally
        st._busy[] = false
    end
end

function step!(st::ToroidalSolidElectrostaticPIC{T}, species::AbstractVector, dt::Real) where {T}
    _tse_acquire(st)
    try
        old = _tse_ready(st, species)
        h = _tah_initial_scalar("solid toroidal time step", dt, T)
        h >= 0 || throw(ArgumentError("solid toroidal time step must be nonnegative"))
        iszero(h) && return st
        time, count = _validated_step_clock(st.time, st.step, h)
        st._absorbing_facets === nothing || return _tse_step_absorbing!(st, old, h, time, count)
        next, angular, report = _tse_advance(st, old, st._ell, h; thermal_step = count)
        work = map(+, st.cumulative_work, _tse_work(report))
        rounding, contacts = _tse_wall_totals(report)
        wall_totals =
            st.cumulative_wall_rounding + rounding, Base.checked_add(st.wall_contacts, contacts)
        restitution = _tse_cumulative_restitution(st, report)
        _tse_check_wall_history(st, count, report, wall_totals..., restitution)
        history = st._tangential_history
        angular_history =
            history === nothing ? nothing :
            _TSETangentialHistory(st._ell, history.initial_angular_momentum)
        _tse_check_angular_history(st, count, angular, angular_history, report, restitution)
        wall_energy = _tse_wall_energy(first(wall_totals), restitution)
        sum(_tse_base_report(report).after) - st.initial_energy == sum(work) + wall_energy ||
            throw(ArgumentError("solid toroidal completed work ledger differs"))
        velocity = _tse_prepared_velocities(st, next, angular)
        return _tse_publish!(
            st,
            next,
            angular,
            velocity,
            old,
            time,
            count,
            h,
            st.time,
            st.initial_energy,
            work,
            wall_totals,
            report,
            restitution,
            angular_history,
        )
    finally
        st._busy[] = false
    end
end

step!(st::ToroidalSolidElectrostaticPIC, dt::Real) = step!(st, st.owners, dt)

"Grounded electrostatic energy, canonical axial momentum and wall receipts."
function toroidal_solid_diagnostics(
    st::ToroidalSolidElectrostaticPIC,
    species::AbstractVector = st.owners,
)
    _tse_acquire(st)
    try
        phase = _tse_ready(st, species)
        absorption = st._absorption
        slots = _tse_absorption_slots(absorption)
        angular_momentum = _tse_angular_momentum(st, st._ell, slots)
        kinetic = _tse_kinetic(st, phase.motion, st._ell, slots)
        result = (
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            charge = sum(phase.charge),
            angular_momentum = angular_momentum,
            kinetic_energy = kinetic,
            electrostatic_energy = phase.field.energy,
            cartesian_kinetic_rounding = _kinetic_energy_rational(st.owners) - kinetic,
            initial_energy = st.initial_energy,
            cumulative_work = NamedTuple{(
                :ideal_kick,
                :kick_rounding,
                :drift_rounding,
                :field_change,
            )}(
                st.cumulative_work,
            ),
            cumulative_energy_change = sum(st.cumulative_work) + _tse_total_wall_energy(
                st.cumulative_wall_rounding,
                st._restitution,
                absorption,
            ),
            field = phase.field,
            last_report = st.last_report,
        )
        if _tse_reflects(st)
            result = merge(result, (; st.wall_contacts, st.cumulative_wall_rounding))
        end
        if st._thermal_wall !== nothing
            total = st._restitution::Vector{_TSETangentialFacet}
            latest = st.last_report
            latest isa Union{Nothing,_TSEThermalStepReport,_TSEThermoCollectorStepReport} ||
                throw(ArgumentError("solid toroidal thermal diagnostic needs a thermal receipt"))
            initial_angular_momentum =
                absorption === nothing ?
                (st._tangential_history::_TSETangentialHistory).initial_angular_momentum :
                absorption.initial_angular_momentum
            collector_torque =
                absorption === nothing ? zero(_CompositeQ) :
                _tse_absorption_torque(absorption.facets)
            result = merge(
                result,
                (;
                    thermal_wall = (
                        temperature = st._thermal_wall.temperature,
                        last = latest === nothing ? nothing : latest.restitution,
                        contacts = _tse_thermal_contacts(latest),
                        cumulative = total,
                    ),
                    initial_angular_momentum,
                    axial_angular_impulse = collector_torque + _tse_wall_angular_impulse(total),
                ),
            )
        elseif st._restitution !== nothing
            latest = st.last_report === nothing ? nothing : st.last_report.restitution
            result = merge(
                result,
                (;
                    restitution = (
                        coefficient = st.normal_restitution,
                        last = latest,
                        cumulative = st._restitution,
                    ),
                ),
            )
        end
        if _tse_has_tangential(st)
            history = st._tangential_history::_TSETangentialHistory
            result = merge(
                result,
                (;
                    st.tangential_restitution,
                    history.initial_angular_momentum,
                    axial_angular_impulse = _tse_wall_angular_impulse(
                        st._restitution::Vector{_TSETangentialFacet},
                    ),
                ),
            )
        end
        absorption === nothing || (
            result = merge(
                result,
                (absorption = _tse_absorption_diagnostics(st, phase, absorption),),
            )
        )
        return deepcopy(result)
    finally
        st._busy[] = false
    end
end

include("toroidal_solid_absorbing.jl")
include("toroidal_solid_thermo_collector.jl")
