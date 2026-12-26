const _AOHQ = Rational{BigInt}
const _AOHVector = NTuple{3,_CHF}
const _AOHFieldWork = @NamedTuple{
    magnetic_change::_AOHQ,
    raw_power::_AOHQ,
    current_work::_AOHQ,
    poynting::NTuple{2,_AOHQ},
    sat_work::_AOHQ,
    assembly_work::_AOHQ,
    sbp_defect::_AOHQ,
    time_defect::_AOHQ,
}
const _AOHIonWork =
    @NamedTuple{kinetic_change::_AOHQ, electric_work::_AOHQ, wall_impulse::NTuple{2,_AOHQ}}
const _AOHGuideHallWork = @NamedTuple{
    raw_power::_AOHQ,
    boundary_work::_AOHQ,
    current_work::_AOHQ,
    poynting::NTuple{2,_AOHQ},
    sbp_defect::_AOHQ,
}
const _AOHGuideFieldWork = NamedTuple{
    (fieldnames(_AOHFieldWork)..., :hall),
    Tuple{fieldtypes(_AOHFieldWork)...,_AOHGuideHallWork},
}
const _AOHBaseReport = @NamedTuple{field::_AOHFieldWork, ions::_AOHIonWork}
const _AOHGuideReport = @NamedTuple{field::_AOHGuideFieldWork, ions::_AOHIonWork}
const _AOHReport = Union{_AOHBaseReport,_AOHGuideReport}

const _AOHInt = CUDA.CuArray{Int32,1,CUDA.DeviceMemory}
const _AOHMetadata = @NamedTuple{weight::_CHF, id::_CHI, tag::_CHT}
const _AOHExchange = @NamedTuple{
    count::Int,
    weight::_AOHQ,
    mass::_AOHQ,
    charge::_AOHQ,
    momentum::NTuple{3,_AOHQ},
    kinetic::_AOHQ,
}
const _AOHExits = Vector{NTuple{2,_AOHExchange}}
const _AOHFluxHistory =
    @NamedTuple{exits::_AOHExits, kicked::NTuple{3,_AOHQ}, balance::_AOHExchange}
const _AOHFluxLatest =
    @NamedTuple{before::Vector{_AOHExchange}, after::Vector{_AOHExchange}, loss::_AOHFluxHistory}
const _AOHFluxLedger = @NamedTuple{
    initial::Vector{_AOHExchange},
    latest::Union{Nothing,_AOHFluxLatest},
    cumulative::_AOHFluxHistory,
}

struct _AOHFluxWork
    side::_AOHInt
    mask::_AOHInt
    prefix::_AOHInt
    moments::NTuple{5,_CHF}
    kick::_AOHVector
end

_aoh_flux_work(n) = _AOHFluxWork(
    _AOHInt(undef, n),
    _AOHInt(undef, n),
    _AOHInt(undef, n),
    ntuple(_ -> _ch_float(n), 5),
    _ch_vector3(n),
)
_aoh_flux_arrays(w) = (w.side, w.mask, w.prefix, w.moments..., w.kick...)

struct _AOHFluxState
    work::Vector{_AOHFluxWork}
    metadata::Vector{Union{Nothing,_AOHMetadata}}
    ledger::Union{Nothing,_AOHFluxLedger}
end

# Keep independent accepted-opening and proposal arrays. A later failed
# step may overwrite the proposal, never the latest replay operands.
struct _AOHOrbit
    x::_CHF
    v::_AOHVector
end

_aoh_orbit(n) = _AOHOrbit(_ch_float(n), _ch_vector3(n))

struct _AOHMotion
    x::_CHF
    v::_AOHVector
    Ep::_AOHVector
    Bp::_AOHVector
    scales::NTuple{4,_CHF}
    work::NTuple{4,_CHF}
end

_aoh_motion(n) = _AOHMotion(
    _ch_float(n),
    _ch_vector3(n),
    _ch_vector3(n),
    _ch_vector3(n),
    ntuple(_ -> _ch_float(n), 4),
    ntuple(_ -> _ch_float(n), 4),
)
_aoh_motion_arrays(w::_AOHMotion) = (w.x, w.v..., w.Ep..., w.Bp..., w.scales..., w.work...)

const _AOHGuideWork = @NamedTuple{alpha::_CHF, hall::NTuple{2,_CHF}, receipt::NTuple{5,_CHF}}

struct _AOHWork
    raw::NTuple{4,_CHF}
    trial::_AOHVector
    E::_AOHVector
    J::_AOHVector
    rates::NTuple{4,_AOHVector}
    receipt::NTuple{6,_CHF}
    guide::Union{Nothing,_AOHGuideWork}
end

function _aoh_work(n, policy)
    guide =
        policy === nothing ? nothing :
        (
            alpha = _ch_float(n),
            hall = ntuple(_ -> _ch_float(n), 2),
            receipt = ntuple(_ -> _ch_float(n), 5),
        )
    return _AOHWork(
        ntuple(_ -> _ch_float(n), 4),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_vector3(n),
        ntuple(_ -> _ch_vector3(n), 4),
        ntuple(_ -> _ch_float(n), 6),
        guide,
    )
end

function _aoh_work_arrays(w::_AOHWork)
    base = (w.raw..., w.trial..., w.E..., w.J..., Iterators.flatten(w.rates)..., w.receipt...)
    g = w.guide
    return g === nothing ? base : (base..., g.alpha, g.hall..., g.receipt...)
end

mutable struct _ResidentCUDAAxialOpenHall{C} <: _CH.CUDAAxialOpenHall
    const config::C
    const species::Vector{_CHParticle}
    const factors::Vector{_CH._BorisSpeciesFactors{Float64}}
    const work::_AOHWork
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    fields::_CUDAHybridFields
    candidate::_CUDAHybridFields
    opening::_CUDAHybridFields
    opening_ions::Vector{_AOHOrbit}
    motion::Vector{_AOHMotion}
    binding::Vector{Tuple{_CHF,_CHF,_CHF,_CHF,_CHF,_CHI,_CHT}}
    initialized::Bool
    time::Float64
    step::Int
    last::Union{Nothing,_AOHReport}
    cumulative::_AOHReport
    flux::Union{Nothing,_AOHFluxState}
end

function _aoh_zero_report(config)
    z = zero(_AOHQ)
    base = _AOHFieldWork((z, z, z, (z, z), z, z, z, z))
    field =
        _aoh_guide(config) === nothing ? base :
        merge(base, (hall = _AOHGuideHallWork((z, z, z, (z, z), z)),))
    return (field = field, ions = _AOHIonWork((z, z, (z, z))))
end

_aoh_add_value(a, b) = a + b
_aoh_add_value(a::Tuple, b::Tuple) = map(+, a, b)
_aoh_add_value(a::_AOHGuideHallWork, b::_AOHGuideHallWork) = _aoh_add(a, b)
function _aoh_add(
    a::S,
    b::S,
) where {S<:Union{_AOHFieldWork,_AOHGuideFieldWork,_AOHGuideHallWork,_AOHIonWork,_AOHExchange}}
    return S(map(_aoh_add_value, values(a), values(b)))
end

_aoh_acquire(st) =
    Threads.atomic_cas!(st.busy, false, true) == false ||
    throw(ArgumentError("CUDA axial Open Hall already has an active operation"))
_aoh_release(st) = (Threads.atomic_xchg!(st.busy, false); nothing)
_aoh_scope(f, st) = _ch_scope(f, st.context, st.stream)

function _aoh_owned(st)
    arrays = Any[
        _ch_field_arrays(st.fields)...,
        _ch_field_arrays(st.candidate)...,
        _ch_field_arrays(st.opening)...,
        _aoh_work_arrays(st.work)...,
        st.status,
    ]
    for (ps, motion, orbit) in zip(st.species, st.motion, st.opening_ions)
        append!(arrays, (orbit.x, orbit.v...))
        append!(arrays, _ch_particle_leaves(ps))
        append!(arrays, _aoh_motion_arrays(motion))
    end
    flux = st.flux
    if flux !== nothing
        for (w, meta) in zip(flux.work, flux.metadata)
            append!(arrays, _aoh_flux_arrays(w))
            meta === nothing || append!(arrays, values(meta))
        end
    end
    return arrays
end

function _aoh_boundary_clock(st)
    st.step >= 0 &&
        iszero(st.step) == (st.last === nothing) &&
        isequal(st.time, _CH._fixed_step_replayed_time(st.config.dt, st.step)) ||
        throw(ArgumentError("CUDA axial Open Hall clock differs from its fixed step history"))
    return nothing
end

function _aoh_admit(st, species; ready = true)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA axial Open Hall requires nearest rounding and gradual underflow"))
    ready &&
        !st.initialized &&
        throw(ArgumentError("initialize CUDA axial Open Hall before stepping"))
    ready && _aoh_boundary_clock(st)
    count_species = length(st.config.counts)
    axes(species, 1) == Base.OneTo(count_species) && all(
        a -> length(a) == count_species,
        (st.species, st.motion, st.binding, st.factors, st.opening_ions),
    ) || throw(
        ArgumentError(
            "CUDA axial Open Hall requires its ordered populations and private workspaces",
        ),
    )
    (st.work.guide === nothing) == (_aoh_guide(st.config) === nothing) ||
        throw(ArgumentError("CUDA axial guide field workspaces differ from the configured policy"))
    _ch_leaf(st.status, 3, st.context, st.device)
    _ch_independent(_aoh_owned(st))
    flux = st.flux
    (flux !== nothing) == _aoh_has_outflow(st.config) ||
        throw(ArgumentError("CUDA axial outflow workspace policy differs"))
    if flux !== nothing
        length(flux.work) == length(flux.metadata) == count_species ||
            throw(ArgumentError("CUDA axial outflow population workspace differs"))
    end
    live_counts, opening_counts = _aoh_owned_counts(st, flux)
    reservoirs = _aoh_reservoirs(st.config)
    for s in eachindex(species)
        ps = species[s]
        ps === st.species[s] && isequal((ps.q, ps.m), st.config.scalars[s]) || throw(
            ArgumentError("CUDA axial Open Hall particle owners and original factors are fixed"),
        )
        factor = st.factors[s]
        isequal((factor.q, factor.m, factor.qm), (ps.q, ps.m, ps.q / ps.m)) ||
            throw(ArgumentError("CUDA axial Open Hall particle mover factors changed"))
        leaves = _ch_binding(ps)
        all(i -> leaves[i] === st.binding[s][i], eachindex(leaves)) ||
            throw(ArgumentError("CUDA axial Open Hall particle leaves changed"))
        count = live_counts[s]
        orbit = st.opening_ions[s]
        for a in (leaves..., _aoh_motion_arrays(st.motion[s])...)
            _ch_leaf(a, count, st.context, st.device)
        end
        for a in (orbit.x, orbit.v...)
            _ch_leaf(a, opening_counts[s], st.context, st.device)
        end
        _ch_launch!(
            st,
            "axial particles",
            _aoh_particle_values!,
            count,
            ps.x[1],
            ps.v,
            ps.weight,
            st.config.L,
        )
        if flux !== nothing
            # _AOHFluxWork fixes the leaf types, including signed Int32
            # side, mask and prefix vectors outside the hybrid leaf set.
            for a in _aoh_flux_arrays(flux.work[s])
                _ch_vector_binding(a, count, st.context, st.device)
            end
            for a in values(_aoh_open_metadata(flux.metadata[s], ps))
                _ch_leaf(a, opening_counts[s], st.context, st.device)
            end
        end
        if (reservoirs !== nothing && flux === nothing) || (flux !== nothing && st.step == 0)
            _ch_launch!(
                st,
                "axial open ion seed IDs",
                _aoh_seed_id!,
                st.config.counts[s],
                ps.id,
                UInt64(s - 1),
            )
        end
    end
    for fields in (st.fields, st.candidate, st.opening), a in _ch_field_arrays(fields)
        _ch_leaf(a, st.config.n, st.context, st.device)
    end
    for a in _aoh_work_arrays(st.work)
        _ch_leaf(a, st.config.n, st.context, st.device)
    end
    return nothing
end
