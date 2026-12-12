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
const _AOHIonWork = @NamedTuple{
    kinetic_change::_AOHQ,
    electric_work::_AOHQ,
    wall_impulse::NTuple{2,_AOHQ},
}
const _AOHReport = @NamedTuple{field::_AOHFieldWork, ions::_AOHIonWork}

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

_aoh_motion(n) =
    _AOHMotion(_ch_float(n), _ch_vector3(n), _ch_vector3(n), _ch_vector3(n),
               ntuple(_ -> _ch_float(n), 4), ntuple(_ -> _ch_float(n), 4))
_aoh_motion_arrays(w::_AOHMotion) = (w.x, w.v..., w.Ep..., w.Bp..., w.scales..., w.work...)

struct _AOHWork
    raw::NTuple{4,_CHF}
    trial::_AOHVector
    E::_AOHVector
    J::_AOHVector
    rates::NTuple{4,_AOHVector}
    receipt::NTuple{6,_CHF}
end

_aoh_work(n) = _AOHWork(
    ntuple(_ -> _ch_float(n), 4), _ch_vector3(n), _ch_vector3(n), _ch_vector3(n),
    ntuple(_ -> _ch_vector3(n), 4), ntuple(_ -> _ch_float(n), 6),
)
_aoh_work_arrays(w::_AOHWork) =
    (w.raw..., w.trial..., w.E..., w.J..., Iterators.flatten(w.rates)..., w.receipt...)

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
end

function _aoh_zero_report()
    z = zero(_AOHQ)
    return (
        field = _AOHFieldWork((z, z, z, (z, z), z, z, z, z)),
        ions = _AOHIonWork((z, z, (z, z))),
    )
end

_aoh_add_value(a, b) = a + b
_aoh_add_value(a::Tuple, b::Tuple) = map(+, a, b)
_aoh_add(a::S, b::S) where {S<:Union{_AOHFieldWork,_AOHIonWork}} =
    S(map(_aoh_add_value, values(a), values(b)))

_aoh_acquire(st) = Threads.atomic_cas!(st.busy, false, true) == false ||
    throw(ArgumentError("CUDA axial Open Hall already has an active operation"))
_aoh_release(st) = (Threads.atomic_xchg!(st.busy, false); nothing)
_aoh_scope(f, st) = _ch_scope(f, st.context, st.stream)

function _aoh_owned(st)
    arrays = Any[
        _ch_field_arrays(st.fields)..., _ch_field_arrays(st.candidate)...,
        _ch_field_arrays(st.opening)..., _aoh_work_arrays(st.work)..., st.status,
    ]
    for (ps, motion, orbit) in zip(st.species, st.motion, st.opening_ions)
        append!(arrays, (orbit.x, orbit.v...))
        append!(arrays, _ch_particle_leaves(ps))
        append!(arrays, _aoh_motion_arrays(motion))
    end
    return arrays
end

function _aoh_admit(st, species; ready = true)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA axial Open Hall requires nearest rounding and gradual underflow"))
    ready && !st.initialized && throw(ArgumentError("initialize CUDA axial Open Hall before stepping"))
    count_species = length(st.config.counts)
    axes(species, 1) == Base.OneTo(count_species) &&
        all(a -> length(a) == count_species, (st.species, st.motion, st.binding, st.factors, st.opening_ions)) ||
        throw(ArgumentError("CUDA axial Open Hall requires its ordered populations and private workspaces"))
    _ch_leaf(st.status, 3, st.context, st.device)
    _ch_independent(_aoh_owned(st))
    live_counts = _aoh_population_counts(st.config, st.step)
    opening_counts = _aoh_population_counts(st.config, max(0, st.step - 1))
    reservoirs = _aoh_reservoirs(st.config)
    for s in eachindex(species)
        ps = species[s]
        ps === st.species[s] && isequal((ps.q, ps.m), st.config.scalars[s]) ||
            throw(ArgumentError("CUDA axial Open Hall particle owners and original factors are fixed"))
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
        _ch_launch!(st, "axial particles", _aoh_particle_values!, count, ps.x[1], ps.v, ps.weight, st.config.L)
        if reservoirs !== nothing
            _ch_launch!(st, "axial reservoir seed IDs", _aoh_seed_id!, st.config.counts[s], ps.id, UInt64(s - 1))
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
