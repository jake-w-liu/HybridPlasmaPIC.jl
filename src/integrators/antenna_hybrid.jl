const _AntennaWorkQ = Rational{BigInt}
const _AntennaHybridWork =
    @NamedTuple{energy_before::_AntennaWorkQ, energy_after::_AntennaWorkQ,
                previous::_AntennaWorkQ, total::_AntennaWorkQ}

function _empty_antenna_work()
    z = zero(_AntennaWorkQ)
    return (energy_before = z, energy_after = z, previous = z, total = z)
end

"""
    AntennaHybridStepper(g, model, E_ant; shape=CIC())

Drive a periodic `HybridStepper` with a fixed spatial electric antenna profile.
The profile is an owned copy of three finite grid arrays. Supports CPU Float32
and Float64 grids with ideal `EvolvingElectrons`. Load the physical seed fields
through `state.inner.fields`, then call `init!(state, ions)`.

Each positive step applies `B -= dt * curl(E_ant)` once, after advancing the
source-free magnetic field and electron pressure and before recomputing the
carried electric field. This is a first-order source split. It changes the
magnetic field directly and acts on particles through the self-consistent
subsequent evolution. The signed work is the magnetic energy change of just
that source operation, in normalized hybrid units. The external reservoir has
an equal opposite change. See [`antenna_work`](@ref).
"""
struct AntennaHybridStepper{D,T,S<:HybridStepper{D,T}}
    inner::S
    _profile::NTuple{3,Array{T,D}}
    _scratch::NTuple{3,Array{T,D}}
    _active::Bool
    _work::Base.RefValue{Union{Nothing,_AntennaHybridWork}}
    _pending::Base.RefValue{_AntennaHybridWork}
    _busy::Threads.Atomic{Bool}
end

function AntennaHybridStepper(
    g::FourierGrid{D,T},
    model::HybridModel,
    E_ant::NTuple{3,Array{T,D}};
    shape::ShapeFunction = CIC(),
) where {D,T}
    T in (Float32, Float64) || throw(ArgumentError("antenna hybrid requires Float32 or Float64"))
    model.closure isa EvolvingElectrons ||
        throw(ArgumentError("antenna hybrid requires ideal EvolvingElectrons"))
    shape isa Union{NGP,CIC,TSC} ||
        throw(ArgumentError("unsupported antenna hybrid particle shape"))
    for a in E_ant
        size(a) == g.n || throw(DimensionMismatch("antenna profile must match the Fourier grid"))
        all(isfinite, a) || throw(ArgumentError("antenna profile must be finite"))
    end
    inner = HybridStepper(g, model, shape, 0)
    profile = map(copy, E_ant)
    return AntennaHybridStepper(
        inner,
        profile,
        map(similar, profile),
        any(a -> any(!iszero, a), profile),
        Ref{Union{Nothing,_AntennaHybridWork}}(nothing),
        Ref(_empty_antenna_work()),
        Threads.Atomic{Bool}(false),
    )
end

function _acquire_antenna_hybrid!(st::AntennaHybridStepper)
    Threads.atomic_cas!(st._busy, false, true) &&
        throw(ArgumentError("antenna hybrid already has an active operation"))
    return nothing
end

function _antenna_hybrid_storage(st::AntennaHybridStepper, particles)
    fields = _hybrid_field_state(st.inner.fields)
    arrays = Tuple(a for v in values(fields) for a in (v isa Tuple ? v : (v,)))
    private = (st._profile..., st._scratch...)
    for (i, a) in enumerate(arrays)
        for b in (arrays[1:(i-1)]..., private...)
            _particle_arrays_mightalias(a, b) &&
                throw(ArgumentError("antenna hybrid field and source storage must be independent"))
        end
    end
    for ps in _pressure_populations(particles)
        _require_particle_ordinary_stores(ps, "antenna hybrid")
        for a in (arrays..., private...)
            _mightalias_particle_storage(a, ps) &&
                throw(ArgumentError("antenna hybrid fields and source must not alias particles"))
        end
    end
    return nothing
end

function init!(st::AntennaHybridStepper{D,T}, particles::_HybridPopulations{D,T}) where {D,T}
    _acquire_antenna_hybrid!(st)
    try
        _antenna_hybrid_storage(st, particles)
        work = _empty_antenna_work()
        init!(st.inner, particles)
        st._work[] = work
        return st
    finally
        st._busy[] = false
    end
end

_antenna_magnetic_energy(B, g) = _field_square_sum_exact(B) * prod(_exact_rational, g.dx) / 2

function _apply_hybrid_source!(st::AntennaHybridStepper, particles, dt)
    inner = st.inner
    B = inner.fields.B
    old = st._work[]::_AntennaHybridWork
    before = _antenna_magnetic_energy(B, inner.g)
    apply_antenna!(B, st._profile, dt, inner.g; work = st._scratch)
    after = _antenna_magnetic_energy(B, inner.g)
    st._pending[] = (
        energy_before = before,
        energy_after = after,
        previous = old.total,
        total = old.total + (after - before),
    )
    return nothing
end

function step!(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
    dt::Real;
    NB::Integer = 1,
) where {D,T}
    h = _validated_step_dt(T, dt, NB; min_NB = 1, name = "antenna hybrid step!")
    iszero(h) && !iszero(dt) &&
        throw(ArgumentError("nonzero antenna hybrid dt must survive conversion"))
    iszero(h) && return st
    _acquire_antenna_hybrid!(st)
    try
        st._work[] === nothing && throw(ArgumentError("initialize antenna hybrid before stepping"))
        _antenna_hybrid_storage(st, particles)
        source = st._active ? st : nothing
        _step_hybrid!(st.inner, particles, h, NB, source)
        st._active && (st._work[] = st._pending[])
        return st
    finally
        st._busy[] = false
    end
end

"""
    antenna_work(st::AntennaHybridStepper)

Return the last and cumulative signed antenna work delivered to the magnetic
field, the cumulative external reservoir change, and the source time and step
count. Energy values are exact rationals of stored fields and cell widths.
Positive work adds magnetic energy and debits the external reservoir.
"""
function antenna_work(st::AntennaHybridStepper)
    _acquire_antenna_hybrid!(st)
    try
        work = st._work[]
        work === nothing && throw(ArgumentError("initialize antenna hybrid before observing work"))
        return (
            last = work.energy_after - work.energy_before,
            total = deepcopy(work.total),
            reservoir_change = -work.total,
            time = st.inner.time[],
            steps = st.inner.step[],
        )
    finally
        st._busy[] = false
    end
end
