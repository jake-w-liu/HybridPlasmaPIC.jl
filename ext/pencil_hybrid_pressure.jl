# Rank-owned scalar pressure on the same pencils and RK stages as Hall induction.
const _PencilPressureQ = Rational{BigInt}
const _PencilPressureLedger = @NamedTuple{
    internal_change::_PencilPressureQ,
    compression_work::_PencilPressureQ,
    rate_work::_PencilPressureQ,
    spatial_defect::_PencilPressureQ,
    rk_defect::_PencilPressureQ,
}
const _PencilPressureHistory = @NamedTuple{
    initial_energy::_PencilPressureQ,
    last::_PencilPressureLedger,
    cumulative::_PencilPressureLedger,
}

struct _PencilHybridPressure{R}
    ue::NTuple{3,R}
    divergence::R
    stage::R
    rates::NTuple{4,R}
    history::Base.RefValue{Union{Nothing,_PencilPressureHistory}}
end

_pencil_hybrid_pressure_workspace(g, ::HybridPlasmaPIC.IsothermalElectrons) = nothing
function _pencil_hybrid_pressure_workspace(g, ::HybridPlasmaPIC.EvolvingElectrons)
    field() = HybridPlasmaPIC.distributed_field(g)
    return _PencilHybridPressure(
        ntuple(_ -> field(), 3), field(), field(), ntuple(_ -> field(), 4),
        Ref{Union{Nothing,_PencilPressureHistory}}(nothing),
    )
end

_pencil_hybrid_closure_config(c::HybridPlasmaPIC.IsothermalElectrons) = (Te = c.Te,)
_pencil_hybrid_closure_config(c::HybridPlasmaPIC.EvolvingElectrons) = (gamma = c.γ,)
_pencil_pressure_arrays(::Nothing) = ()
_pencil_pressure_arrays(w::_PencilHybridPressure) = (w.ue..., w.divergence, w.stage, w.rates...)
_pencil_pressure_rates(::Nothing) = (nothing, nothing, nothing, nothing)
_pencil_pressure_rates(w::_PencilHybridPressure) = w.rates
_pencil_hybrid_thermal(::Nothing) = nothing
_pencil_hybrid_thermal(w::_PencilHybridPressure) = w.history[]

_pencil_hybrid_pressure_state(::Nothing, pressure) = nothing
function _pencil_hybrid_pressure_state(::_PencilHybridPressure, pressure)
    all(p -> isfinite(p) && p >= 0, parent(pressure)) ||
        throw(ArgumentError("distributed evolving pressure must be finite and nonnegative"))
    return nothing
end

function _pencil_hybrid_coupled_rhs!(model, outB, B, outp, p, context)
    w = model._pressure
    w === nothing && return _pencil_hybrid_rhs!(outB, B, model, context)
    f, g = model._candidate, model.g
    comm = g.fft.comm
    SpectralOperators.gradient!(f.gradp, p, g)
    _pencil_hybrid_rhs!(outB, B, model, context)
    ue = map(parent, w.ue)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "electron velocity admission") do
        HybridPlasmaPIC.electron_velocity!(
            ue, map(parent, f.ui), map(parent, f.J), parent(f.n); nfloor = model.nfloor,
        )
        _finite_vector_magnitude(w.ue)
    end
    SpectralOperators.divergence!(w.divergence, w.ue, g)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "pressure rate and work") do
        Q = HybridPlasmaPIC._exact_rational
        base, out, divue = map(parent, (p, outp, w.divergence))
        gradient = map(parent, f.gradp)
        T = eltype(base)
        gamma = Q(model.physics.closure.γ)
        pressure_work = rate_work = zero(_PencilPressureQ)
        for I in eachindex(base, out, divue)
            pc, expansion = Q(base[I]), Q(divue[I])
            rate = HybridPlasmaPIC._electron_pressure_rate(
                (pc,),
                ntuple(c -> (Q(ue[c][I]),), 3),
                ntuple(c -> (Q(gradient[c][I]),), 3),
                (expansion,),
                gamma,
                1,
                Val(3),
            )
            value = HybridPlasmaPIC._from_exact(T, rate)
            isfinite(value) ||
                throw(ArgumentError("distributed pressure rate exceeds its represented range"))
            out[I] = value
            pressure_work -= pc * expansion
            rate_work += Q(value)
        end
        volume = prod(Q, g.dx)
        (volume * pressure_work, volume * rate_work / (gamma - 1))
    end
end

_pencil_pressure_local_work(::Nothing) = nothing
_pencil_pressure_local_work(::_PencilHybridPressure) = (zero(_PencilPressureQ), zero(_PencilPressureQ))
_pencil_pressure_add_work(::Nothing, ::Nothing) = nothing
_pencil_pressure_add_work(a, b) = map(+, a, b)

function _pencil_pressure_quadrature(h, stages)
    scale = HybridPlasmaPIC._exact_rational(h) / 6
    return ntuple(2) do k
        scale * (stages[1][k] + 2 * stages[2][k] + 2 * stages[3][k] + stages[4][k])
    end
end

function _pencil_pressure_energy(model, stored::AbstractArray)
    Q = HybridPlasmaPIC._exact_rational
    return HybridPlasmaPIC._exact_float_sum(stored) * prod(Q, model.g.dx) /
           (Q(model.physics.closure.γ) - 1)
end

function _pencil_global_pressure_energy(model, stored, context)
    return _pencil_exact_scalar_sum(
        model.g.fft.comm, context, "electron internal-energy preparation", "internal-energy accumulation",
    ) do
        _pencil_pressure_energy(model, stored)
    end
end

function _pencil_pressure_ledger(change, work, rate)
    return (
        internal_change = change,
        compression_work = work,
        rate_work = rate,
        spatial_defect = rate - work,
        rk_defect = change - rate,
    )
end

function _pencil_check_pressure_history(history, step, energy = nothing)
    history isa _PencilPressureHistory && isfinite(history.initial_energy) &&
        history.initial_energy >= 0 ||
        throw(ArgumentError("distributed evolving pressure requires its exact thermal history"))
    for ledger in (history.last, history.cumulative)
        all(isfinite, ledger) && ledger.rate_work == ledger.compression_work + ledger.spatial_defect &&
            ledger.internal_change == ledger.rate_work + ledger.rk_defect ||
            throw(ArgumentError("distributed hybrid thermal work identity differs"))
        step == 0 && !all(iszero, ledger) &&
            throw(ArgumentError("unadvanced distributed thermal history must be zero"))
    end
    step == 1 && history.last != history.cumulative &&
        throw(ArgumentError("first distributed thermal receipt must equal the cumulative history"))
    expected = history.initial_energy + history.cumulative.internal_change
    expected >= 0 && (energy === nothing || energy == expected) ||
        throw(ArgumentError("distributed stored pressure differs from its thermal history"))
    return nothing
end

_pencil_hybrid_validate_thermal(::Nothing, step) = nothing
_pencil_hybrid_validate_thermal(w::_PencilHybridPressure, step) =
    _pencil_check_pressure_history(w.history[], step)
_pencil_publish_pressure!(::Nothing, ::Nothing) = nothing
_pencil_publish_pressure!(w::_PencilHybridPressure, history::_PencilPressureHistory) =
    (w.history[] = history; nothing)

function _pencil_initial_pressure_history(model, context)
    model._pressure === nothing && return nothing
    energy = _pencil_global_pressure_energy(model, parent(model._candidate.pe), context)
    return HybridPlasmaPIC._mpi_collective_stage(model.g.fft.comm, context, "initial thermal phase") do
        z = zero(_PencilPressureQ)
        receipt = _pencil_pressure_ledger(z, z, z)
        history = (initial_energy = energy, last = receipt, cumulative = receipt)
        _pencil_check_pressure_history(history, 0, energy)
        history
    end
end

function _pencil_step_pressure_history(model, local_work, step, context)
    w = model._pressure
    w === nothing && return nothing
    comm = model.g.fft.comm
    sums = _pencil_exact_sum(
        comm, context, "thermal work preparation", "thermal work accumulation",
        ntuple(_ -> zero(_PencilPressureQ), 4), (a, b) -> map(+, a, b),
    ) do
        before = _pencil_pressure_energy(model, parent(model.fields.pe))
        after = _pencil_pressure_energy(model, parent(model._candidate.pe))
        (before, after, local_work...)
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "completed thermal history") do
        before, after, work, rate = sums
        old = w.history[]
        _pencil_check_pressure_history(old, step - 1, before)
        last = _pencil_pressure_ledger(after - before, work, rate)
        cumulative = NamedTuple{keys(last)}(map(+, values(old.cumulative), values(last)))
        history = (initial_energy = old.initial_energy, last = last, cumulative = cumulative)
        _pencil_check_pressure_history(history, step, after)
        history
    end
end

function _pencil_hybrid_electron_energy(model::DistributedHybrid{T}, mechanical, context) where {T}
    w = model._pressure
    w === nothing && return _pencil_hybrid_free_energy(model, mechanical, context)
    energy = _pencil_global_pressure_energy(model, parent(model.fields.pe), context)
    return HybridPlasmaPIC._mpi_collective_stage(model.g.fft.comm, context, "electron energy publication") do
        _pencil_check_pressure_history(w.history[], model.step[], energy)
        HybridPlasmaPIC._from_exact(T, energy), HybridPlasmaPIC._from_exact(T, mechanical + energy)
    end
end

function _pencil_validate_saved_pressure(model, stored, history, step, context)
    model._pressure === nothing && return nothing
    global_energy = _pencil_global_pressure_energy(model, stored, context)
    return HybridPlasmaPIC._mpi_collective_stage(model.g.fft.comm, context, "carried thermal history") do
        _pencil_check_pressure_history(history, step, global_energy)
    end
end
