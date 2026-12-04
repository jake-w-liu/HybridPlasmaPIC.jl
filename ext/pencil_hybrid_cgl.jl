const _PencilCGLLedger = NamedTuple{
    (
        :pressure_energy_change,
        :strain_work,
        :represented_stress_work,
        :force_work,
        :pressure_rate_work,
        :rk_defect,
    ),
    NTuple{6,_PencilPressureQ},
}
const _PencilCGLHistory = NamedTuple{
    (:initial_energy, :last, :cumulative),
    Tuple{_PencilPressureQ,_PencilCGLLedger,_PencilCGLLedger},
}

struct _PencilCGLPressure{R}
    ue::NTuple{3,R}
    divergence::R
    stage::NTuple{2,R}
    rates::NTuple{4,NTuple{2,R}}
    inverse_B2::Array{_PencilPressureQ,3}
    compression::Array{_PencilPressureQ,3}
    aligned::Array{_PencilPressureQ,3}
    history::Ref{Union{Nothing,_PencilCGLHistory}}
end

function _pencil_hybrid_pressure_workspace(g, ::HybridPlasmaPIC.EvolvingCGLElectrons, η, ::Nothing)
    field() = HybridPlasmaPIC.distributed_field(g)
    pair() = (field(), field())
    stage = pair()
    dims = size(parent(stage[1]))
    exact() = Array{_PencilPressureQ}(undef, dims)
    return _PencilCGLPressure(
        ntuple(_ -> field(), 3),
        field(),
        stage,
        ntuple(_ -> pair(), 4),
        exact(),
        exact(),
        exact(),
        Ref{Union{Nothing,_PencilCGLHistory}}(nothing),
    )
end

_pencil_hybrid_closure_config(c::HybridPlasmaPIC.EvolvingCGLElectrons) = (minimum_B = c.minimum_B,)
_pencil_hybrid_pressure_fields(::_PencilCGLPressure, f) = (f.pe, f.cgl_dp)
_pencil_hybrid_pressure_force(::_PencilCGLPressure, f) = f.pforce
_pencil_pressure_stage(w::_PencilCGLPressure) = w.stage
_pencil_pressure_rates(w::_PencilCGLPressure) = w.rates
_pencil_pressure_arrays(w::_PencilCGLPressure) =
    (w.ue..., w.divergence, w.stage..., Iterators.flatten(w.rates)...)
_pencil_pressure_metadata(w::_PencilCGLPressure) = (w.inverse_B2, w.compression, w.aligned)

function _pencil_pressure_storage(w::_PencilCGLPressure)
    dims = size(parent(w.stage[1]))
    all(a -> size(a) == dims, _pencil_pressure_metadata(w)) ||
        throw(DimensionMismatch("distributed gyrotropic exact work must match its physical pencil"))
    return nothing
end

function _pencil_hybrid_pressure_state(::_PencilCGLPressure, pressure)
    for p in pressure
        all(x -> isfinite(x) && x > 0, parent(p)) || throw(
            ArgumentError("distributed gyrotropic pressures must be finite and strictly positive"),
        )
    end
    return nothing
end

function _pencil_cgl_magnetic!(B, closure, inverse = nothing)
    _finite_vector_magnitude(B)
    magnetic = map(parent, B)
    limit = HybridPlasmaPIC._exact_rational(closure.minimum_B)^2
    for I in eachindex(magnetic...)
        B2 = HybridPlasmaPIC._gyrotropic_B2(magnetic, I)
        B2 >= limit ||
            throw(ArgumentError("distributed gyrotropic magnetic magnitude is below minimum_B"))
        inverse === nothing || (inverse[I] = inv(B2))
    end
    return nothing
end

_pencil_hybrid_pressure_magnetic(::_PencilCGLPressure, B, closure) =
    _pencil_cgl_magnetic!(B, closure)

function _pencil_cgl_tensor_force!(
    model::DistributedHybrid{T},
    w,
    B,
    pressure,
    context;
    strain = false,
) where {T}
    f, g = model._candidate, model.g
    comm = g.fft.comm
    Q = HybridPlasmaPIC._exact_rational
    magnetic = map(parent, B)
    perp, parallel = map(parent, pressure)
    row = map(parent, model._lapJ)
    gradient = map(parent, f.gradp)
    compression, aligned, inverse = w.compression, w.aligned, w.inverse_B2
    represented = zero(_PencilPressureQ)
    HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "gyrotropic pressure and magnetic admission",
    ) do
        _pencil_hybrid_pressure_state(w, pressure)
        _pencil_cgl_magnetic!(B, model.physics.closure, inverse)
        if strain
            fill!(compression, zero(_PencilPressureQ))
            fill!(aligned, zero(_PencilPressureQ))
        end
    end
    for c = 1:3
        if strain
            SpectralOperators.gradient!(f.gradp, w.ue[c], g)
        end
        represented +=
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "gyrotropic stress row") do
                strain && _finite_vector_magnitude(f.gradp)
                work = zero(_PencilPressureQ)
                for I in eachindex(perp, parallel)
                    pc, pp = Q(perp[I]), Q(parallel[I])
                    direction = Q(magnetic[c][I]) * inverse[I]
                    for d = 1:3
                        projector = direction * Q(magnetic[d][I])
                        stress = HybridPlasmaPIC._gyrotropic_stress(pc, pp, projector, c == d, T)
                        row[d][I] = stress
                        if strain
                            derivative = Q(gradient[d][I])
                            c == d && (compression[I] += derivative)
                            aligned[I] += projector * derivative
                            work -= Q(stress) * derivative
                        end
                    end
                end
                work
            end
        SpectralOperators.divergence!(f.pforce[c], model._lapJ, g)
    end
    return represented
end

function _pencil_hybrid_prepare_pressure_force!(w::_PencilCGLPressure, model, B, context)
    _pencil_cgl_tensor_force!(
        model,
        w,
        B,
        _pencil_hybrid_pressure_fields(w, model._candidate),
        context,
    )
    return nothing
end

function _pencil_cgl_pressure_rate!(
    out,
    pressure,
    model::DistributedHybrid{T},
    w,
    parallel::Bool,
    context,
) where {T}
    g = model.g
    Q = HybridPlasmaPIC._exact_rational
    base = parent(pressure)
    flux, ue = map(parent, model._lapJ), map(parent, w.ue)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "gyrotropic pressure flux") do
        for I in eachindex(base)
            p = Q(base[I])
            for c = 1:3
                flux[c][I] = HybridPlasmaPIC._from_exact(T, p * Q(ue[c][I]))
            end
        end
        _finite_vector_magnitude(model._lapJ)
    end
    SpectralOperators.divergence!(w.divergence, model._lapJ, g)
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "gyrotropic pressure rate") do
        _finite_magnitude(w.divergence)
        divflux, rate = parent(w.divergence), parent(out)
        total = zero(_PencilPressureQ)
        for I in eachindex(base)
            strain = parallel ? 2 * w.aligned[I] : w.compression[I] - w.aligned[I]
            value = HybridPlasmaPIC._from_exact(T, -Q(divflux[I]) - Q(base[I]) * strain)
            isfinite(value) || throw(
                ArgumentError("represented distributed gyrotropic pressure rate must be finite"),
            )
            rate[I] = value
            total += Q(value)
        end
        total
    end
end

function _pencil_hybrid_coupled_rhs!(
    w::_PencilCGLPressure,
    model::DistributedHybrid{T},
    outB,
    B,
    outp,
    p,
    context,
) where {T}
    f, g = model._candidate, model.g
    comm = g.fft.comm
    Q = HybridPlasmaPIC._exact_rational
    SpectralOperators.curl!(f.J, B, g)
    ue, ui, current = map(parent, w.ue), map(parent, f.ui), map(parent, f.J)
    ninv = parent(f.ninv)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "gyrotropic electron velocity") do
        _finite_vector_magnitude(f.J)
        for I in eachindex(ninv)
            inverse = Q(ninv[I])
            for c = 1:3
                ue[c][I] = HybridPlasmaPIC._from_exact(T, Q(ui[c][I]) - Q(current[c][I]) * inverse)
            end
        end
        _finite_vector_magnitude(w.ue)
    end
    represented = _pencil_cgl_tensor_force!(model, w, B, p, context; strain = true)
    _pencil_hybrid_rhs!(outB, B, model, context; prepared = true)
    rperp = _pencil_cgl_pressure_rate!(outp[1], p[1], model, w, false, context)
    rparallel = _pencil_cgl_pressure_rate!(outp[2], p[2], model, w, true, context)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "gyrotropic work") do
        perp, parallel = map(parent, p)
        pforce = map(parent, f.pforce)
        strain = force = zero(_PencilPressureQ)
        for I in eachindex(perp, parallel)
            pc = Q(perp[I])
            strain -= pc * w.compression[I] + (Q(parallel[I]) - pc) * w.aligned[I]
            for c = 1:3
                force += Q(ue[c][I]) * Q(pforce[c][I])
            end
        end
        volume = prod(Q, g.dx)
        (volume * strain, volume * represented, volume * force, volume * (rperp + rparallel / 2))
    end
end

function _pencil_pressure_energy(model, stored::NTuple{2,AbstractArray})
    Q = HybridPlasmaPIC._exact_rational
    perp, parallel = map(HybridPlasmaPIC._exact_float_sum, stored)
    return prod(Q, model.g.dx) * (perp + parallel / 2)
end

_pencil_pressure_local_work(::_PencilCGLPressure) = ntuple(_ -> zero(_PencilPressureQ), 4)
_pencil_stage_pressure_ledger(::_PencilCGLPressure, change, strain, represented, force, rate) =
    _PencilCGLLedger((change, strain, represented, force, rate, change - rate))

function _pencil_check_cgl_history(history, step, energy = nothing)
    history isa _PencilCGLHistory &&
        isfinite(history.initial_energy) &&
        history.initial_energy > 0 ||
        throw(ArgumentError("invalid distributed gyrotropic initial energy"))
    for ledger in (history.last, history.cumulative)
        all(isfinite, ledger) &&
            ledger.pressure_energy_change == ledger.pressure_rate_work + ledger.rk_defect ||
            throw(ArgumentError("invalid distributed gyrotropic work receipt"))
        step == 0 &&
            !all(iszero, ledger) &&
            throw(ArgumentError("unadvanced distributed gyrotropic history must be zero"))
    end
    step == 1 &&
        history.last != history.cumulative &&
        throw(ArgumentError("first distributed gyrotropic receipt must equal cumulative history"))
    expected = history.initial_energy + history.cumulative.pressure_energy_change
    expected > 0 && (energy === nothing || energy == expected) ||
        throw(ArgumentError("distributed gyrotropic pressures differ from their energy history"))
    return nothing
end

_pencil_check_pressure_history(::_PencilCGLPressure, history, step, energy = nothing) =
    _pencil_check_cgl_history(history, step, energy)
_pencil_hybrid_thermal(w::_PencilCGLPressure) = w.history[]
_pencil_hybrid_validate_thermal(w::_PencilCGLPressure, step) =
    _pencil_check_cgl_history(w.history[], step)

function _pencil_publish_pressure!(w::_PencilCGLPressure, history::_PencilCGLHistory)
    w.history[] = history
    return nothing
end

"""
    gyrotropic_electron_pressures(model::DistributedHybrid)

Return the owned perpendicular and parallel pressure pencils. Seed both with
finite positive values before initialization. Their identities survive
stepping and restart.
"""
function HybridPlasmaPIC.gyrotropic_electron_pressures(model::DistributedHybrid)
    model._pressure isa _PencilCGLPressure ||
        throw(ArgumentError("distributed gyrotropic pressure state requires EvolvingCGLElectrons"))
    return (perpendicular = model.fields.pe, parallel = model.fields.cgl_dp)
end

"""
    gyrotropic_electron_diagnostics(model::DistributedHybrid)

Collectively return exact electron internal energy with detached work
receipts for the frozen-ion RK subcycles.
"""
function HybridPlasmaPIC.gyrotropic_electron_diagnostics(model::DistributedHybrid)
    context = "Distributed gyrotropic electron diagnostics"
    _pencil_hybrid_agreement(model, model.owners, context)
    w = model._pressure
    w isa _PencilCGLPressure ||
        throw(ArgumentError("distributed gyrotropic diagnostics require EvolvingCGLElectrons"))
    stored = _pencil_hybrid_stored_pressure(model, model.fields)
    energy = _pencil_global_pressure_energy(model, stored, context)
    return HybridPlasmaPIC._mpi_collective_stage(
        model.g.fft.comm,
        context,
        "gyrotropic diagnostics",
    ) do
        _pencil_check_cgl_history(w.history[], model.step[], energy)
        history = deepcopy(w.history[])
        last = history.last
        (
            internal_energy = energy,
            history = history,
            last_stress_rounding_defect = last.represented_stress_work - last.strain_work,
            last_force_duality_defect = last.force_work - last.represented_stress_work,
            last_pressure_spatial_defect = last.pressure_rate_work - last.strain_work,
        )
    end
end
