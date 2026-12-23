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

mutable struct _PencilCGLPressure{R} <: _PencilElectronPressure
    const ue::NTuple{3,R}
    const divergence::R
    const stage::NTuple{2,R}
    const rates::NTuple{4,NTuple{2,R}}
    const velocity_gradient::NTuple{3,NTuple{3,R}}
    const history::Base.RefValue{Union{Nothing,_PencilCGLHistory}}
end

function _pencil_hybrid_pressure_workspace(
    g,
    ::HybridPlasmaPIC.EvolvingCGLElectrons,
    η,
    ::Nothing,
    several,
)
    field() = HybridPlasmaPIC.distributed_field(g)
    pair() = (field(), field())
    return _PencilCGLPressure(
        ntuple(_ -> field(), 3),
        field(),
        pair(),
        ntuple(_ -> pair(), 4),
        ntuple(_ -> ntuple(_ -> field(), 3), 3),
        Ref{Union{Nothing,_PencilCGLHistory}}(nothing),
    )
end

_pencil_hybrid_closure_config(c::HybridPlasmaPIC.EvolvingCGLElectrons) = (minimum_B = c.minimum_B,)
_pencil_hybrid_pressure_fields(::_PencilCGLPressure, f) = (f.pe, f.cgl_dp)
_pencil_pressure_stage(w::_PencilCGLPressure) = w.stage
_pencil_pressure_rates(w::_PencilCGLPressure) = w.rates

function _pencil_hybrid_pressure_state(::_PencilCGLPressure, pressure)
    for p in pressure
        all(x -> isfinite(x) && x > 0, parent(p)) || throw(
            ArgumentError("distributed gyrotropic pressures must be finite and strictly positive"),
        )
    end
    return nothing
end

function _pencil_cgl_magnetic(B, closure)
    _finite_vector_magnitude(B)
    magnetic = map(parent, B)
    for I in eachindex(magnetic...)
        cell = HybridPlasmaPIC._cell_values(magnetic, I)
        HybridPlasmaPIC._gyrotropic_magnitude_reached(cell, closure.minimum_B) ||
            throw(ArgumentError("distributed gyrotropic magnetic magnitude is below minimum_B"))
    end
    return nothing
end

_pencil_hybrid_pressure_magnetic(::_PencilCGLPressure, B, closure) =
    _pencil_cgl_magnetic(B, closure)

function _pencil_cgl_tensor_force!(
    model::DistributedHybrid{T},
    w,
    B,
    pressure,
    context;
    strain = false,
) where {T}
    g = model.g
    comm = g.fft.comm
    magnetic = map(parent, B)
    perp, parallel = map(parent, pressure)
    row = map(parent, model._lapJ)
    force = _pencil_hybrid_pressure_force(model._candidate)
    HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "gyrotropic pressure and magnetic admission",
    ) do
        _pencil_hybrid_pressure_state(w, pressure)
        _pencil_cgl_magnetic(B, model.physics.closure)
    end
    nearest = HybridPlasmaPIC._boris_accuracy_mode()
    represented = HybridPlasmaPIC._ExactProductSum()
    for c = 1:3
        slopes = w.velocity_gradient[c]
        strain && SpectralOperators.gradient!(slopes, w.ue[c], g)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "gyrotropic stress row") do
            strain && _finite_vector_magnitude(slopes)
            derivatives = map(parent, slopes)
            for I in eachindex(perp, parallel)
                stress = HybridPlasmaPIC._gyrotropic_stress_row(
                    perp[I],
                    parallel[I],
                    HybridPlasmaPIC._cell_values(magnetic, I),
                    c,
                    Val(3),
                    nearest,
                )
                foreach((a, value) -> a[I] = value, row, stress)
                strain && foreach(stress, derivatives) do value, derivative
                    HybridPlasmaPIC._add_product!(represented, -value, derivative[I])
                end
            end
        end
        SpectralOperators.divergence!(force[c], model._lapJ, g)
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

function _pencil_cgl_pressure_rate!(out, pressure, model, w, B, parallel::Bool, context)
    g, base, rate = model.g, parent(pressure), parent(out)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "gyrotropic pressure flux") do
        for (flux, u) in zip(map(parent, model._lapJ), map(parent, w.ue))
            flux .= HybridPlasmaPIC._gyrotropic_flux.(base, u)
        end
        _finite_vector_magnitude(model._lapJ)
    end
    SpectralOperators.divergence!(w.divergence, model._lapJ, g)
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "gyrotropic pressure rate") do
        _finite_magnitude(w.divergence)
        divflux, magnetic = parent(w.divergence), map(parent, B)
        gradient = map(row -> map(parent, row), w.velocity_gradient)
        nearest = HybridPlasmaPIC._boris_accuracy_mode()
        for I in eachindex(base)
            rate[I] = HybridPlasmaPIC._gyrotropic_cell_rate(
                divflux[I],
                base[I],
                HybridPlasmaPIC._cell_values(magnetic, I),
                map(row -> HybridPlasmaPIC._cell_values(row, I), gradient),
                parallel,
                nearest,
            )
        end
        nothing
    end
end

function _pencil_hybrid_coupled_rhs!(w::_PencilCGLPressure, model, outB, B, outp, p, context)
    f, g = model._candidate, model.g
    comm = g.fft.comm
    SpectralOperators.curl!(f.J, B, g)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "gyrotropic electron velocity") do
        _finite_vector_magnitude(f.J)
        for (ue, ui, current) in zip(map(parent, w.ue), map(parent, f.ui), map(parent, f.J))
            ue .= HybridPlasmaPIC._gyrotropic_electron_speed.(ui, current, parent(f.ninv))
        end
        _finite_vector_magnitude(w.ue)
    end
    represented = _pencil_cgl_tensor_force!(model, w, B, p, context; strain = true)
    _pencil_hybrid_rhs!(outB, B, model, context; prepared = true)
    _pencil_cgl_pressure_rate!(outp[1], p[1], model, w, B, false, context)
    _pencil_cgl_pressure_rate!(outp[2], p[2], model, w, B, true, context)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "gyrotropic work") do
        perp, parallel = map(parent, p)
        magnetic, ue = map(parent, B), map(parent, w.ue)
        force = map(parent, _pencil_hybrid_pressure_force(f))
        gradient = map(row -> map(parent, row), w.velocity_gradient)
        strain, pushed = HybridPlasmaPIC._ExactProductSum(), HybridPlasmaPIC._ExactProductSum()
        nearest = HybridPlasmaPIC._boris_accuracy_mode()
        for I in eachindex(perp, parallel)
            HybridPlasmaPIC._add_gyrotropic_strain_work!(
                strain,
                perp[I],
                parallel[I],
                HybridPlasmaPIC._cell_values(magnetic, I),
                map(row -> HybridPlasmaPIC._cell_values(row, I), gradient),
                nearest,
            )
            foreach((u, push) -> HybridPlasmaPIC._add_product!(pushed, u[I], push[I]), ue, force)
        end
        volume = prod(HybridPlasmaPIC._exact_rational, g.dx)
        works = map(HybridPlasmaPIC._exact_rational, (strain, represented, pushed))
        (volume .* works..., _pencil_pressure_energy(model, map(parent, outp)))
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
