# Periodic heat-flux-free gyrotropic pressure advanced with the explicit Hall stages.
const _GyrotropicQ = Rational{BigInt}

struct _GyrotropicLedger
    pressure_energy_change::_GyrotropicQ
    strain_work::_GyrotropicQ
    represented_stress_work::_GyrotropicQ
    force_work::_GyrotropicQ
    pressure_rate_work::_GyrotropicQ
    rk_defect::_GyrotropicQ
end

_GyrotropicLedger() = _GyrotropicLedger(ntuple(_ -> zero(_GyrotropicQ), 6)...)
_add_gyrotropic_ledgers(a::_GyrotropicLedger, b::_GyrotropicLedger) = _GyrotropicLedger(
    ntuple(i -> getfield(a, i) + getfield(b, i), fieldcount(_GyrotropicLedger))...,
)

struct _GyrotropicHistory
    initial_energy::_GyrotropicQ
    last::_GyrotropicLedger
    cumulative::_GyrotropicLedger
end

struct _GyrotropicPressureWorkspace{D,T}
    parallel_rates::NTuple{4,Array{T,D}}
    parallel_stage::Array{T,D}
    velocity_gradient::NTuple{3,NTuple{D,Array{T,D}}}
    history::Base.RefValue{Union{Nothing,_GyrotropicHistory}}
end

_gyrotropic_workspace(g, ::ElectronClosure) = nothing
function _gyrotropic_workspace(g::FourierGrid{D,T}, ::EvolvingCGLElectrons) where {D,T}
    return _GyrotropicPressureWorkspace{D,T}(
        ntuple(_ -> zeros(T, g.n), 4),
        zeros(T, g.n),
        ntuple(_ -> ntuple(_ -> zeros(T, g.n), D), 3),
        Ref{Union{Nothing,_GyrotropicHistory}}(nothing),
    )
end

_gyrotropic_work(st::HybridStepper) =
    st.pressure_work === nothing ? nothing : st.pressure_work.gyrotropic

"""
    gyrotropic_electron_pressures(stepper)

Return the stored perpendicular and parallel electron pressure arrays of an
`EvolvingCGLElectrons` hybrid stepper. Set both to strictly positive pressure
before initialization. The arrays retain their identities through stepping
and restart.
"""
function gyrotropic_electron_pressures(st::HybridStepper)
    st.model.closure isa EvolvingCGLElectrons ||
        throw(ArgumentError("gyrotropic pressure state requires EvolvingCGLElectrons"))
    return (perpendicular = st.fields.pe, parallel = st.fields.cgl_dp)
end

function _validate_gyrotropic_field_storage(f, g)
    arrays = Tuple(
        a for value in values(_hybrid_field_state(f)) for a in (value isa Tuple ? value : (value,))
    )
    for a in arrays
        _require_grid_array(:gyrotropic_field, a, g)
    end
    _gyrotropic_independent(arrays, (g.cbuf, g.tbuf, g.abuf, g.sbuf))
    return nothing
end

function _gyrotropic_independent(arrays, others)
    for (i, array) in enumerate(arrays)
        for j = 1:(i-1)
            _particle_arrays_mightalias(array, arrays[j]) &&
                throw(ArgumentError("gyrotropic field roles must be independent"))
        end
        for other in others
            _particle_arrays_mightalias(array, other) &&
                throw(ArgumentError("gyrotropic field storage must not alias other work"))
        end
    end
    return nothing
end

function _validate_gyrotropic_step_storage(st, ps, work::_GyrotropicPressureWorkspace)
    w, f, g = st.pressure_work, st.fields, st.g
    _validate_gyrotropic_field_storage(w.saved, g)
    grids = (
        f.n,
        f.ui...,
        f.B...,
        f.E...,
        f.J...,
        f.gradp...,
        f.ninv,
        f.lapJ...,
        f.pe,
        f.cgl_dp,
        f.pforce...,
        w.saved.n,
        w.saved.ui...,
        w.saved.B...,
        w.saved.E...,
        w.saved.J...,
        w.saved.pe,
        w.saved.gradp...,
        w.saved.ninv,
        w.saved.lapJ...,
        w.saved.pforce...,
        w.saved.cgl_dp,
        st.fn,
        st.fui...,
        st.Escr...,
        st.k1...,
        st.k2...,
        st.k3...,
        st.k4...,
        st.Btmp...,
        w.ue...,
        w.divue,
        w.kp...,
        w.ptmp,
        work.parallel_rates...,
        work.parallel_stage,
        Iterators.flatten(work.velocity_gradient)...,
    )
    for a in grids
        size(a) == g.n || throw(DimensionMismatch("gyrotropic pressure work must match its grid"))
    end
    f.floor_count !== w.saved.floor_count &&
        f.floor_count !== st.step &&
        w.saved.floor_count !== st.step ||
        throw(ArgumentError("gyrotropic floor and clock references must be independent"))
    arrays = (grids..., w.x0..., w.v0..., st.Ep..., st.Bp..., st.vpred..., st.xmid..., st.work)
    particles =
        Tuple(a for p in _pressure_populations(ps) for a in (p.x..., p.v..., p.weight, p.id, p.tag))
    others =
        (g.cbuf, g.tbuf, g.abuf, g.sbuf, g.kfull..., g.kvec..., g.ik..., g.midx..., particles...)
    _gyrotropic_independent(arrays, others)
    return nothing
end

function _validate_gyrotropic_state(perp, parallel, B, closure, g)
    for p in (perp, parallel)
        _require_grid_array(:gyrotropic_pressure, p, g)
        all(x -> isfinite(x) && x > 0, p) || throw(
            ArgumentError("evolving gyrotropic pressures must be finite and strictly positive"),
        )
    end
    for a in B
        _validate_pressure_finite(a, "gyrotropic magnetic state")
    end
    reached(I) = _gyrotropic_magnitude_reached(_cell_values(B, I), closure.minimum_B)
    all(reached, eachindex(perp)) ||
        throw(ArgumentError("gyrotropic magnetic magnitude is below minimum_B"))
    return nothing
end

_validate_gyrotropic_step_inputs(st, ps, ::Nothing) = nothing
function _validate_gyrotropic_step_inputs(st, ps, ::_GyrotropicPressureWorkspace)
    ps isa ParticleSet &&
        !isone(ps.q) &&
        throw(
            ArgumentError("gyrotropic scalar populations require q = 1; use a species collection"),
        )
    _require_independent_hybrid_species(_pressure_populations(ps))
    for population in _pressure_populations(ps)
        _require_particle_ordinary_stores(population, "evolving gyrotropic electrons")
        _require_finite_particle_velocities(population, "evolving gyrotropic electrons")
    end
    f = st.fields
    _validate_gyrotropic_state(f.pe, f.cgl_dp, f.B, st.model.closure, st.g)
    return nothing
end

@inline _cell_values(fields::NTuple{N,Any}, I) where {N} = map(field -> field[I], fields)

# Whether |B| >= minimum_B for the exact squares of finite stored values.
@inline function _gyrotropic_magnitude_reached(B::NTuple{3}, minimum_B)
    b1, b2, b3 = map(Float64, B)
    limit = Float64(minimum_B)^2
    # The roundings of both sides stay below eight units in the last place together.
    limit >= floatmin(Float64) &&
        b1^2 + b2^2 + b3^2 > limit * (1 + 8 * eps(Float64)) &&
        return true
    Q = _exact_rational
    return sum(b -> Q(b)^2, B) >= Q(minimum_B)^2
end

# Row c of the pressure tensor p⊥ δ + (p∥ - p⊥) b b in the D resolved directions, each entry
# rounded once.
@inline function _gyrotropic_stress_row(
    perp::T,
    parallel::T,
    B::NTuple{3,T},
    c::Int,
    ::Val{D},
    nearest::Bool,
) where {T,D}
    row = _round_each_once(T, nearest) do number
        scale = (number(parallel) - number(perp)) * number(B[c]) / _formula_dot(number, B, B)
        ntuple(Val(D)) do d
            c == d ? number(perp) + scale * number(B[d]) : scale * number(B[d])
        end
    end
    all(isfinite, row) || throw(ArgumentError("represented gyrotropic stress must be finite"))
    return row
end

# The electron strain along B, `b b : ∇u`, and the compression `∇·u` of one cell.
@inline function _gyrotropic_strains(
    number::N,
    B::NTuple{3},
    gradient::NTuple{3,NTuple{D,T}},
) where {N,D,T}
    resolved = ntuple(d -> B[d], Val(D))
    rows = map((b, row) -> number(b) * _formula_dot(number, resolved, row), B, gradient)
    aligned = +(rows...) / _formula_dot(number, B, B)
    return aligned, +(ntuple(d -> number(gradient[d][d]), Val(D))...)
end

@inline function _gyrotropic_cell_rate(
    divergence::T,
    pressure::T,
    B,
    gradient,
    parallel::Bool,
    nearest::Bool,
) where {T}
    rate = _round_once(T, nearest) do number
        aligned, compression = _gyrotropic_strains(number, B, gradient)
        strain = parallel ? aligned + aligned : compression - aligned
        -number(divergence) - number(pressure) * strain
    end
    isfinite(rate) || throw(ArgumentError("represented gyrotropic pressure rate must be finite"))
    return rate
end

# The work of the exact tensor on the strain, `-P : ∇u`. Its denominator |B|² differs from
# cell to cell, so an exact sum would need more digits with every cell and step. Each cell
# therefore enters as a sum of two Float64 numbers, whose relative error is near 2^-100.
@inline function _add_gyrotropic_strain_work!(total, perp, parallel, B, gradient, nearest)
    function work(number)
        aligned, compression = _gyrotropic_strains(number, B, gradient)
        return -(number(perp) * compression + (number(parallel) - number(perp)) * aligned)
    end
    certified = nearest ? work(_BoundedNumber()) : _BOUNDED_UNDECIDED
    parts = _bounded_decided(certified) ? certified.value : _rational_pair(work(_ExactNumber()))
    foreach(part -> _add_product!(total, part, 1.0), parts)
    return nothing
end

function _rational_pair(value::Rational{BigInt})
    head = _from_exact(Float64, value)
    isfinite(head) || throw(ArgumentError("gyrotropic strain work must be finite"))
    return head, _from_exact(Float64, value - _exact_rational(head))
end

function _gyrotropic_force!(f::HybridFields{D,T}, B, perp, parallel, g) where {D,T}
    row = ntuple(d -> f.lapJ[d], Val(D))
    nearest = _boris_accuracy_mode()
    for c = 1:3
        for I in eachindex(perp)
            stress = _gyrotropic_stress_row(
                perp[I],
                parallel[I],
                _cell_values(B, I),
                c,
                Val(D),
                nearest,
            )
            foreach((a, value) -> a[I] = value, row, stress)
        end
        divergence!(f.pforce[c], row, g)
        _validate_pressure_finite(f.pforce[c], "represented gyrotropic pressure divergence")
    end
    return nothing
end

function _anisotropic_pressure_force!(f, n, B, c::EvolvingCGLElectrons, g)
    _validate_gyrotropic_state(f.pe, f.cgl_dp, B, c, g)
    _gyrotropic_force!(f, B, f.pe, f.cgl_dp, g)
    gradient!(f.gradp, f.pe, g)
    foreach(a -> _validate_pressure_finite(a, "gyrotropic perpendicular gradient"), f.gradp)
    return nothing
end

# One product, or one product and one sum, rounded once. Adding zero makes a zero positive.
@inline _gyrotropic_flux(pressure, u) = pressure * u + zero(pressure)
@inline _gyrotropic_electron_speed(ui, J, ninv) = fma(-J, ninv, ui) + zero(ui)

function _gyrotropic_pressure_rate!(
    out,
    pressure::Array{T,D},
    ue,
    divue,
    f,
    g,
    B,
    velocity_gradient,
    parallel,
) where {T,D}
    flux = ntuple(d -> f.lapJ[d], Val(D))
    for d = 1:D
        flux[d] .= _gyrotropic_flux.(pressure, ue[d])
    end
    foreach(a -> _validate_pressure_finite(a, "gyrotropic advective pressure flux"), flux)
    divergence!(divue, flux, g)
    _validate_pressure_finite(divue, "gyrotropic pressure flux divergence")
    nearest = _boris_accuracy_mode()
    for I in eachindex(pressure)
        gradient = map(row -> _cell_values(row, I), velocity_gradient)
        out[I] = _gyrotropic_cell_rate(
            divue[I],
            pressure[I],
            _cell_values(B, I),
            gradient,
            parallel,
            nearest,
        )
    end
    return nothing
end

function _gyrotropic_electron_velocity!(ue, ui, J, ninv)
    for c = 1:3
        ue[c] .= _gyrotropic_electron_speed.(ui[c], J[c], ninv)
    end
    foreach(a -> _validate_pressure_finite(a, "gyrotropic electron velocity"), ue)
    return nothing
end

function _gyrotropic_velocity_gradient!(gradient, ue, g)
    for (row, u) in zip(gradient, ue)
        gradient!(row, u, g)
        foreach(a -> _validate_pressure_finite(a, "gyrotropic electron strain"), row)
    end
    return nothing
end

# Exact sums over the cells of the work on the strain, by the exact and by the rounded tensor,
# and of the work of the pressure force.
function _gyrotropic_work_sums(perp, parallel, B, gradient, ue, force, dimensions::Val)
    strain, represented, pushed = _ExactProductSum(), _ExactProductSum(), _ExactProductSum()
    nearest = _boris_accuracy_mode()
    for I in eachindex(perp, parallel)
        pressures, magnetic = (perp[I], parallel[I]), _cell_values(B, I)
        slopes = map(row -> _cell_values(row, I), gradient)
        _add_gyrotropic_strain_work!(strain, pressures..., magnetic, slopes, nearest)
        for c = 1:3
            stress = _gyrotropic_stress_row(pressures..., magnetic, c, dimensions, nearest)
            foreach((s, slope) -> _add_product!(represented, -s, slope), stress, slopes[c])
            _add_product!(pushed, ue[c][I], force[c][I])
        end
    end
    return map(_exact_rational, (strain, represented, pushed))
end

function _gyrotropic_stage!(
    st::HybridStepper{D,T},
    outB,
    rperp,
    rparallel,
    B,
    perp,
    parallel,
) where {D,T}
    f, g, w = st.fields, st.g, st.pressure_work
    gradient = w.gyrotropic.velocity_gradient
    _validate_gyrotropic_state(perp, parallel, B, st.model.closure, g)
    _gyrotropic_force!(f, B, perp, parallel, g)
    _ohm_Efield_aniso!(st.Escr, st.fui, B, f.J, f.lapJ, f.pforce, f.ninv, zero(T), zero(T), g)
    foreach(a -> _validate_pressure_finite(a, "gyrotropic stage electric field"), st.Escr)
    foreach(a -> _validate_pressure_finite(a, "gyrotropic stage current"), f.J)
    faraday_rhs!(outB, st.Escr, g)
    foreach(a -> _validate_pressure_finite(a, "gyrotropic magnetic rate"), outB)

    _gyrotropic_electron_velocity!(w.ue, st.fui, f.J, f.ninv)
    _gyrotropic_velocity_gradient!(gradient, w.ue, g)
    sums = _gyrotropic_work_sums(perp, parallel, B, gradient, w.ue, f.pforce, Val(D))
    _gyrotropic_pressure_rate!(rperp, perp, w.ue, w.divue, f, g, B, gradient, false)
    _gyrotropic_pressure_rate!(rparallel, parallel, w.ue, w.divue, f, g, B, gradient, true)
    strain, represented, force = prod(_exact_rational, g.dx) .* sums
    return (; strain, represented, force, rate = _gyrotropic_energy(rperp, rparallel, g))
end

function _gyrotropic_affine!(out, base, affine, rates, coefficients)
    for I in eachindex(out)
        out[I] = _rk4_affine_exact(affine, base[I], map(rate -> rate[I], rates), coefficients)
    end
    return nothing
end

function _gyrotropic_energy(perp, parallel, g)
    return prod(_exact_rational, g.dx) * (_exact_float_sum(perp) + _exact_float_sum(parallel) / 2)
end

function _gyrotropic_trial_stage!(st, magnetic, h, i)
    f, w = st.fields, st.pressure_work
    core = w.gyrotropic
    affine = _RK4Affine(h, i == 4 ? 1 : 2)
    for c = 1:3
        _gyrotropic_affine!(st.Btmp[c], f.B[c], affine, (magnetic[i-1][c],), (1,))
    end
    _gyrotropic_affine!(w.ptmp, f.pe, affine, (w.kp[i-1],), (1,))
    _gyrotropic_affine!(core.parallel_stage, f.cgl_dp, affine, (core.parallel_rates[i-1],), (1,))
    return _gyrotropic_stage!(
        st,
        magnetic[i],
        w.kp[i],
        core.parallel_rates[i],
        st.Btmp,
        w.ptmp,
        core.parallel_stage,
    )
end

function _rk4_gyrotropic!(st::HybridStepper, h)
    f, w = st.fields, st.pressure_work
    core = w.gyrotropic
    magnetic = (st.k1, st.k2, st.k3, st.k4)
    first =
        _gyrotropic_stage!(st, magnetic[1], w.kp[1], core.parallel_rates[1], f.B, f.pe, f.cgl_dp)
    second = _gyrotropic_trial_stage!(st, magnetic, h, 2)
    third = _gyrotropic_trial_stage!(st, magnetic, h, 3)
    fourth = _gyrotropic_trial_stage!(st, magnetic, h, 4)
    stages = (first, second, third, fourth)
    affine, weights = _RK4Affine(h, 6), (1, 2, 2, 1)
    for c = 1:3
        _gyrotropic_affine!(st.Btmp[c], f.B[c], affine, map(k -> k[c], magnetic), weights)
    end
    _gyrotropic_affine!(w.ptmp, f.pe, affine, w.kp, weights)
    _gyrotropic_affine!(core.parallel_stage, f.cgl_dp, affine, core.parallel_rates, weights)
    _validate_gyrotropic_state(w.ptmp, core.parallel_stage, st.Btmp, st.model.closure, st.g)
    delta =
        _gyrotropic_energy(w.ptmp, core.parallel_stage, st.g) -
        _gyrotropic_energy(f.pe, f.cgl_dp, st.g)
    quadrature(name) =
        _exact_rational(h) * sum(weights[i] * getproperty(stages[i], name) for i = 1:4) / 6
    rate = quadrature(:rate)
    receipt = _GyrotropicLedger(
        delta,
        quadrature(:strain),
        quadrature(:represented),
        quadrature(:force),
        rate,
        delta - rate,
    )
    foreach(copyto!, f.B, st.Btmp)
    copyto!(f.pe, w.ptmp)
    copyto!(f.cgl_dp, core.parallel_stage)
    return receipt
end

function _validate_gyrotropic_history(history, perp, parallel, g, step)
    history isa _GyrotropicHistory || throw(
        ArgumentError("initialize the evolving gyrotropic pressure before stepping or saving"),
    )
    denominator(history.initial_energy) > 0 && history.initial_energy > 0 ||
        throw(ArgumentError("invalid gyrotropic initial energy"))
    for ledger in (history.last, history.cumulative)
        fields = fieldnames(_GyrotropicLedger)
        all(name -> denominator(getfield(ledger, name)) > 0, fields) &&
            ledger.pressure_energy_change == ledger.pressure_rate_work + ledger.rk_defect ||
            throw(ArgumentError("invalid gyrotropic pressure work receipt"))
        step == 0 &&
            !all(name -> iszero(getfield(ledger, name)), fields) &&
            throw(ArgumentError("unadvanced gyrotropic pressure history must be zero"))
        step == 1 &&
            !all(
                name -> getfield(history.last, name) == getfield(history.cumulative, name),
                fields,
            ) &&
            throw(ArgumentError("first gyrotropic pressure step must match cumulative history"))
    end
    _gyrotropic_energy(perp, parallel, g) ==
    history.initial_energy + history.cumulative.pressure_energy_change ||
        throw(ArgumentError("stored gyrotropic pressures disagree with their energy history"))
    return nothing
end

function _validate_gyrotropic_boundary(st)
    work = _gyrotropic_work(st)
    work === nothing && return nothing
    return _validate_gyrotropic_history(
        work.history[],
        st.fields.pe,
        st.fields.cgl_dp,
        st.g,
        st.step[],
    )
end

function _prepare_gyrotropic_initial_history(st)
    _gyrotropic_work(st) === nothing && return nothing
    energy = _gyrotropic_energy(st.fields.pe, st.fields.cgl_dp, st.g)
    empty = _GyrotropicLedger()
    return _GyrotropicHistory(energy, empty, empty)
end

_prepare_gyrotropic_step_history(st, ::Nothing, step) = nothing
function _prepare_gyrotropic_step_history(st, receipt::_GyrotropicLedger, step)
    old = _gyrotropic_work(st).history[]
    history = _GyrotropicHistory(
        old.initial_energy,
        receipt,
        _add_gyrotropic_ledgers(old.cumulative, receipt),
    )
    _validate_gyrotropic_history(history, st.fields.pe, st.fields.cgl_dp, st.g, step)
    return history
end

_publish_gyrotropic_history!(st, ::Nothing) = nothing
function _publish_gyrotropic_history!(st, history::_GyrotropicHistory)
    _gyrotropic_work(st).history[] = history
    return nothing
end

"""
    gyrotropic_electron_diagnostics(stepper)

Return the exact stored electron internal energy and detached last/cumulative
receipts for gyrotropic strain, represented stress and pressure-force work.
The receipts apply to the frozen-ion magnetic substeps.
"""
function gyrotropic_electron_diagnostics(st::HybridStepper)
    pressure = gyrotropic_electron_pressures(st)
    _validate_gyrotropic_state(
        pressure.perpendicular,
        pressure.parallel,
        st.fields.B,
        st.model.closure,
        st.g,
    )
    _validate_gyrotropic_boundary(st)
    history = deepcopy(_gyrotropic_work(st).history[])
    return (
        internal_energy = _gyrotropic_energy(pressure.perpendicular, pressure.parallel, st.g),
        history = history,
        last_stress_rounding_defect = history.last.represented_stress_work -
                                      history.last.strain_work,
        last_force_duality_defect = history.last.force_work - history.last.represented_stress_work,
        last_pressure_spatial_defect = history.last.pressure_rate_work - history.last.strain_work,
    )
end
