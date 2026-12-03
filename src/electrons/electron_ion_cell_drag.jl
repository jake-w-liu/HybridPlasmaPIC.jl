const _ElectronDriftVector = NTuple{3,_ElectronDriftQ}

struct _ElectronCellMoment
    mass::_ElectronDriftQ
    momentum::_ElectronDriftVector
end

struct _ElectronCellDragLedger
    heating::Vector{_ElectronDriftQ}
    momentum_defect::_ElectronDriftVector
    kinetic_rounding::_ElectronDriftQ
    thermal_rounding::_ElectronDriftQ
end

function _electron_cell_empty_ledger(count)
    z = zero(_ElectronDriftQ)
    return _ElectronCellDragLedger(fill(z, count), (z, z, z), z, z)
end

function _electron_cell_accumulate(previous, last)
    return _ElectronCellDragLedger(
        map(+, previous.heating, last.heating),
        map(+, previous.momentum_defect, last.momentum_defect),
        previous.kinetic_rounding + last.kinetic_rounding,
        previous.thermal_rounding + last.thermal_rounding,
    )
end

"""
    ElectronIonCellDrag(grid, species; mass, velocity, thermal_energy, dt, relaxation_rates)

Spatial electron recoil and heating from cell-local ion drift. The periodic
grid locates ion markers. Each cell stores fixed electron mass, three bulk
velocity components and total thermal energy. The supplied rate for a
species decays its local relative velocity against that cell's electrons.
Use `step!(source, species[, dt])` to apply a fixed-duration source step.
Particle positions and weights may be updated by an external mover between
calls. The source itself holds them fixed, uses no RNG, and stages all
electron and ion endpoints before publishing any of them.
"""
mutable struct ElectronIonCellDrag{D,T,G<:FourierGrid{D,T},R<:Tuple,I<:Tuple,F<:Tuple}
    const grid::G
    const mass::Array{T,D}
    const _mass_binding::Array{T,D}
    const velocity::NTuple{3,Array{T,D}}
    const thermal_energy::Array{T,D}
    const dt::T
    const relaxation_rates::R
    const _species_factors::I
    const _full::F
    const _half::F
    const _busy::Threads.Atomic{Bool}
    time::T
    step::Int
    _last::_ElectronCellDragLedger
    _total::_ElectronCellDragLedger
end

function _electron_cell_mode(::Type{T}) where {T}
    Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() ||
        throw(ArgumentError("electron cell drag requires nearest rounding and gradual underflow"))
    return nothing
end

function _electron_cell_fields(grid, mass, velocity, energy)
    all(a -> size(a) == grid.n, (mass, velocity..., energy)) ||
        throw(DimensionMismatch("electron cell drag fields must match the grid shape"))
    for i in eachindex(mass)
        m, heat = mass[i], energy[i]
        isfinite(m) &&
            _stored_nonnegative(m) &&
            isfinite(heat) &&
            _stored_nonnegative(heat) &&
            all(a -> isfinite(a[i]), velocity) || throw(
            ArgumentError("electron cell drag needs finite velocity, mass and thermal energy"),
        )
        if iszero(m)
            iszero(heat) && all(a -> iszero(a[i]), velocity) ||
                throw(ArgumentError("an empty electron cell must have zero velocity and heat"))
        end
    end
    return nothing
end

function _electron_cell_species(grid::FourierGrid{D,T}, species; values = true) where {D,T}
    species isa Vector{<:ParticleSet{D,T}} &&
        all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(ArgumentError("electron cell drag requires ordered Vector-backed ion populations"))
    if values
        _validate_hybrid_species(species)
    else
        _require_independent_hybrid_species(species)
        for ps in species
            _check_particle_storage_axes(ps)
        end
    end
    return nothing
end

function ElectronIonCellDrag(
    grid::FourierGrid{D,T},
    species::AbstractVector;
    mass::Array{T,D},
    velocity::NTuple{3,Array{T,D}},
    thermal_energy::Array{T,D},
    dt::Real,
    relaxation_rates::Union{Tuple,Vector},
) where {D,T<:Union{Float32,Float64}}
    _electron_cell_mode(T)
    _check_spatial_dimension(D)
    _electron_cell_species(grid, species)
    _electron_cell_fields(grid, mass, velocity, thermal_energy)
    h = _electron_drift_nonnegative("electron cell drag dt", dt, T)
    h > zero(T) || throw(ArgumentError("electron cell drag dt must be positive"))
    length(relaxation_rates) == length(species) ||
        throw(DimensionMismatch("electron cell drag needs one rate per ion population"))
    all(r -> r isa Real, relaxation_rates) ||
        throw(ArgumentError("electron cell drag relaxation rates must be real"))
    rates = Tuple(
        _electron_drift_nonnegative("electron cell drag rate", r, T) for r in relaxation_rates
    )
    factors = Tuple((ps.q, ps.m) for ps in species)
    duration = _exact_rational(h)
    depths = map(rate -> duration * _exact_rational(rate), rates)
    full = map(_electron_drift_transfer, depths)
    half = map(x -> _electron_drift_transfer(x / 2), depths)
    return ElectronIonCellDrag(
        grid,
        copy(mass),
        copy(mass),
        map(copy, velocity),
        copy(thermal_energy),
        h,
        rates,
        factors,
        full,
        half,
        Threads.Atomic{Bool}(false),
        zero(T),
        0,
        _electron_cell_empty_ledger(length(species)),
        _electron_cell_empty_ledger(length(species)),
    )
end

function _electron_cell_independent(arrays)
    for i in eachindex(arrays), j = 1:(i-1)
        _particle_arrays_mightalias(arrays[i], arrays[j]) && throw(
            ArgumentError(
                "electron cell drag field, ledger and particle arrays must be independent",
            ),
        )
    end
    return nothing
end

function _electron_cell_arrays(st, species)
    arrays = Any[
        st.mass,
        st._mass_binding,
        st.velocity...,
        st.thermal_energy,
        st._last.heating,
        st._total.heating,
        st.grid.cbuf,
        st.grid.tbuf,
        st.grid.abuf,
        st.grid.sbuf,
        st.grid.midx...,
        st.grid.kfull...,
        st.grid.kvec...,
        st.grid.ik...,
    ]
    for ps in species
        append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    return arrays
end

function _electron_cell_binding(st::ElectronIonCellDrag{D,T}, species; values = true) where {D,T}
    _electron_cell_mode(T)
    _electron_cell_species(st.grid, species; values)
    length(species) == length(st.relaxation_rates) == length(st._species_factors) ||
        throw(DimensionMismatch("electron cell drag population count differs"))
    if values
        all(p -> isequal((p[1].q, p[1].m), p[2]), zip(species, st._species_factors)) ||
            throw(ArgumentError("electron cell drag species charges and masses are fixed"))
        _electron_cell_fields(st.grid, st.mass, st.velocity, st.thermal_energy)
    end
    isequal(st.mass, st._mass_binding) || throw(ArgumentError("electron cell drag mass is fixed"))
    all(a -> size(a) == st.grid.n, (st.mass, st.velocity..., st.thermal_energy)) ||
        throw(DimensionMismatch("electron cell drag destination arrays differ from the grid"))
    length(st._full) == length(st._half) == length(species) ||
        throw(DimensionMismatch("electron cell drag coefficient cache differs"))
    _electron_cell_independent(_electron_cell_arrays(st, species))
    return nothing
end

function _electron_cell_acquire(st)
    Threads.atomic_cas!(st._busy, false, true) &&
        throw(ArgumentError("concurrent or reentrant electron cell drag operation"))
    return nothing
end

function _electron_cell_ledger_valid(ledger, count)
    ledger isa _ElectronCellDragLedger || throw(ArgumentError("invalid electron cell drag ledger"))
    length(ledger.heating) == count &&
        all(x -> isfinite(x) && x >= 0, ledger.heating) &&
        all(isfinite, (ledger.momentum_defect..., ledger.kinetic_rounding, ledger.thermal_rounding)) ||
        throw(ArgumentError("electron cell drag ledger is nonfinite or has invalid heating"))
    return nothing
end

function _electron_cell_phase(st, time, step, last, total)
    T = typeof(st.dt)
    time isa T &&
        isfinite(time) &&
        step isa Int &&
        step >= 0 &&
        (step == 0 ? isequal(time, zero(T)) : st.dt <= time) ||
        throw(ArgumentError("electron cell drag clock or step is inconsistent"))
    n = length(st.relaxation_rates)
    _electron_cell_ledger_valid(last, n)
    _electron_cell_ledger_valid(total, n)
    valid_heating(i) =
        last.heating[i] <= total.heating[i] &&
        (!iszero(st.relaxation_rates[i]) || iszero(total.heating[i]))
    all(valid_heating, eachindex(last.heating)) ||
        throw(ArgumentError("electron cell drag cumulative heating is inconsistent"))
    if step <= 1
        base = step == 0 ? _electron_cell_empty_ledger(n) : last
        last.heating == total.heating == base.heating &&
            last.momentum_defect == total.momentum_defect == base.momentum_defect &&
            last.kinetic_rounding == total.kinetic_rounding == base.kinetic_rounding &&
            last.thermal_rounding == total.thermal_rounding == base.thermal_rounding ||
            throw(ArgumentError("electron cell drag ledger must match its first boundary"))
    end
    return nothing
end

function _electron_cell_inventory(st, species)
    Q = _exact_rational
    z = zero(_ElectronDriftQ)
    empty = _ElectronCellMoment(z, (z, z, z))
    rows = Dict{Int,Vector{Int}}()
    cells = [
        iszero(rate) ? Int[] : zeros(Int, length(ps.weight)) for
        (rate, ps) in zip(st.relaxation_rates, species)
    ]
    moments = [Dict{Int,_ElectronCellMoment}() for _ in species]
    strides = _particle_cell_strides(st.grid)
    for (s, ps) in enumerate(species)
        iszero(st.relaxation_rates[s]) && continue
        mass = Q(ps.m)
        for p in eachindex(ps.weight)
            iszero(ps.weight[p]) && continue
            cell = _particle_linear_cell(ps, st.grid, p, strides)
            iszero(st.mass[cell]) && continue
            cells[s][p] = cell
            old = get(moments[s], cell, empty)
            if iszero(old.mass)
                push!(get!(() -> Int[], rows, cell), s)
            end
            m = mass * Q(ps.weight[p])
            momentum = ntuple(c -> old.momentum[c] + m * Q(ps.v[c][p]), 3)
            moments[s][cell] = _ElectronCellMoment(old.mass + m, momentum)
        end
    end
    return cells, moments, rows
end

struct _ElectronCellUpdate{T}
    index::Int
    velocity::NTuple{3,T}
    thermal_energy::T
end

function _electron_cell_prepare(st::ElectronIonCellDrag{D,T}, species) where {D,T}
    Q = _exact_rational
    z = zero(_ElectronDriftQ)
    heating = fill(z, length(species))
    cells, moments, rows = _electron_cell_inventory(st, species)
    shifts = [Dict{Int,_ElectronDriftVector}() for _ in species]
    means = fill((z, z, z), length(species))
    old = similar(means)
    masses = fill(z, length(species))
    local_heat = similar(masses)
    updates = _ElectronCellUpdate{T}[]
    momentum = (z, z, z)
    kinetic_change = thermal_change = z
    for (cell, active) in rows
        for s in active
            m = moments[s][cell]
            masses[s] = m.mass
            old[s] = means[s] = map(p -> p / m.mass, m.momentum)
            local_heat[s] = z
        end
        old_velocity = ntuple(c -> st.velocity[c][cell], 3)
        old_ue = map(Q, old_velocity)
        electron_mass = Q(st.mass[cell])
        ue = _electron_drift_symmetric!(
            means,
            masses,
            old_ue,
            electron_mass,
            active,
            st._full,
            st._half,
            local_heat,
        )
        velocity = ntuple(3) do c
            return ue[c] == old_ue[c] ? old_velocity[c] :
                   _electron_drift_store(T, ue[c], "cell electron velocity")
        end
        heat = z
        for s in active
            shift = map(-, means[s], old[s])
            all(iszero, shift) || (shifts[s][cell] = shift)
            heating[s] += local_heat[s]
            heat += local_heat[s]
        end
        old_thermal = st.thermal_energy[cell]
        new_thermal =
            iszero(heat) ? old_thermal :
            _electron_drift_store(T, Q(old_thermal) + heat, "cell electron heat")
        if !isequal((velocity, new_thermal), (old_velocity, old_thermal))
            push!(updates, _ElectronCellUpdate(cell, velocity, new_thermal))
            for c = 1:3
                old_value, new_value = old_ue[c], Q(velocity[c])
                impulse = electron_mass * (new_value - old_value)
                momentum = Base.setindex(momentum, momentum[c] + impulse, c)
                kinetic_change += impulse * (old_value + new_value) / 2
            end
            thermal_change += Q(new_thermal) - Q(old_thermal)
        end
    end

    zero_shift = (z, z, z)
    velocities = Vector{NTuple{3,Vector{T}}}(undef, length(species))
    for (s, ps) in enumerate(species)
        row = shifts[s]
        if isempty(row)
            velocities[s] = ps.v
            continue
        end
        velocity = map(copy, ps.v)
        mass = Q(ps.m)
        for p in eachindex(cells[s])
            shift = get(row, cells[s][p], zero_shift)
            all(iszero, shift) && continue
            marker_mass = mass * Q(ps.weight[p])
            for c = 1:3
                iszero(shift[c]) && continue
                old_value = Q(ps.v[c][p])
                stored = _electron_drift_store(T, old_value + shift[c], "cell ion velocity")
                new_value = Q(stored)
                impulse = marker_mass * (new_value - old_value)
                momentum = Base.setindex(momentum, momentum[c] + impulse, c)
                kinetic_change += impulse * (old_value + new_value) / 2
                velocity[c][p] = stored
            end
        end
        velocities[s] = velocity
    end
    heat = sum(heating; init = z)
    last = _ElectronCellDragLedger(heating, momentum, kinetic_change + heat, thermal_change - heat)
    return (; updates, velocities, last)
end

function step!(st::ElectronIonCellDrag{D,T}, species::AbstractVector, dt::Real = st.dt) where {D,T}
    _electron_cell_acquire(st)
    try
        _electron_cell_binding(st, species)
        _electron_cell_phase(st, st.time, st.step, st._last, st._total)
        h = _electron_drift_nonnegative("electron cell drag duration", dt, T)
        iszero(h) && return st
        isequal(h, st.dt) || throw(ArgumentError("electron cell drag requires its fixed duration"))
        time, count = _validated_step_clock(st.time, st.step, h)
        time > st.time || throw(ArgumentError("electron cell drag clock must advance"))
        proposed = _electron_cell_prepare(st, species)
        last = proposed.last
        total = _electron_cell_accumulate(st._total, last)
        _electron_cell_phase(st, time, count, last, total)
        for (ps, velocity) in zip(species, proposed.velocities), c = 1:3
            ps.v[c] === velocity[c] || copyto!(ps.v[c], velocity[c])
        end
        for update in proposed.updates
            for c = 1:3
                st.velocity[c][update.index] = update.velocity[c]
            end
            st.thermal_energy[update.index] = update.thermal_energy
        end
        st.time, st.step, st._last, st._total = time, count, last, total
        return st
    finally
        st._busy[] = false
    end
end

function _electron_cell_report(ledger)
    return (
        heating_by_species = ledger.heating,
        drift_heating = sum(ledger.heating; init = zero(_ElectronDriftQ)),
        momentum_defect = ledger.momentum_defect,
        kinetic_rounding = ledger.kinetic_rounding,
        thermal_rounding = ledger.thermal_rounding,
        energy_defect = ledger.kinetic_rounding + ledger.thermal_rounding,
    )
end

"""Return the completed source clock and exact last-step and cumulative drag budgets."""
function electron_cell_drag_diagnostics(st::ElectronIonCellDrag)
    _electron_cell_acquire(st)
    try
        _electron_cell_phase(st, st.time, st.step, st._last, st._total)
        return deepcopy((
            time = st.time,
            step = st.step,
            last = _electron_cell_report(st._last),
            cumulative = _electron_cell_report(st._total),
        ))
    finally
        st._busy[] = false
    end
end
