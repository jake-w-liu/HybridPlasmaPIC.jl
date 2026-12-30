_ace_material_pair(left, right) =
    sum(i -> left[i] * right[i], eachindex(left, right); init = zero(_CompositeQ))

function _ace_material_work(before, after, source; composed::Bool = false)
    mesh = before.mesh
    K0, K1 = before.operator, after.operator
    e0, e1 = K0.electrode, K1.electrode
    same_voltage =
        (e0 === nothing && e1 === nothing) ||
        (e0 !== nothing && e1 !== nothing && e0.master == e1.master)
    same_load = isequal(K0.neumann_load, K1.neumann_load)
    same_material = isequal(K0.permittivity, K1.permittivity)
    isolated =
        K0.permittivity !== nothing &&
        K1.permittivity !== nothing &&
        !same_material &&
        same_load &&
        same_voltage
    after.mesh === mesh && (composed || isolated) || throw(
        ArgumentError("adaptive composite dielectric exchange has incompatible original operands"),
    )
    u0 = _acq_master_potential(mesh, before.phi)
    u1 = _acq_master_potential(mesh, after.phi)
    e0 === nothing || map!(+, u0, u0, e0.master)
    e1 === nothing || map!(+, u1, u1, e1.master)
    delta = u1 - u0
    (composed || all(i -> iszero(delta[i]), mesh.boundary)) ||
        throw(ArgumentError("adaptive composite dielectric exchange changed a conductor potential"))

    a00 = _acq_apply(K0, u0)
    a11 = _acq_apply(K1, u1)
    cross = if same_material
        # The stiffness stencils depend only on the shared mesh and material.
        zero(_CompositeQ)
    else
        a01 = _acq_apply(K0, u1)
        a10 = _acq_apply(K1, u0)
        c0, c1 = _ace_material_pair(u0, a01), _ace_material_pair(u0, a11)
        c0 == _ace_material_pair(u1, a00) && c1 == _ace_material_pair(u1, a10) || throw(
            ArgumentError("adaptive composite material exchange lost reciprocal Q1 pairing"),
        )
        (c1 - c0) / 2
    end
    field_before, field_after = _acq_energy(K0, before.phi), _acq_energy(K1, after.phi)
    field_before == _ace_material_pair(u0, a00) / 2 &&
        field_after == _ace_material_pair(u1, a11) / 2 || throw(
        ArgumentError("adaptive composite material energy differs from the full Q1 potential"),
    )

    n0, n1 = K0.neumann_load, K1.neumann_load
    f0 = n0 === nothing ? source.total : source.total - n0
    f1 = same_load ? f0 : (n1 === nothing ? source.total : source.total - n1)
    r0, r1 = a00 - f0, a11 - f1
    mean_u, mean_r = (u0 + u1) / 2, (r0 + r1) / 2
    delta_r = r1 - r0
    z = zero(_CompositeQ)
    neumann_work = same_load ? z : _ace_material_pair(mean_u, f1 - f0)
    electrode_work = sum(i -> mean_u[i] * delta_r[i], mesh.boundary; init = z)
    residual_work = sum(i -> mean_u[i] * delta_r[i], mesh.free; init = z)
    material_work = -cross
    source_pairing = _ace_material_pair(delta, same_load ? f0 : (f0 + f1) / 2)
    reciprocal_voltage = composed ? sum(i -> delta[i] * mean_r[i], mesh.boundary; init = z) : z
    reciprocal_residual = sum(i -> delta[i] * mean_r[i], mesh.free; init = z)
    # Symmetry gives ΔU = mean(u)ᵀ(Δr - ΔN) - C and
    # ΔU = Δuᵀ(b - mean(N) + mean(r)) + C for C = u₀ᵀ(K₁ - K₀)u₁/2.
    field_change = field_after - field_before
    field_change ==
    neumann_work + material_work + electrode_work + residual_work ==
    source_pairing + reciprocal_voltage + reciprocal_residual + cross || throw(
        ArgumentError("adaptive composite dielectric work does not close in both Q1 pairings"),
    )

    electrode_reference_jump = before.electrode_voltage_energy - after.electrode_voltage_energy
    (composed || electrode_reference_jump == electrode_work) || throw(
        ArgumentError("adaptive composite dielectric exchange has a different electrode reference"),
    )
    exchange = (;
        field_before,
        field_after,
        material_work,
        electrode_work,
        residual_work,
        electrode_reference_jump,
        cross,
        source_pairing,
        reciprocal_residual,
    )
    return composed ? merge(exchange, (; neumann_work, reciprocal_voltage)) : exchange
end

const _AceMaterialRecord{D} = Union{
    Vector{Pair{Tuple{Int,NTuple{D,Int}},_CompositeQ}},
    Vector{Pair{Tuple{Int,NTuple{D,Int}},NTuple{D,_CompositeQ}}},
    Vector{Pair{Tuple{Int,NTuple{D,Int}},_AcqPermittivityTensor{D}}},
}

function _ace_material_from_record(
    mesh::Union{CartesianAMRHierarchy{D},_AcqMaterialCells{D}},
    record;
    vacuum = false,
) where {D}
    record === nothing && vacuum && return nothing
    record isa _AceMaterialRecord{D} &&
        !isempty(record) &&
        all(i -> isassigned(record, i), eachindex(record)) ||
        throw(ArgumentError("adaptive composite historical material region layout differs"))
    regions = Dict(record)
    coefficients = _acq_material_coefficients(mesh, regions)
    canonical = _acq_material_regions(mesh, coefficients)
    canonical !== nothing && isequal(sort!(collect(canonical); by = first), record) ||
        throw(ArgumentError("adaptive composite historical material regions are noncanonical"))
    return canonical
end

_ace_has_material_history(st) =
    st._material_transition !== nothing || _ace_material_series(st._boundary_series)

function _ace_material_history(st, old, count)
    old.step_report === nothing || return merge(
        _ace_physical_history(st, old),
        (
            neumann_flux = deepcopy(st.neumann_flux),
            transition_count = count,
            material = deepcopy(get(st._configuration, :dielectric_regions, nothing)),
        ),
    )
    st._history === nothing || return deepcopy(st._history)
    legacy = st._material_transition
    legacy !== nothing && 0 < st.step == legacy.before.global_step || return nothing
    regions = _acq_material_regions(old.mesh, legacy.before_permittivity)
    regions !== nothing || throw(
        ArgumentError(
            "adaptive composite historical physical step requires the preceding dielectric",
        ),
    )
    return merge(
        deepcopy(legacy.before),
        (
            neumann_flux = deepcopy(st.neumann_flux),
            transition_count = 0,
            material = sort!(collect(regions); by = first),
        ),
    )
end

function _ace_material_latest(
    st,
    before,
    after_phi,
    after_solve,
    report,
    before_material,
    after_material,
    clock,
)
    return (
        time = clock.time,
        step = clock.step,
        last_dt = clock.last_dt,
        regrid_count = clock.regrid_count,
        before_flux = deepcopy(st.neumann_flux),
        after_flux = deepcopy(st.neumann_flux),
        before = _ace_physical_payload(before, st; step_receipt = false),
        after_phi = copy(after_phi),
        after_solve_report = deepcopy(after_solve),
        report = deepcopy(report),
        before_material = deepcopy(before_material),
        after_material = deepcopy(after_material),
    )
end

function _ace_promote_material(st)
    legacy = st._material_transition
    legacy isa NamedTuple || throw(
        ArgumentError("adaptive composite material promotion requires an isolated transition"),
    )
    before = legacy.before
    mesh = _camr_rebuild(st.mesh, before.state.refinements)
    old_material = _acq_material_regions(mesh, legacy.before_permittivity)
    old_material !== nothing || throw(
        ArgumentError("adaptive composite material promotion requires the preceding dielectric"),
    )
    old = _ace_prepare_payload(st, before.state; material = old_material)
    clock = (
        time = before.global_time,
        step = before.global_step,
        last_dt = before.last_dt,
        regrid_count = 0,
    )
    latest = _ace_material_latest(
        st,
        old,
        legacy.after_phi,
        legacy.after_solve_report,
        legacy.report,
        sort!(collect(old_material); by = first),
        st._configuration.dielectric_regions,
        clock,
    )
    prefix = NamedTuple{_ACE_MATERIAL_FOLD}(map(_ -> zero(_CompositeQ), _ACE_MATERIAL_FOLD))
    return (count = 1, prefix = prefix, latest = latest, regrid = nothing)
end

function _ace_material_series_phase(series, history, flux, corners, active_material)
    latest = series.latest
    composed = _ace_profile_series(series)
    changed_material = !isequal(latest.before_material, active_material)
    marker = _ace_vacuum_series(series) ? _ace_vacuum_transition_marker(series) : nothing
    if marker !== nothing
        _ace_vacuum_material_phase(marker, latest.before_material, series.count - 1)
        _ace_vacuum_material_phase(marker, latest.after_material, series.count)
    end
    corner_marker = _ace_corner_series(series) ? _ace_corner_transition_marker(series) : nothing
    if corner_marker !== nothing
        _ace_corner_profile_phase(corner_marker, latest.before_corners, series.count - 1)
        _ace_corner_profile_phase(corner_marker, latest.after_corners, series.count)
        (
            marker !== nothing ||
            (latest.before_material === nothing) == (active_material === nothing)
        ) ||
            throw(ArgumentError("adaptive composite historical material crossing lacks its marker"))
    end
    changed_boundary =
        composed && (!isequal(latest.before_flux, flux) || !isequal(latest.before_corners, corners))
    isequal(latest.after_material, active_material) && (changed_material || changed_boundary) ||
        throw(ArgumentError("adaptive composite material series has different active profiles"))
    for (witness, corner_field) in ((history, :electrode_corners), (series.regrid, :corners))
        witness === nothing && continue
        haskey(witness, :transition_count) && haskey(witness, :material) ||
            throw(ArgumentError("adaptive composite material history lacks its epoch or profile"))
        count = witness.transition_count
        count isa Int &&
            0 <= count <= series.count &&
            (count != series.count || isequal(witness.material, active_material)) &&
            (count != series.count - 1 || isequal(witness.material, latest.before_material)) ||
            throw(ArgumentError("adaptive composite historical material differs from its epoch"))
        marker === nothing || _ace_vacuum_material_phase(marker, witness.material, count)
        if corner_marker !== nothing
            _ace_corner_profile_phase(corner_marker, getproperty(witness, corner_field), count)
            (
                marker !== nothing ||
                (witness.material === nothing) == (active_material === nothing)
            ) || throw(
                ArgumentError("adaptive composite historical material crossing lacks its marker"),
            )
        end
    end
    if !composed
        regrid = series.regrid
        isequal(latest.before_flux, flux) &&
            (regrid === nothing || isequal(regrid.flux, flux)) &&
            (history === nothing || isequal(history.neumann_flux, flux)) || throw(
            ArgumentError("adaptive composite material history has a different Neumann profile"),
        )
    end
    return nothing
end

"""
    set_dielectric_permittivity!(st::AdaptiveCompositeElectrostaticPIC, species, permittivity)

Change the active scalar, diagonal or symmetric positive definite dielectric
profile at a completed state. Supply a uniform coefficient or one coefficient
per leaf, using the constructor's format. Unit relative permittivity
selects the canonical vacuum operator. An identical profile is a
no-op. The transition holds the particles, physical clock and imposed boundary
profiles fixed and records signed material, conductor and residual work
from the original Q1 fields. The isolated dielectric history starts before
a regrid or boundary change. A witnessed ordinary regrid or an existing
boundary history with its original remesh fields can join the coupled
profile history. Ordinary physical steps and compatible regrids can follow.
"""
function set_dielectric_permittivity!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species::AbstractVector,
    permittivity,
) where {D,T}
    _ace_acquire(st)
    try
        oldsource = _ace_ready(st, species)
        material = _acq_material_regions(st.mesh, permittivity)
        isequal(material, st._material) && return st
        _ace_check_manual_boundary_change(st)
        retained = _ace_has_material_history(st)
        if st._material === nothing ||
           material === nothing ||
           _ace_profile_series(st._boundary_series) ||
           (!retained && (!iszero(_ace_boundary_count(st)) || st._regrid_witness !== nothing))
            return _ace_set_profile_series!(
                st,
                species,
                oldsource,
                material,
                st.neumann_flux,
                st.electrode_corners,
            )
        end
        retained ||
            iszero(st.regrid_count) ||
            throw(
                ArgumentError(
                    "adaptive composite material history requires the original remesh field evidence",
                ),
            )

        old = st._state::_AdaptiveCompositePhysical{D,T}
        operator = _ace_operator(st, st.mesh; material)
        private = _ace_copy(old.species, Val(D), T)
        state, source = _ace_physical(st, st.mesh, private; operator)
        source.total == oldsource.total ||
            throw(ArgumentError("adaptive composite material change altered the volume source"))
        report = _ace_material_work(old, state, source)
        configuration = _ace_configuration(st; permittivity_regions = material)
        phase = merge(
            _ace_phase(st; include_transition = false),
            (epoch_start_time = st.time, epoch_start_step = st.step),
        )
        history = transition = series = nothing
        if retained
            previous = st._boundary_series
            legacy = st._material_transition
            count = previous === nothing ? 1 : previous.count
            prefix = if previous !== nothing
                _ace_series_totals(previous)
            else
                legacy isa NamedTuple || throw(
                    ArgumentError(
                        "adaptive composite material prefix lacks its preceding transition",
                    ),
                )
                NamedTuple{_ACE_MATERIAL_FOLD}(
                    map(k -> getproperty(legacy.report, k), _ACE_MATERIAL_FOLD),
                )
            end
            clock = (
                time = st.time,
                step = st.step,
                last_dt = st.last_dt,
                regrid_count = st.regrid_count,
            )
            latest = _ace_material_latest(
                st,
                old,
                state.phi,
                state.solve_report,
                report,
                st._configuration.dielectric_regions,
                configuration.dielectric_regions,
                clock,
            )
            regrid = previous === nothing ? nothing : previous.regrid
            series = (; count = Base.checked_add(count, 1), prefix, latest, regrid)
            history = _ace_material_history(st, old, count)
            phase = _ace_with_series(phase, series)
        else
            transition = (
                before_permittivity = deepcopy(old.operator.permittivity),
                before = _ace_physical_history(st, old),
                after_phi = copy(state.phi),
                after_solve_report = deepcopy(state.solve_report),
                report = report,
            )
            phase = merge(phase, (material_transition = transition,))
        end

        phi = copy(state.phi)
        _ace_physical_values(st, state, source)
        _ace_phase_check(
            st,
            state,
            history,
            phase;
            source,
            material_regions = configuration.dielectric_regions,
        )
        _ace_prepared(st, state, species, phi, history; material_transition = transition, series)
        st._material, st._configuration = material, configuration
        return _ace_publish!(st, state, phi, st._owners, st._components, st._counts, history, phase)
    finally
        _ace_release(st)
    end
end

include("adaptive_composite_profile_transition.jl")
