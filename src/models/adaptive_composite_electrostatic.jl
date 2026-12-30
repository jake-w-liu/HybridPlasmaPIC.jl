include("adaptive_composite_harmonic_profile.jl")

"Actual signed KDK work on the receipt's own Cartesian composite mesh."
struct AdaptiveCompositeESStepReport{D,T<:Union{Float32,Float64}}
    dt::T
    time_before::T
    time_after::T
    step_before::Int
    step_after::Int
    epoch_start_time::T
    epoch_start_step::Int
    refinements::Tuple
    kinetic_before::_CompositeQ
    kinetic_after::_CompositeQ
    field_before::_CompositeQ
    field_after::_CompositeQ
    source_work::_CompositeQ
    kick_work::_CompositeQ
    field_defect::_CompositeQ
    kick_defect::_CompositeQ
    trajectory_defect::_CompositeQ
    total_defect::_CompositeQ
    max_residual::_CompositeQ
    crossings::Vector{_AdaptiveCompositeCrossing{D}}
end
"Signed field-energy exchange of a completed-boundary mesh reconstruction."
struct AdaptiveCompositeESRegridReport{D,T<:Union{Float32,Float64}}
    time::T
    step::Int
    regrid::Int
    before_refinements::Tuple
    after_refinements::Tuple
    before_leaves::Int
    after_leaves::Int
    before_dofs::Int
    after_dofs::Int
    field_before::_CompositeQ
    field_after::_CompositeQ
    kinetic_before::_CompositeQ
    kinetic_after::_CompositeQ
    mesh_work::_CompositeQ
    before_inventory::NamedTuple
    after_inventory::NamedTuple
    max_residual::_CompositeQ
    selection::NamedTuple
end
struct _AdaptiveCompositePhysical{D,T<:Union{Float32,Float64}}
    mesh::CartesianAMRHierarchy{D,T}
    operator::_AdaptiveQ1Data
    species::Vector{_ElectrostaticHostParticle{D,T}}
    phi::Vector{T}
    bins::_CompositeParticleBins
    solve_report::AdaptiveCompositeESSolveReport{T}
    step_report::Union{Nothing,AdaptiveCompositeESStepReport{D,T}}
    transport::Union{Nothing,_PeriodicCompositeTransport{D,T}}
    background_density::Union{Nothing,_CompositeQ}
    electrode_voltage_energy::_CompositeQ
    last_electrode_work::_CompositeQ
    prior_work_phi::Union{Nothing,Vector{T}}
end
struct _ACEElectrodeProgram{N,T}
    steps::Tuple{Vararg{Int}}
    corners::Tuple{Vararg{NTuple{N,T}}}
end

# The shape checked at the last regrid or restore. Only immutable logical
# data survive. Do not retain the previous mesh or its validation copy.
struct _AcePreviousShape{D,T}
    nbase::NTuple{D,Int}
    L::NTuple{D,T}
    periodic::NTuple{D,Bool}
    neumann::NTuple{D,Bool}
    refinements::Tuple{Vararg{Tuple{Int,NTuple{D,Int}}}}
    leaves::Int
    dofs::Int
end

_ace_previous_shape(mesh, ::Nothing) = nothing
function _ace_previous_shape(
    mesh::CartesianAMRHierarchy{D,T},
    r::AdaptiveCompositeESRegridReport{D,T},
) where {D,T}
    return _AcePreviousShape{D,T}(
        mesh.nbase,
        mesh.L,
        mesh.periodic_axes,
        mesh.neumann_axes,
        r.before_refinements,
        r.before_leaves,
        r.before_dofs,
    )
end

mutable struct AdaptiveCompositeElectrostaticPIC{D,T<:Union{Float32,Float64},S,B,F}
    mesh::CartesianAMRHierarchy{D,T}
    phi::Vector{T}
    time::T
    step::Int
    last_dt::T
    initialized::Bool
    epoch_start_time::T
    epoch_start_step::Int
    regrid_count::Int
    initial_energy::_CompositeQ
    field_defect::_CompositeQ
    kick_defect::_CompositeQ
    trajectory_defect::_CompositeQ
    physical_defect::_CompositeQ
    mesh_work::_CompositeQ
    last_regrid_report::Union{Nothing,AdaptiveCompositeESRegridReport{D,T}}
    clouds::S
    background_charge::B
    rtol::T
    atol::T
    maxiter::Int
    periodic_neutrality::Symbol
    const electrode_gradient::NTuple{D,T}
    electrode_corners::Union{Nothing,NTuple{4,T},NTuple{8,T}}
    const electrode_program::Union{Nothing,_ACEElectrodeProgram{4,T},_ACEElectrodeProgram{8,T}}
    neumann_flux::Union{Nothing,NTuple{D,NTuple{2,_AcqNeumannFaceFlux}}}
    _material::Union{Nothing,_AcqMaterialRegions{D}}
    _initial_electrode_voltage_energy::_CompositeQ
    _electrode_regrid_offset::_CompositeQ
    _factors::F
    _configuration::NamedTuple
    _state::Union{Nothing,_AdaptiveCompositePhysical{D,T}}
    _history::Union{Nothing,NamedTuple}
    _previous_shape::Union{Nothing,_AcePreviousShape{D,T}}
    _regrid_witness::Union{Nothing,NamedTuple}
    _boundary_series::Union{Nothing,NamedTuple}
    _electrode_transition::Union{Nothing,NamedTuple}
    _material_transition::Union{Nothing,NamedTuple}
    harmonic_field::Union{NTuple{D,T},_ACEHarmonicProfile{D,T}}
    _harmonic_work::_CompositeQ
    _owners::Vector{_ElectrostaticHostParticle{D,T}}
    _components::Vector{Tuple}
    _counts::Vector{Int}
    _busy::Threads.Atomic{Bool}

    # Exact field types keep the implicit constructor's array/range
    # conversions out of inference.
    function AdaptiveCompositeElectrostaticPIC{D,T,S,B,F}(
        mesh::CartesianAMRHierarchy{D,T},
        phi::Vector{T},
        time::T,
        step::Int,
        last_dt::T,
        initialized::Bool,
        epoch_start_time::T,
        epoch_start_step::Int,
        regrid_count::Int,
        initial_energy::_CompositeQ,
        field_defect::_CompositeQ,
        kick_defect::_CompositeQ,
        trajectory_defect::_CompositeQ,
        physical_defect::_CompositeQ,
        mesh_work::_CompositeQ,
        last_regrid_report::Union{Nothing,AdaptiveCompositeESRegridReport{D,T}},
        clouds::S,
        background_charge::B,
        rtol::T,
        atol::T,
        maxiter::Int,
        periodic_neutrality::Symbol,
        electrode_gradient::NTuple{D,T},
        electrode_corners::Union{Nothing,NTuple{4,T},NTuple{8,T}},
        electrode_program::Union{Nothing,_ACEElectrodeProgram{4,T},_ACEElectrodeProgram{8,T}},
        neumann_flux::Union{Nothing,NTuple{D,NTuple{2,_AcqNeumannFaceFlux}}},
        _material::Union{Nothing,_AcqMaterialRegions{D}},
        _initial_electrode_voltage_energy::_CompositeQ,
        _electrode_regrid_offset::_CompositeQ,
        _factors::F,
        _configuration::NamedTuple,
        _state::Union{Nothing,_AdaptiveCompositePhysical{D,T}},
        _history::Union{Nothing,NamedTuple},
        _owners::Vector{_ElectrostaticHostParticle{D,T}},
        _components::Vector{Tuple},
        _counts::Vector{Int},
        _busy::Threads.Atomic{Bool},
    ) where {D,T,S,B,F}
        return new{D,T,S,B,F}(
            mesh,
            phi,
            time,
            step,
            last_dt,
            initialized,
            epoch_start_time,
            epoch_start_step,
            regrid_count,
            initial_energy,
            field_defect,
            kick_defect,
            trajectory_defect,
            physical_defect,
            mesh_work,
            last_regrid_report,
            clouds,
            background_charge,
            rtol,
            atol,
            maxiter,
            periodic_neutrality,
            electrode_gradient,
            electrode_corners,
            electrode_program,
            neumann_flux,
            _material,
            _initial_electrode_voltage_energy,
            _electrode_regrid_offset,
            _factors,
            _configuration,
            _state,
            _history,
            nothing,
            nothing,
            nothing,
            nothing,
            nothing,
            ntuple(_ -> zero(T), D),
            zero(_CompositeQ),
            _owners,
            _components,
            _counts,
            _busy,
        )
    end
end
_ace_electrode_active(st, corners = st.electrode_corners) =
    corners !== nothing || any(!iszero, st.electrode_gradient)
_ace_dielectric_electrode(st, material = st._material, corners = st.electrode_corners) =
    material !== nothing && _ace_electrode_active(st, corners)
_ace_profiled_neumann(flux) =
    flux !== nothing && any(pair -> any(face -> face isa Tuple, pair), flux)
_ace_profiled_neumann(st::AdaptiveCompositeElectrostaticPIC) =
    _ace_profiled_neumann(st.neumann_flux)
_ace_retains_work_field(
    st,
    flux = st.neumann_flux,
    material = st._material,
    corners = st.electrode_corners,
) = _ace_dielectric_electrode(st, material, corners) || _ace_profiled_neumann(flux)
_ace_carries_transport(st, flux = st.neumann_flux, corners = st.electrode_corners) =
    any(st.mesh.periodic_axes) || _ace_electrode_active(st, corners) || _ace_profiled_neumann(flux)
_ace_harmonic_active(st::AdaptiveCompositeElectrostaticPIC) =
    _ace_harmonic_active(st.harmonic_field)

# A uniform field with no grounded face is the cohomology class that a
# single-valued potential on the wrapped axes cannot represent.
function _ace_harmonic_configuration(mesh::CartesianAMRHierarchy{D}, input, ::Type{T}) where {D,T}
    input === nothing && return ntuple(_ -> zero(T), D)
    input isa NTuple{D,Real} || throw(
        ArgumentError("adaptive composite harmonic field requires one finite component per axis"),
    )
    field = ntuple(D) do d
        component = input[d]
        value = _require_finite_real("adaptive composite harmonic field", component, T)
        iszero(value) &&
            !_particle_stored_zero(component) &&
            throw(
                ArgumentError(
                    "a nonzero adaptive composite harmonic field component must survive conversion",
                ),
            )
        return iszero(value) ? zero(T) : value
    end
    all(iszero, field) && return field
    _camr_has_gauge(mesh) ||
        throw(ArgumentError("prescribed harmonic field requires a box without grounded faces"))
    for d = 1:D
        iszero(field[d]) ||
            mesh.periodic_axes[d] ||
            throw(ArgumentError("prescribed harmonic field must vanish on Neumann axes"))
    end
    return field
end

_ace_harmonic_source_time(st) = st.step * _exact_rational(st.last_dt)
_ace_harmonic_vector(st) =
    _ace_harmonic_pad(_ace_harmonic_at(st.harmonic_field, _ace_harmonic_source_time(st)))

function _ace_harmonic_pad(field::NTuple{D,_CompositeQ}) where {D}
    return ntuple(c -> c <= D ? field[c] : zero(_CompositeQ), 3)
end

# Exact work on each represented straight segment uses the time-average field.
function _ace_harmonic_path_work(
    st::AdaptiveCompositeElectrostaticPIC{D},
    species,
    transport,
    mean::NTuple{D,_CompositeQ},
) where {D}
    transport isa _PeriodicCompositeTransport{D} ||
        throw(ArgumentError("prescribed harmonic work requires a represented path receipt"))
    work = zero(_CompositeQ)
    for d = 1:D
        field = mean[d]
        iszero(field) && continue
        L = _exact_rational(st.mesh.L[d])
        for (s, ps) in enumerate(species), p in eachindex(ps.weight)
            charge = _yee_macrocharge(ps, p, Val(true))
            iszero(charge) && continue
            lifted = _exact_rational(ps.x[d][p]) + transport.winding[s][d][p] * L
            work += charge * field * (lifted - _exact_rational(transport.old_positions[s][d][p]))
        end
    end
    return work
end

function _ace_harmonic_path_work(st, species, transport, report::AdaptiveCompositeESStepReport)
    interval = _ace_harmonic_window(st.harmonic_field, report.step_before, report.dt)
    return _ace_harmonic_path_work(st, species, transport, interval.mean)
end

function _ace_check_manual_boundary_change(st)
    st.electrode_program === nothing || throw(
        ArgumentError(
            "adaptive composite electrode program fixes its boundary and material profiles",
        ),
    )
    _ace_harmonic_active(st) && throw(
        ArgumentError("prescribed harmonic field requires fixed vacuum homogeneous boundaries"),
    )
    return nothing
end

function _ace_corner_configuration(
    mesh::CartesianAMRHierarchy{D,T},
    values;
    explicit_zero::Bool = false,
) where {D,T}
    values === nothing && return nothing
    count = 1 << D
    values isa NTuple{count,Real} ||
        throw(ArgumentError("adaptive composite needs one electrode voltage per box corner"))
    for d = 1:D
        _camr_grounded_axis(mesh, d) && continue
        mask = 1 << (d - 1)
        for i = 0:(count-1)
            (i & mask) == 0 || continue
            values[i+1] == values[(i|mask)+1] || throw(
                ArgumentError(
                    "adaptive composite electrode voltage must be constant along periodic and Neumann axes",
                ),
            )
        end
    end
    corners = map(values) do voltage
        value = _require_finite_real("adaptive composite electrode voltage", voltage, T)
        iszero(value) &&
            !_particle_stored_zero(voltage) &&
            throw(
                ArgumentError(
                    "a nonzero adaptive composite electrode voltage must survive conversion",
                ),
            )
        iszero(value) ? zero(T) : value
    end
    !explicit_zero && all(iszero, corners) && return nothing
    _camr_has_gauge(mesh) &&
        throw(ArgumentError("adaptive composite electrode voltage requires a conducting axis"))
    return corners
end

function _ace_electrode_program(mesh::CartesianAMRHierarchy{D,T}, input) where {D,T}
    input === nothing && return nothing
    input isa NamedTuple &&
        length(input) == 2 &&
        haskey(input, :steps) &&
        haskey(input, :corners) || throw(
        ArgumentError("adaptive composite electrode program requires steps and corner profiles"),
    )
    input.steps isa Union{Tuple,AbstractVector} &&
        input.corners isa Union{Tuple,AbstractVector} &&
        length(input.steps) == length(input.corners) &&
        !isempty(input.steps) ||
        throw(ArgumentError("adaptive composite program needs matched nonempty steps and profiles"))
    steps = map(Tuple(input.steps)) do step
        step isa Integer && !(step isa Bool) && 0 <= step <= typemax(Int) || throw(
            ArgumentError("adaptive composite electrode knots require nonnegative Int steps"),
        )
        return Int(step)
    end
    first(steps) == 0 && all(i -> steps[i] > steps[i-1], 2:length(steps)) ||
        throw(ArgumentError("adaptive composite electrode steps must increase strictly from zero"))
    corners = map(Tuple(input.corners)) do profile
        profile === nothing && throw(
            ArgumentError("adaptive composite electrode knots require explicit corner voltages"),
        )
        return _ace_corner_configuration(mesh, profile; explicit_zero = true)
    end
    # Identical samples leave the original phase and boundary ledger intact.
    indices = Tuple(findall(i -> i == 1 || !isequal(corners[i], corners[i-1]), eachindex(corners)))
    return _ACEElectrodeProgram{1 << D,T}(
        map(i -> steps[i], indices),
        map(i -> corners[i], indices),
    )
end

function _ace_electrode_program_index(program::_ACEElectrodeProgram, step)
    lo, hi = 1, length(program.steps)
    while lo < hi
        mid = lo + cld(hi - lo, 2)
        if program.steps[mid] <= step
            lo = mid
        else
            hi = mid - 1
        end
    end
    return lo
end

function _ace_program_corners(st, step)
    program = st.electrode_program
    program === nothing && return st.electrode_corners
    return program.corners[_ace_electrode_program_index(program, step)]
end

function _ace_neumann_density(value)
    value isa Union{Integer,Rational,Float32,Float64} && isfinite(value) ||
        throw(ArgumentError("adaptive composite Neumann flux must be finite"))
    return deepcopy(_exact_rational(value))
end
function _ace_neumann_face_profile(mesh, axes, face)
    face isa Real && return _ace_neumann_density(face)
    count = 1 << length(axes)
    face isa NTuple{count,Real} || throw(
        ArgumentError("adaptive composite Neumann face needs one density per physical face corner"),
    )
    corners = map(_ace_neumann_density, face)
    all(==(first(corners)), corners) && return first(corners)
    for (j, d) in enumerate(axes)
        mesh.periodic_axes[d] || continue
        mask = 1 << (j - 1)
        for i = 0:(count-1)
            iszero(i & mask) || continue
            corners[i+1] == corners[(i|mask)+1] || throw(
                ArgumentError(
                    "adaptive composite Neumann profile must match across periodic seams",
                ),
            )
        end
    end
    return corners
end
function _ace_neumann_configuration(mesh::CartesianAMRHierarchy{D}, input) where {D}
    input === nothing && return nothing
    input isa NTuple{D,Tuple{Any,Any}} || throw(
        ArgumentError("adaptive composite Neumann flux requires one (lower, upper) pair per axis"),
    )
    zero_face(face) = face isa _CompositeQ && iszero(face)
    result = ntuple(D) do d
        axes = _acq_tangential_axes(Val(D), d)
        pair = map(face -> _ace_neumann_face_profile(mesh, axes, face), input[d])
        mesh.neumann_axes[d] ||
            all(zero_face, pair) ||
            throw(ArgumentError("nonzero outward displacement flux requires a Neumann axis"))
        return pair
    end
    return all(pair -> all(zero_face, pair), result) ? nothing : result
end

function _ace_configuration(
    st::AdaptiveCompositeElectrostaticPIC,
    flux = st.neumann_flux;
    corners = st.electrode_corners,
    permittivity_regions = st._material,
)
    st.periodic_neutrality in (:require, :neutralize) &&
        (_camr_has_gauge(st.mesh) || st.periodic_neutrality === :require) ||
        throw(ArgumentError("adaptive composite neutrality policy does not match its boundary"))
    base = (
        D = length(st.mesh.nbase),
        T = eltype(st.phi),
        nbase = st.mesh.nbase,
        lengths = map(_sce_ieee_config, st.mesh.L),
        ratio = 2,
        ghosts = 0,
        clouds = map(c -> _sce_ieee_config(c.half_width), st.clouds),
        background = _sce_ieee_config(st.background_charge),
        factors = map(pair -> map(_sce_ieee_config, pair), st._factors),
        rtol = _sce_ieee_config(st.rtol),
        atol = _sce_ieee_config(st.atol),
        maxiter = st.maxiter,
        boundary = :grounded_closest_point_bound_tails_v1,
        field = :constrained_q1_original_gradient_v1,
        solve = :cold_scaled_jacobi_cg_original_residual_v1,
        force = :original_tensor_cloud_boris_v1,
        phase = :synchronous_global_fixed_duration_v1,
        adaptation = :multilevel_curvature_hysteresis_v1,
        arithmetic = :nearest_gradual,
        events = :strict_straight_path_interior_v1,
    )
    if any(st.mesh.neumann_axes)
        base = merge(
            base,
            (
                boundary = :homogeneous_neumann_folded_cloud_v1,
                field = :constrained_q1_natural_faces_original_gradient_v1,
                events = any(st.mesh.periodic_axes) ?
                         :represented_axis_lifts_strict_nonperiodic_v1 : base.events,
                periodic_axes = st.mesh.periodic_axes,
                neumann_axes = st.mesh.neumann_axes,
                periodic_neutrality = st.periodic_neutrality,
                gauge = _camr_has_gauge(st.mesh) ? :origin_master_zero_v1 : :none,
                periodization = :exact_integer_cubic_bands_v1,
            ),
        )
    elseif st.mesh.periodic
        base = merge(
            base,
            (
                boundary = :periodic_torus_v1,
                field = :periodic_constrained_q1_original_gradient_v1,
                events = :represented_lifted_multitile_v1,
                periodic_neutrality = st.periodic_neutrality,
                gauge = :origin_master_zero_v1,
                harmonic_field = :zero_periodic_gradient_v1,
                periodization = :exact_integer_cubic_bands_v1,
            ),
        )
    elseif any(st.mesh.periodic_axes)
        base = merge(
            base,
            (
                boundary = :mixed_periodic_grounded_bound_tails_v1,
                events = :represented_axis_lifts_grounded_interior_v1,
                periodic_axes = st.mesh.periodic_axes,
                periodization = :exact_integer_cubic_bands_v1,
            ),
        )
    end
    if flux !== nothing
        boundary =
            _ace_profiled_neumann(flux) ? :fixed_multiaffine_neumann_folded_cloud_v1 :
            :fixed_displacement_neumann_folded_cloud_v1
        base = merge(base, (; boundary, neumann_flux = deepcopy(flux)))
    end
    if permittivity_regions !== nothing
        reuse_regions =
            st._material === permittivity_regions && haskey(st._configuration, :dielectric_regions)
        regions = if reuse_regions
            recorded = st._configuration.dielectric_regions
            recorded isa Vector{eltype(permittivity_regions)} &&
                length(recorded) == length(permittivity_regions) || throw(
                ArgumentError("adaptive composite dielectric material region inventory changed"),
            )
            for (i, region) in enumerate(recorded)
                original = get(permittivity_regions, region.first, nothing)
                original == region.second &&
                    (i == 1 || isless(recorded[i-1].first, region.first)) || throw(
                    ArgumentError("adaptive composite dielectric material regions changed"),
                )
            end
            recorded
        else
            sort!(collect(permittivity_regions); by = first)
        end
        material = if _acq_full_tensor_material(permittivity_regions)
            :fixed_symmetric_tensor_relative_permittivity_v1
        elseif _acq_orthotropic_material(permittivity_regions)
            :fixed_axis_diagonal_relative_permittivity_v1
        else
            :fixed_scalar_relative_permittivity_v1
        end
        base = merge(base, (; material, dielectric_regions = regions))
    end
    profile = st.harmonic_field
    if profile isa _ACEHarmonicProfile
        base = merge(
            base,
            (
                harmonic_field = :prescribed_profiled_uniform_periodic_path_work_v1,
                harmonic_times = map(_sce_ieee_config, profile.times),
                harmonic_samples = map(row -> map(_sce_ieee_config, row), profile.fields),
            ),
        )
    elseif _ace_harmonic_active(profile)
        base = merge(
            base,
            (
                harmonic_field = :prescribed_uniform_periodic_path_work_v1,
                harmonic_electric_field = map(_sce_ieee_config, profile),
            ),
        )
    end
    program = st.electrode_program
    program === nothing || return merge(
        base,
        (
            electrode = :completed_step_multiaffine_dirichlet_program_v1,
            electrode_steps = program.steps,
            electrode_samples = program.corners,
        ),
    )
    _ace_electrode_active(st, corners) || return base
    corners === nothing || return merge(
        base,
        (
            electrode = :fixed_multiaffine_dirichlet_v1,
            electrode_corners = map(_sce_ieee_config, corners),
        ),
    )
    return merge(
        base,
        (
            electrode = :fixed_affine_dirichlet_v1,
            electrode_gradient = map(_sce_ieee_config, st.electrode_gradient),
        ),
    )
end
function _ace_populations(species, ::Val{D}, ::Type{T}) where {D,T}
    species isa AbstractVector ||
        throw(ArgumentError("adaptive composite populations require an ordered vector"))
    Base.require_one_based_indexing(species)
    for ps in species
        ps isa _ElectrostaticHostParticle{D,T} || throw(
            ArgumentError(
                "adaptive composite particles require D-dimensional ordinary Vector storage at mesh precision",
            ),
        )
        _check_particle_storage_axes(ps)
        _require_particle_ordinary_stores(ps, "adaptive composite ES")
    end
    return nothing
end
function _ace_values(mesh::CartesianAMRHierarchy{D,T}, species, factors) where {D,T}
    _ace_populations(species, Val(D), T)
    length(species) == length(factors) ||
        throw(ArgumentError("adaptive composite ordered population count changed"))
    for (ps, original) in zip(species, factors)
        isequal(_validated_charge_mass(ps), original) ||
            throw(ArgumentError("adaptive composite original q/m differ from construction"))
        all(v -> all(isfinite, v), ps.v) ||
            throw(ArgumentError("adaptive composite velocity is nonfinite"))
        all(w -> isfinite(w) && _stored_nonnegative(w), ps.weight) ||
            throw(ArgumentError("adaptive composite weights must be finite nonnegative"))
        for p in eachindex(ps.weight)
            all(d -> isfinite(ps.x[d][p]), 1:D) ||
                throw(ArgumentError("adaptive composite position is nonfinite"))
            _camr_locate(mesh, ntuple(d -> ps.x[d][p], Val(D)))
        end
    end
    return nothing
end
function _ace_copy(species, ::Val{D}, ::Type{T}) where {D,T}
    out = _ElectrostaticHostParticle{D,T}[]
    _pic_prepare_species_stages!(out, species)
    return out
end
function _ace_species_equal(a, b)
    length(a) == length(b) || return false
    return all(zip(a, b)) do pair
        left, right = pair
        isequal((left.q, left.m), (right.q, right.m)) && all(
            p -> isequal(p[1], p[2]),
            zip(_sce_particle_arrays(left), _sce_particle_arrays(right)),
        )
    end
end
function _ace_independent(arrays)
    _particle_arrays_overlap(arrays) &&
        throw(ArgumentError("adaptive composite physical/private/history storage roles overlap"))
    return nothing
end
function _ace_particle_arrays(species)
    arrays = Any[]
    for ps in species
        append!(arrays, _sce_particle_arrays(ps))
    end
    return arrays
end
function _ace_physical_arrays(state; geometry = true)
    arrays = _ace_particle_arrays(state.species)
    push!(arrays, state.phi)
    append!(arrays, (state.bins.offsets, state.bins.species, state.bins.particle))
    state.step_report === nothing || push!(arrays, state.step_report.crossings)
    state.transport === nothing || append!(arrays, _pacc_transport_arrays(state.transport))
    state.prior_work_phi === nothing || push!(arrays, state.prior_work_phi)
    if geometry
        append!(arrays, _camr_arrays(state.mesh))
        _ace_operator_arrays!(arrays, state.operator)
    end
    return arrays
end
function _ace_operator_arrays!(arrays, operator)
    push!(arrays, operator.stencils, operator.stencil_index, operator.diagonal)
    append!(arrays, operator.stencils)
    push!(arrays, operator.integers.stencils, operator.integers.rows)
    append!(arrays, operator.integers.stencils, operator.integers.rows)
    operator.permittivity === nothing || push!(arrays, operator.permittivity)
    operator.neumann_load === nothing || push!(arrays, operator.neumann_load)
    electrode = operator.electrode
    electrode === nothing || push!(arrays, electrode.master, electrode.raw, electrode.reaction)
    return arrays
end
function _ace_live_arrays(st, species)
    arrays = _ace_particle_arrays(species)
    push!(arrays, st.phi, st._counts)
    st._material === nothing || push!(arrays, st._configuration.dielectric_regions)
    profile = st.harmonic_field
    if profile isa _ACEHarmonicProfile
        push!(
            arrays,
            profile.times,
            profile.fields,
            st._configuration.harmonic_times,
            st._configuration.harmonic_samples,
        )
    end
    append!(arrays, _camr_arrays(st.mesh))
    if st._state !== nothing
        append!(arrays, _ace_physical_arrays(st._state; geometry = false))
        _ace_operator_arrays!(arrays, st._state.operator)
    end
    st._history === nothing || append!(arrays, _ace_history_arrays(st._history, st))
    witness = st._regrid_witness
    witness === nothing || append!(arrays, _ace_regrid_witness_arrays(witness, st))
    series = st._boundary_series
    series === nothing || append!(arrays, _ace_series_arrays(series, st))
    voltage = st._electrode_transition
    voltage === nothing || append!(arrays, _ace_electrode_transition_arrays(voltage, st))
    material_transition = st._material_transition
    material_transition === nothing ||
        append!(arrays, _ace_material_transition_arrays(material_transition, st))
    return arrays
end
function _ace_storage(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species;
    binding = true,
    counts = true,
) where {D,T}
    _sce_mode()
    _camr_validate(st.mesh)
    _ace_populations(species, Val(D), T)
    (st._state === nothing || st.mesh === st._state.mesh) ||
        throw(ArgumentError("adaptive composite physical mesh binding changed"))
    isequal(st._configuration, _ace_configuration(st)) ||
        throw(ArgumentError("adaptive composite immutable configuration changed"))
    st._state === nothing || _acq_validate(
        st._state.operator,
        st.mesh,
        st.electrode_gradient,
        st.electrode_corners,
        st._material,
        st.neumann_flux,
    )
    st.phi isa Vector{T} && length(st.phi) == length(st.mesh.free) ||
        throw(DimensionMismatch("adaptive composite public potential storage changed"))
    length(species) == length(st._factors) ||
        throw(ArgumentError("adaptive composite population count differs"))
    if binding
        length(st._owners) == length(st._components) == length(st._counts) == length(species) ||
            throw(ArgumentError("adaptive composite binding metadata changed"))
        for (i, ps) in enumerate(species)
            ps === st._owners[i] &&
                length(st._components[i]) == D + 6 &&
                all(p -> p[1] === p[2], zip(_sce_particle_arrays(ps), st._components[i])) || throw(
                ArgumentError(
                    "adaptive composite population/component identity changed; call init!",
                ),
            )
            counts &&
                length(ps.weight) != st._counts[i] &&
                throw(ArgumentError("adaptive composite particle count changed; call init!"))
        end
    end
    _ace_independent(_ace_live_arrays(st, species))
    return nothing
end
function _ace_acquire(st)
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("adaptive composite ES already has an active operation"))
    return nothing
end
_ace_release(st) = (Threads.atomic_xchg!(st._busy, false); nothing)
function _ace_source(st, mesh, species, flux = st.neumann_flux)
    outward_flux = _camr_has_gauge(mesh) ? _acq_neumann_total(mesh, flux) : zero(_CompositeQ)
    return _acc_source(
        mesh,
        species,
        st.clouds,
        st.background_charge;
        periodic_neutrality = st.periodic_neutrality,
        outward_flux,
    )
end
function _ace_operator(
    st,
    mesh,
    flux = st.neumann_flux;
    corners = st.electrode_corners,
    material = st._material,
)
    return _acq_data(mesh, st.electrode_gradient, corners, material, flux)
end
function _ace_physical(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    mesh,
    species;
    flux = st.neumann_flux,
    operator = _ace_operator(st, mesh, flux),
) where {D,T}
    _ace_values(mesh, species, st._factors)
    source = _ace_source(st, mesh, species, flux)
    phi, report = _acq_solve(operator, source.total, st.rtol, st.atol, st.maxiter)
    _acq_means(operator, mesh, phi)
    state = _AdaptiveCompositePhysical{D,T}(
        mesh,
        operator,
        species,
        phi,
        _acc_bins(species, mesh),
        report,
        nothing,
        nothing,
        source isa _GaugedCompositeSource ? source.background_density : nothing,
        _acq_electrode_energy(operator, phi, source.total),
        zero(_CompositeQ),
        nothing,
    )
    return state, source
end
# The boundary storage guard validates the bound old mesh/operator and their
# array roles. New topology is built by CartesianAMRHierarchy and _acq_data.
# This check admits the represented values without rebuilding either cache.
function _ace_physical_values(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    state::_AdaptiveCompositePhysical{D,T},
    source = nothing;
    flux = st.neumann_flux,
    corners = st.electrode_corners,
) where {D,T}
    _ace_values(state.mesh, state.species, st._factors)
    length(state.phi) == length(state.mesh.free) && all(isfinite, state.phi) ||
        throw(ArgumentError("adaptive composite physical potential is invalid"))
    source === nothing && (source = _ace_source(st, state.mesh, state.species, flux))
    _acq_report(
        state.operator,
        state.phi,
        source.total,
        state.solve_report,
        st.rtol,
        st.atol,
        st.maxiter,
    )
    if _camr_has_gauge(state.mesh)
        # The bound background belongs to the source admissible in the constant null mode.
        _sce_q_finite(state.background_density) &&
            state.background_density == source.background_density ||
            throw(ArgumentError("gauged composite bound background density differs"))
    else
        state.background_density === nothing ||
            throw(ArgumentError("grounded composite has gauged background state"))
    end
    prior = state.prior_work_phi
    if _ace_retains_work_field(st, flux, state.operator.permittivity, corners) &&
       state.step_report !== nothing
        prior isa Vector{T} && length(prior) == length(state.phi) && all(isfinite, prior) ||
            throw(ArgumentError("adaptive composite prior work field is invalid"))
    else
        prior === nothing ||
            throw(ArgumentError("adaptive composite contains an unexpected prior work field"))
    end
    _sce_q_finite(state.last_electrode_work) &&
        (state.step_report !== nothing || iszero(state.last_electrode_work)) &&
        (_ace_electrode_active(st, corners) || iszero(state.last_electrode_work)) &&
        state.electrode_voltage_energy ==
        _acq_electrode_energy(state.operator, state.phi, source.total) ||
        throw(ArgumentError("adaptive composite electrode energy or last work differs"))
    _acq_means(state.operator, state.mesh, state.phi)
    _acc_validate_bins(state.bins, state.species, state.mesh)
    return source
end
_ace_energy(state) =
    _kinetic_energy_rational(state.species) + _acq_energy(state.operator, state.phi)
_ace_residual(state, source) = _acq_residual(state.operator, state.phi, source.total)
function _ace_neumann_inventory(state, inventory, outward_flux)
    state.operator.neumann_load === nothing && return inventory
    return merge(inventory, (; prescribed_neumann_flux = outward_flux))
end
function _ace_inventory(state, source::_AdaptiveCompositeSource)
    reaction, free = _ace_residual(state, source)
    wall = sum(reaction[state.mesh.boundary]; init = zero(_CompositeQ))
    tail = sum(source.tail; init = zero(_CompositeQ))
    background = sum(source.background; init = zero(_CompositeQ))
    inside = sum(source.inside; init = zero(_CompositeQ))
    full = sum(source.strata; init = zero(_CompositeQ))
    residual = sum(free; init = zero(_CompositeQ))
    outward_flux = _acq_neumann_total(state.operator)
    full + background + wall + residual == outward_flux &&
        inside + background + wall + tail + residual == outward_flux ||
        throw(ArgumentError("adaptive composite weak conductor charge closure failed"))
    inventory = (
        particle = full,
        inside = inside,
        tail = tail,
        strata = Tuple(source.strata),
        background = background,
        free_conductor = wall,
        net_wall = wall + tail,
        free_residual_sum = residual,
    )
    return _ace_neumann_inventory(state, inventory, outward_flux)
end
function _ace_inventory(state, source::_GaugedCompositeSource)
    residual, _ = _acq_residual(state.operator, state.phi, source.total)
    particle = sum(source.particle; init = zero(_CompositeQ))
    background = sum(source.background; init = zero(_CompositeQ))
    total = sum(source.total; init = zero(_CompositeQ))
    residual_sum = sum(residual; init = zero(_CompositeQ))
    outward_flux = _acq_neumann_total(state.operator)
    particle + background == total == outward_flux &&
        background == source.declared_background + source.neutralizing_charge &&
        iszero(residual_sum) ||
        throw(ArgumentError("gauged composite physical charge/null-mode closure failed"))
    inventory = (
        particle = particle,
        declared_background = source.declared_background,
        neutralizing_charge = source.neutralizing_charge,
        background = background,
        source_total = total,
        gauge_residual = residual[state.mesh.gauge],
        full_residual_sum = residual_sum,
    )
    return _ace_neumann_inventory(state, inventory, outward_flux)
end

@inline function _ace_clamped_first_moment(x, width, denominator, L)
    return _yee_cloud_R(x, width, denominator) - _yee_cloud_R(x - L, width, denominator)
end

function _ace_electrode_path_work(st, state, ::Nothing)
    # Collapse the tensor integral along each nonzero slope direction. The
    # upper endpoint moment on [0,L] includes the clamped upper tail, so its
    # physical moment is R(x) - R(x-L), where R' is the cloud CDF.
    work = zero(_CompositeQ)
    old_positions = state.transport.old_positions
    for d in eachindex(st.electrode_gradient)
        slope = _exact_rational(st.electrode_gradient[d])
        iszero(slope) && continue
        L = _exact_rational(state.mesh.L[d])
        width = _exact_rational(st.clouds[d].half_width)
        denominator = 2width^2
        moment(x) = _ace_clamped_first_moment(x, width, denominator, L)
        for (s, ps) in enumerate(state.species), p in eachindex(ps.weight)
            charge = _yee_macrocharge(ps, p, Val(true))
            iszero(charge) && continue
            x0, x1 = _exact_rational(old_positions[s][d][p]), _exact_rational(ps.x[d][p])
            x0 == x1 || (work += charge * slope * (moment(x0) - moment(x1)))
        end
    end
    return work
end

function _ace_electrode_path_work(
    st::AdaptiveCompositeElectrostaticPIC{D},
    state,
    corners::Tuple,
) where {D}
    # A product of normalized Q1 one-axis weights averages as the product
    # of their individual averages under the independent tensor clouds.
    values = map(_exact_rational, corners)
    lengths = map(_exact_rational, state.mesh.L)
    widths = map(cloud -> _exact_rational(cloud.half_width), st.clouds)
    denominators = map(a -> 2a^2, widths)
    grounded = ntuple(d -> _camr_grounded_axis(state.mesh, d), D)
    old_positions = state.transport.old_positions
    function average_voltage(positions, p)
        means = ntuple(D) do d
            grounded[d] || return zero(_CompositeQ)
            x = _exact_rational(positions[d][p])
            return _ace_clamped_first_moment(x, widths[d], denominators[d], lengths[d]) / lengths[d]
        end
        return _acq_corner_value(values, means)
    end
    work = zero(_CompositeQ)
    for (s, ps) in enumerate(state.species), p in eachindex(ps.weight)
        charge = _yee_macrocharge(ps, p, Val(true))
        iszero(charge) && continue
        work += charge * (average_voltage(old_positions[s], p) - average_voltage(ps.x, p))
    end
    return work
end

function _ace_source_work(data, u0, u1, b0, b1)
    work = -sum(i -> (u0[i] + u1[i]) * (b1[i] - b0[i]) / 2, eachindex(u0); init = zero(_CompositeQ))
    electrode = data.electrode
    if data.permittivity !== nothing && electrode !== nothing
        # The conductor reaction work includes the boundary/free cross
        # term. Move it from the source pairing to the electrode ledger.
        work -= sum(
            i -> electrode.reaction[i] * (u1[i] - u0[i]),
            data.mesh.free;
            init = zero(_CompositeQ),
        )
    end
    return work
end

function _ace_verify_step_work(st, state, source, prior_source, flux)
    mesh, data = state.mesh, state.operator
    b1 = source === nothing ? _ace_source(st, mesh, state.species, flux).total : source.total
    if prior_source === nothing
        prior = _ace_copy(state.species, Val(length(mesh.L)), eltype(state.phi))
        for (ps, positions) in zip(prior, state.transport.old_positions)
            foreach(copyto!, ps.x, positions)
        end
        prior_source = _ace_source(st, mesh, prior, flux)
    end
    b0, phi0, phi1 = prior_source.total, state.prior_work_phi, state.phi
    all_residual, free_residual = _acq_residual(data, phi0, b0)
    residual = _camr_has_gauge(mesh) ? all_residual : free_residual
    target = _acq_charge_target(_acq_charge_norm(data, _acq_charge_rhs(data, b0)), st.rtol, st.atol)
    _acq_max(residual) <= target ||
        throw(ArgumentError("adaptive composite prior work field fails original Gauss"))
    u0, u1 = _acq_master_potential(mesh, phi0), _acq_master_potential(mesh, phi1)
    report = state.step_report
    report.field_before == _acq_energy(data, phi0) &&
        report.source_work == _ace_source_work(data, u0, u1, b0, b1) &&
        state.last_electrode_work ==
        _acq_electrode_energy(data, phi0, b0) - state.electrode_voltage_energy ||
        throw(ArgumentError("adaptive composite step work differs from its original rows"))
    return nothing
end

function _ace_step_report(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    state,
    time,
    step,
    dt,
    epoch_time,
    epoch_step;
    source = nothing,
    prior_source = nothing,
    flux = st.neumann_flux,
    corners = st.electrode_corners,
) where {D,T}
    report = state.step_report
    report isa AdaptiveCompositeESStepReport{D,T} ||
        throw(ArgumentError("adaptive composite last step receipt is absent"))
    isequal(report.dt, dt) &&
        report.time_after === time &&
        report.step_after == step &&
        report.step_before == step - 1 &&
        report.epoch_start_time === epoch_time &&
        report.epoch_start_step == epoch_step &&
        isequal(report.refinements, state.mesh.refinements) ||
        throw(ArgumentError("adaptive composite last step chronology differs"))
    next, count = _validated_step_clock(report.time_before, report.step_before, dt)
    epoch_interval_valid =
        report.step_before == epoch_step ? isequal(report.time_before, epoch_time) :
        report.time_before > epoch_time
    isequal(next, time) && count == step && report.time_before < time && epoch_interval_valid ||
        throw(ArgumentError("adaptive composite last step interval is invalid"))
    values = (
        report.kinetic_before,
        report.kinetic_after,
        report.field_before,
        report.field_after,
        report.source_work,
        report.kick_work,
        report.field_defect,
        report.kick_defect,
        report.trajectory_defect,
        report.total_defect,
        report.max_residual,
    )
    all(_sce_q_finite, values) &&
        all(>=(zero(_CompositeQ)), values[1:4]) &&
        report.max_residual >= 0 ||
        throw(ArgumentError("adaptive composite step exact scalars are invalid"))
    du, dk = report.field_after - report.field_before, report.kinetic_after - report.kinetic_before
    electrode_work = state.last_electrode_work
    # The harmonic path work needs the represented transport, which is
    # verified below before that identity is checked.
    harmonic = _ace_harmonic_active(st)
    harmonic || _ace_step_identities(report, du, dk, electrode_work)
    report.field_after == _acq_energy(state.operator, state.phi) &&
        report.kinetic_after == _kinetic_energy_rational(state.species) &&
        report.max_residual == state.solve_report.max_residual || throw(
        ArgumentError("adaptive composite step receipt does not match its ending physical state"),
    )
    for event in report.crossings
        1 <= event.population <= length(state.species) &&
            1 <= event.particle <= length(state.species[event.population].weight) &&
            0 <= event.parameter <= 1 &&
            _sce_q_finite(event.parameter) &&
            1 <= event.from <= length(state.mesh.addresses) &&
            1 <= event.to <= length(state.mesh.addresses) &&
            event.from != event.to &&
            any(event.axes) ||
            throw(ArgumentError("adaptive composite crossing receipt is invalid"))
    end
    if _ace_carries_transport(st, flux, corners)
        _pacc_transport_check(state.mesh, state.species, state.transport, report)
        material = state.operator.permittivity
        _ace_retains_work_field(st, flux, material, corners) &&
            _ace_verify_step_work(st, state, source, prior_source, flux)
        if !_ace_dielectric_electrode(st, material, corners) && _ace_electrode_active(st, corners)
            electrode_work == _ace_electrode_path_work(st, state, corners) || throw(
                ArgumentError("adaptive composite electrode work differs from the stored path"),
            )
        end
    else
        state.transport === nothing ||
            throw(ArgumentError("composite state without transport has a stored path receipt"))
    end
    if harmonic
        external =
            electrode_work + _ace_harmonic_path_work(st, state.species, state.transport, report)
        _ace_step_identities(report, du, dk, external)
    end
    return nothing
end
function _ace_step_identities(report, du, dk, external)
    du + report.source_work == report.field_defect &&
        dk - report.kick_work == report.kick_defect &&
        report.kick_work - report.source_work - external == report.trajectory_defect &&
        du + dk - external ==
        report.total_defect ==
        report.field_defect + report.kick_defect + report.trajectory_defect ||
        throw(ArgumentError("adaptive composite step work identities differ"))
    return nothing
end
function _ace_with_harmonic_phase(st, phase, value)
    _ace_harmonic_active(st) || return phase
    return merge(phase, (harmonic_work = value,))
end
function _ace_phase(st; include_transition::Bool = true)
    phase = (
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        epoch_start_time = st.epoch_start_time,
        epoch_start_step = st.epoch_start_step,
        regrid_count = st.regrid_count,
        initial_energy = st.initial_energy,
        field_defect = st.field_defect,
        kick_defect = st.kick_defect,
        trajectory_defect = st.trajectory_defect,
        physical_defect = st.physical_defect,
        mesh_work = st.mesh_work,
        last_regrid_report = st.last_regrid_report,
    )
    phase = _ace_with_electrode_phase(
        st,
        phase,
        st._initial_electrode_voltage_energy,
        st._electrode_regrid_offset;
        vacuum_history = _ace_vacuum_series(st._boundary_series),
        corner_history = _ace_corner_series(st._boundary_series),
    )
    phase = _ace_with_harmonic_phase(st, phase, st._harmonic_work)
    include_transition || return phase
    material_transition = st._material_transition
    material_transition === nothing || return merge(phase, (; material_transition))
    voltage = st._electrode_transition
    voltage === nothing || return merge(phase, (; electrode_transition = voltage))
    series = st._boundary_series
    series === nothing || return _ace_with_series(phase, series)
    witness = st._regrid_witness
    return witness === nothing ? phase : merge(phase, (; regrid_witness = witness))
end

function _ace_with_electrode_phase(
    st,
    phase,
    initial_voltage_energy,
    offset = zero(_CompositeQ);
    vacuum_history = false,
    corner_history = false,
)
    (_ace_electrode_active(st) || corner_history) || return phase
    phase = merge(phase, (initial_electrode_voltage_energy = initial_voltage_energy,))
    (_ace_dielectric_electrode(st) || vacuum_history || corner_history) || return phase
    return merge(phase, (electrode_regrid_offset = offset,))
end

const _ACE_NEUMANN_FOLD =
    (:neumann_work, :electrode_work, :residual_work, :electrode_reference_jump)
const _ACE_MATERIAL_FOLD =
    (:material_work, :electrode_work, :residual_work, :electrode_reference_jump)
const _ACE_PROFILE_FOLD = (:material_work, _ACE_NEUMANN_FOLD...)
_ace_material_series(::Nothing) = false
_ace_material_series(series) = haskey(series.latest, :before_material)
_ace_profile_series(series) = _ace_material_series(series) && _ace_composed_series(series)
_ace_vacuum_series(::Nothing) = false
_ace_vacuum_series(series) = haskey(series, :first_vacuum_transition)
_ace_corner_series(::Nothing) = false
_ace_corner_series(series) = haskey(series, :first_corner_transition)
_ace_profile_allows_vacuum(series) = _ace_vacuum_series(series) || _ace_corner_series(series)
_ace_series(phase) =
    get(phase, :profile_series, get(phase, :material_series, get(phase, :neumann_series, nothing)))
function _ace_with_series(phase, series)
    _ace_profile_series(series) && return merge(phase, (; profile_series = series))
    _ace_material_series(series) && return merge(phase, (; material_series = series))
    return merge(phase, (; neumann_series = series))
end

function _ace_series_totals(series)
    prefix, report = series.prefix, series.latest.report
    fields =
        _ace_profile_series(series) ? _ACE_PROFILE_FOLD :
        _ace_material_series(series) ? _ACE_MATERIAL_FOLD : _ACE_NEUMANN_FOLD
    values = map(k -> getproperty(prefix, k) + getproperty(report, k), fields)
    return NamedTuple{fields}(values)
end

function _ace_single_boundary_transition(phase)
    voltage = get(phase, :electrode_transition, nothing)
    return voltage === nothing ? get(phase, :material_transition, nothing) : voltage
end

function _ace_electrode_cumulative(phase, state)
    initial = get(phase, :initial_electrode_voltage_energy, zero(_CompositeQ))
    offset = get(phase, :electrode_regrid_offset, zero(_CompositeQ))
    cumulative = initial - state.electrode_voltage_energy - offset
    series = _ace_series(phase)
    if series !== nothing
        return cumulative - series.prefix.electrode_reference_jump -
               series.latest.report.electrode_reference_jump
    end
    transition = _ace_single_boundary_transition(phase)
    transition === nothing && return cumulative
    return cumulative - transition.report.electrode_reference_jump
end

function _ace_without_boundary_exchange(energy, phase)
    series = _ace_series(phase)
    if series !== nothing
        totals = _ace_series_totals(series)
        z = zero(_CompositeQ)
        material_work = get(totals, :material_work, z)
        neumann_work = get(totals, :neumann_work, z)
        return energy -
               (material_work + neumann_work + totals.electrode_work + totals.residual_work)
    end
    transition = _ace_single_boundary_transition(phase)
    transition === nothing && return energy
    return energy - (transition.report.field_after - transition.report.field_before)
end

function _ace_retained_history(phase, history)
    history === nothing || return history
    transition = _ace_single_boundary_transition(phase)
    transition === nothing && return nothing
    return 0 < phase.step == transition.before.global_step ? transition.before : nothing
end

function _ace_electrode_program_phase(st, phase, history, flux, corners)
    program = st.electrode_program
    program === nothing && return nothing
    index = _ace_electrode_program_index(program, phase.step)
    isequal(corners, program.corners[index]) &&
        isequal(flux, st.neumann_flux) &&
        _ace_single_boundary_transition(phase) === nothing &&
        !haskey(phase, :material_transition) ||
        throw(ArgumentError("adaptive composite active electrode program profile differs"))
    series = _ace_series(phase)
    if index == 1
        series === nothing ||
            throw(ArgumentError("adaptive composite electrode program has an early transition"))
    else
        series !== nothing &&
            !_ace_material_series(series) &&
            _ace_composed_series(series) &&
            series.count == index - 1 &&
            series.latest.step == program.steps[index] &&
            isequal(series.latest.before_corners, program.corners[index-1]) &&
            isequal(series.latest.after_corners, corners) &&
            isequal(series.latest.before_flux, flux) &&
            isequal(series.latest.after_flux, flux) &&
            iszero(series.prefix.neumann_work) &&
            iszero(series.latest.report.neumann_work) ||
            throw(ArgumentError("adaptive composite electrode transition differs from its program"))
        if history !== nothing
            prior_index = _ace_electrode_program_index(program, phase.step - 1)
            history.transition_count == prior_index - 1 &&
                isequal(history.electrode_corners, program.corners[prior_index]) &&
                isequal(history.neumann_flux, flux) || throw(
                ArgumentError("adaptive composite retained drift uses the wrong electrode knot"),
            )
        end
    end
    if phase.regrid_count > 0
        r = phase.last_regrid_report
        before_index = _ace_electrode_program_index(program, r.step)
        witness = series === nothing ? get(phase, :regrid_witness, nothing) : series.regrid
        witness !== nothing &&
            witness.before !== nothing &&
            witness.transition_count == before_index - 1 &&
            isequal(witness.corners, program.corners[before_index]) &&
            isequal(witness.flux, flux) ||
            throw(ArgumentError("adaptive composite remesh uses the wrong electrode knot"))
    end
    return nothing
end

function _ace_phase_check(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    state,
    history,
    phase;
    source = nothing,
    prior_source = nothing,
    previous_shape = st._previous_shape,
    flux = st.neumann_flux,
    corners = st.electrode_corners,
    material_regions = get(st._configuration, :dielectric_regions, nothing),
) where {D,T}
    t, n, h = phase.time, phase.step, phase.last_dt
    et, en = phase.epoch_start_time, phase.epoch_start_step
    t isa T &&
        h isa T &&
        et isa T &&
        n isa Int &&
        en isa Int &&
        phase.regrid_count isa Int &&
        isfinite(t) &&
        isfinite(h) &&
        isfinite(et) &&
        _stored_nonnegative(t) &&
        _stored_nonnegative(h) &&
        _stored_nonnegative(et) &&
        0 <= en <= n &&
        0 <= et <= t &&
        phase.regrid_count >= 0 ||
        throw(ArgumentError("adaptive composite global/epoch phase types or bounds differ"))
    if iszero(n)
        _particle_stored_zero(t) &&
            _particle_stored_zero(h) &&
            _particle_stored_zero(et) &&
            en == 0 || throw(ArgumentError("unadvanced adaptive composite clock must be zero"))
    else
        _stored_positive(t) && _stored_positive(h) && h <= t ||
            throw(ArgumentError("advanced adaptive composite clock must retain positive duration"))
    end
    (iszero(en) ? _particle_stored_zero(et) : _stored_positive(et) && h <= et) ||
        throw(ArgumentError("adaptive composite epoch origin is inconsistent"))
    fields = (
        phase.initial_energy,
        phase.field_defect,
        phase.kick_defect,
        phase.trajectory_defect,
        phase.physical_defect,
        phase.mesh_work,
    )
    initial_voltage = get(phase, :initial_electrode_voltage_energy, zero(_CompositeQ))
    offset = get(phase, :electrode_regrid_offset, zero(_CompositeQ))
    _sce_q_finite(initial_voltage) &&
        _sce_q_finite(offset) &&
        (phase.regrid_count > 0 || iszero(offset)) ||
        throw(ArgumentError("adaptive composite initial electrode voltage energy is invalid"))
    series = _ace_series(phase)
    transition = _ace_single_boundary_transition(phase)
    witness = get(phase, :regrid_witness, nothing)
    if witness !== nothing
        series === nothing && transition === nothing && phase.regrid_count > 0 || throw(
            ArgumentError("adaptive composite standalone remesh witness has an incompatible phase"),
        )
    end
    material = get(phase, :material_transition, nothing)
    if material !== nothing
        iszero(phase.regrid_count) &&
            series === nothing &&
            history === nothing &&
            !haskey(phase, :electrode_transition) || throw(
            ArgumentError(
                "adaptive composite material transition requires a fixed mesh and boundary profiles",
            ),
        )
    end
    transition_step = transition === nothing ? 0 : transition.before.global_step
    if series !== nothing
        _ace_series_phase(phase, series, history, flux, corners, material_regions, T)
    elseif transition !== nothing
        0 <= transition_step <= en &&
            (transition_step != en || isequal(transition.before.global_time, et)) ||
            throw(ArgumentError("adaptive composite boundary transition chronology differs"))
    end
    electrode_work = _ace_electrode_cumulative(phase, state)
    harmonic_work = get(phase, :harmonic_work, zero(_CompositeQ))
    haskey(phase, :harmonic_work) == _ace_harmonic_active(st) && _sce_q_finite(harmonic_work) ||
        throw(ArgumentError("adaptive composite harmonic work ledger differs from its field"))
    all(_sce_q_finite, fields) &&
        phase.initial_energy >= 0 &&
        phase.physical_defect == phase.field_defect + phase.kick_defect + phase.trajectory_defect &&
        _ace_without_boundary_exchange(
            _ace_energy(state) - phase.initial_energy - electrode_work - harmonic_work,
            phase,
        ) == phase.physical_defect + phase.mesh_work ||
        throw(ArgumentError("adaptive composite cumulative energy ledger differs"))
    if iszero(n)
        all(iszero, fields[2:5]) &&
            iszero(electrode_work) &&
            iszero(harmonic_work) &&
            state.step_report === nothing &&
            state.transport === nothing &&
            history === nothing ||
            throw(ArgumentError("unadvanced adaptive composite physical history is not empty"))
    elseif n == en
        isequal(t, et) && state.step_report === nothing && state.transport === nothing ||
            throw(ArgumentError("empty adaptive composite epoch has a step/time change"))
        if transition !== nothing && n == transition_step
            history === nothing ||
                throw(ArgumentError("adaptive composite transition duplicated history"))
        else
            _ace_validate_history(st, history, state, phase, flux)
        end
    else
        t > et && history === nothing ||
            throw(ArgumentError("advanced adaptive composite epoch has stale prior history"))
        _ace_step_report(st, state, t, n, h, et, en; source, prior_source, flux, corners)
    end
    if (_ace_electrode_active(st, corners) || _ace_corner_series(series)) && n == 1
        retained = _ace_retained_history(phase, history)
        last =
            retained === nothing ? state.last_electrode_work :
            get(retained.state, :last_electrode_work, zero(_CompositeQ))
        last == electrode_work || throw(
            ArgumentError(
                "first adaptive composite electrode work differs from the voltage ledger",
            ),
        )
    end
    if _ace_harmonic_active(st) && n == 1
        retained = _ace_retained_history(phase, history)
        last = if retained === nothing
            _ace_harmonic_path_work(st, state.species, state.transport, state.step_report)
        else
            payload = retained.state
            _ace_harmonic_path_work(
                st,
                payload.species,
                get(payload, :transport, nothing),
                payload.last_step_report,
            )
        end
        last == harmonic_work || throw(
            ArgumentError(
                "first adaptive composite harmonic work differs from its represented path",
            ),
        )
    end
    if iszero(phase.regrid_count)
        origin = if series !== nothing
            en == series.latest.step && isequal(et, series.latest.time)
        elseif transition !== nothing
            en == transition_step && isequal(et, transition.before.global_time)
        else
            en == 0 && _particle_stored_zero(et)
        end
        phase.last_regrid_report === nothing && iszero(phase.mesh_work) && origin ||
            throw(ArgumentError("unregridded adaptive composite has mesh accounting/origin"))
    else
        _ace_regrid_report_check(st, state, phase, flux, previous_shape)
        witness === nothing || _ace_regrid_witness_phase(witness, state, phase)
        # A physical step finishing at the first regrid ran on the old tree.
        # Later regrids at this same clock can have different predecessors.
        r = phase.last_regrid_report
        if r.regrid == 1 && r.step == n
            retained = _ace_retained_history(phase, history)
            retained === nothing ||
                retained.state.refinements === r.before_refinements ||
                throw(ArgumentError("adaptive composite historical regrid source topology differs"))
        end
    end
    _ace_electrode_program_phase(st, phase, history, flux, corners)
    return nothing
end
function _ace_ready(st::AdaptiveCompositeElectrostaticPIC{D,T}, species::AbstractVector) where {D,T}
    _ace_storage(st, species)
    st.initialized || throw(ArgumentError("call init! before adaptive composite evolution or save"))
    state = st._state
    state === nothing &&
        throw(ArgumentError("call init! before adaptive composite evolution or save"))
    st.mesh === state.mesh &&
        isequal(st.phi, state.phi) &&
        _ace_species_equal(species, state.species) ||
        throw(ArgumentError("adaptive composite physical/source values changed; call init!"))
    source = _ace_physical_values(st, state)
    phase = _ace_phase(st)
    _ace_phase_check(st, state, st._history, phase; source)
    _ace_checkpoint_chronology(phase, state, st._history)
    return source
end
function _ace_prepared(
    st,
    state,
    public,
    public_phi,
    history;
    series = nothing,
    regrid_witness = nothing,
    voltage = nothing,
    material_transition = nothing,
)
    arrays = _ace_particle_arrays(public)
    push!(arrays, public_phi)
    append!(arrays, _ace_physical_arrays(state))
    history === nothing || append!(
        arrays,
        _ace_history_arrays(
            history,
            st;
            vacuum = _ace_profile_allows_vacuum(series),
            fallback = _ace_corner_series(series),
        ),
    )
    series === nothing || append!(arrays, _ace_series_arrays(series, st))
    regrid_witness === nothing || append!(arrays, _ace_regrid_witness_arrays(regrid_witness, st))
    voltage === nothing || append!(arrays, _ace_electrode_transition_arrays(voltage, st))
    material_transition === nothing ||
        append!(arrays, _ace_material_transition_arrays(material_transition, st))
    _ace_independent(arrays)
    return nothing
end
function _ace_publish!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    state,
    phi,
    owners::Vector{_ElectrostaticHostParticle{D,T}},
    components::Vector{Tuple},
    counts::Vector{Int},
    history,
    phase,
    previous_shape = st._previous_shape,
) where {D,T}
    st.mesh, st.phi, st._state = state.mesh, phi, state
    st._owners, st._components, st._counts, st._history = owners, components, counts, history
    st.time, st.step, st.last_dt = phase.time, phase.step, phase.last_dt
    st.epoch_start_time, st.epoch_start_step = phase.epoch_start_time, phase.epoch_start_step
    st.regrid_count, st.initial_energy = phase.regrid_count, phase.initial_energy
    st.field_defect, st.kick_defect, st.trajectory_defect =
        phase.field_defect, phase.kick_defect, phase.trajectory_defect
    st.physical_defect, st.mesh_work, st.last_regrid_report =
        phase.physical_defect, phase.mesh_work, phase.last_regrid_report
    st._initial_electrode_voltage_energy =
        get(phase, :initial_electrode_voltage_energy, zero(_CompositeQ))
    st._electrode_regrid_offset = get(phase, :electrode_regrid_offset, zero(_CompositeQ))
    st._harmonic_work = get(phase, :harmonic_work, zero(_CompositeQ))
    st._previous_shape = phase.last_regrid_report === nothing ? nothing : previous_shape
    st._regrid_witness = get(phase, :regrid_witness, nothing)
    st._boundary_series = _ace_series(phase)
    st._electrode_transition = get(phase, :electrode_transition, nothing)
    st._material_transition = get(phase, :material_transition, nothing)
    st.initialized = true
    return st
end
"""
    AdaptiveCompositeElectrostaticPIC(mesh, species; clouds, permittivity, neumann_flux,
                                      electrode_gradient, electrode_corners, electrode_program,
                                      harmonic_field, ...)

Coupled 2D3V/3D3V PIC with fixed tensor clouds and per-axis grounded, periodic
or Neumann adaptive Q1 fields. Pass `neumann_flux` as one (lower, upper) pair
per axis. Each Neumann face accepts a constant outward displacement density
or a tuple of its corner densities in tangential-axis order, first axis fastest.
Set `permittivity` to a positive finite scalar, a tuple of positive
Cartesian diagonal components, or a symmetric positive definite matrix or
tuple of rows in the fixed mesh axes. A vector supplies one value per
initial leaf address. Regrids preserve the original physical material regions.
The optional `electrode_gradient` sets the
constant gradient of an affine Dirichlet voltage on the conducting faces.
Alternatively, `electrode_corners` sets the fixed corner voltages of a
multi-affine profile, with the first coordinate varying fastest. The voltage
must be constant along each periodic or Neumann axis. With conducting faces
and vacuum permittivity, use `electrode_program=(steps=..., corners=...)` to
change the profile at completed global steps, beginning with step zero. Each
transition follows both particle kicks and holds particles fixed during the
new conductor solve. With no conducting faces,
`periodic_neutrality` selects exact compatibility between total volume charge
and outward displacement, or an explicit compensating uniform background.
On such a box, `harmonic_field` prescribes a uniform electric field
`E_h`, one component per axis, nonzero only on periodic axes. Pass a tuple
for a constant field or `(times=..., fields=...)` for a piecewise-linear
waveform with finite support. The two kicks use the exact time-weighted
harmonic impulses, and work along the represented straight path enters a
separate cumulative ledger. An active field requires vacuum permittivity and
homogeneous Neumann faces. The boundary and material setters reject changes
while the field is active.
"""
function AdaptiveCompositeElectrostaticPIC(
    mesh::CartesianAMRHierarchy{D,T},
    species::AbstractVector;
    clouds::Tuple,
    background_charge = zero(T),
    rtol = sqrt(eps(T)),
    atol = zero(T),
    maxiter::Integer = 0,
    periodic_neutrality::Symbol = :require,
    electrode_gradient = ntuple(_ -> zero(T), D),
    electrode_corners = nothing,
    electrode_program = nothing,
    permittivity = nothing,
    neumann_flux = nothing,
    harmonic_field = nothing,
) where {D,T}
    _sce_mode()
    _camr_validate(mesh)
    length(clouds) == D && all(c -> c isa YeeTriangularCloud, clouds) ||
        throw(ArgumentError("adaptive composite requires one original physical cloud per axis"))
    all(c -> isfinite(c.half_width) && _stored_positive(c.half_width), clouds) ||
        throw(ArgumentError("adaptive composite original cloud widths must be finite positive"))
    all(v -> isfinite(v) && v >= 0, (rtol, atol)) || throw(
        ArgumentError("adaptive composite tolerances must be finite nonnegative before conversion"),
    )
    relative, absolute = T(rtol), T(atol)
    isfinite(relative) &&
        isfinite(absolute) &&
        0 <= relative < 1 &&
        absolute >= 0 &&
        (relative > 0 || absolute > 0) ||
        throw(ArgumentError("adaptive composite converted tolerance pair is invalid"))
    0 <= maxiter <= typemax(Int) ||
        throw(ArgumentError("adaptive composite iteration limit must be a nonnegative Int"))
    periodic_neutrality in (:require, :neutralize) &&
        (_camr_has_gauge(mesh) || periodic_neutrality === :require) ||
        throw(ArgumentError("adaptive composite neutrality policy does not match its boundary"))
    electrode_gradient isa NTuple{D,Real} ||
        throw(ArgumentError("adaptive composite requires one finite electrode slope per axis"))
    gradient = ntuple(D) do d
        slope = electrode_gradient[d]
        !_camr_grounded_axis(mesh, d) &&
            !_particle_stored_zero(slope) &&
            throw(
                ArgumentError(
                    "adaptive composite electrode slope must vanish on periodic and Neumann axes",
                ),
            )
        value = _require_finite_real("adaptive composite electrode slope", slope, T)
        iszero(value) &&
            !_particle_stored_zero(slope) &&
            throw(
                ArgumentError(
                    "a nonzero adaptive composite electrode slope must survive conversion",
                ),
            )
        return iszero(value) ? zero(T) : value
    end
    electrode_corners !== nothing &&
        any(!iszero, gradient) &&
        throw(ArgumentError("choose either adaptive composite electrode slopes or corner voltages"))
    program = _ace_electrode_program(mesh, electrode_program)
    program === nothing ||
        (electrode_corners === nothing && all(iszero, gradient)) ||
        throw(
            ArgumentError("adaptive composite electrode program replaces fixed electrode voltages"),
        )
    corners =
        program === nothing ? _ace_corner_configuration(mesh, electrode_corners) :
        first(program.corners)
    flux = _ace_neumann_configuration(mesh, neumann_flux)
    _ace_populations(species, Val(D), T)
    factors = Tuple(_validated_charge_mass(ps) for ps in species)
    _ace_values(mesh, species, factors)
    _ace_independent(_ace_particle_arrays(species))
    owned = deepcopy(mesh)
    material = _acq_material_regions(owned, permittivity)
    harmonic = _ace_harmonic_configuration(mesh, harmonic_field, T)
    program === nothing ||
        (material === nothing && !_ace_harmonic_active(harmonic)) ||
        throw(
            ArgumentError(
                "adaptive composite electrode program requires vacuum and no harmonic drive",
            ),
        )
    if _ace_harmonic_active(harmonic)
        material === nothing ||
            throw(ArgumentError("prescribed harmonic field requires vacuum relative permittivity"))
        flux === nothing ||
            throw(ArgumentError("prescribed harmonic field requires homogeneous Neumann faces"))
    end
    b = _yl_source_scalar("background_charge", background_charge, T)
    _camr_has_gauge(mesh) &&
        periodic_neutrality === :require &&
        _pic_collection_charges(owned, b, species).net != _acq_neumann_total(owned, flux) &&
        throw(
            ArgumentError(
                "ungrounded composite volume charge must equal the prescribed outward flux",
            ),
        )
    z = zero(_CompositeQ)
    st = AdaptiveCompositeElectrostaticPIC{D,T,typeof(clouds),typeof(b),typeof(factors)}(
        owned,
        fill!(Vector{T}(undef, length(owned.free)), zero(T)),
        zero(T),
        0,
        zero(T),
        false,
        zero(T),
        0,
        0,
        z,
        z,
        z,
        z,
        z,
        z,
        nothing,
        clouds,
        b,
        relative,
        absolute,
        Int(maxiter),
        periodic_neutrality,
        gradient,
        corners,
        program,
        flux,
        material,
        z,
        z,
        factors,
        (;),
        nothing,
        nothing,
        _ElectrostaticHostParticle{D,T}[ps for ps in species],
        Tuple[_sce_particle_arrays(ps) for ps in species],
        Int[length(ps.weight) for ps in species],
        Threads.Atomic{Bool}(false),
    )
    st.harmonic_field = harmonic
    st._configuration = _ace_configuration(st)
    _ace_storage(st, species)
    return st
end
function init!(st::AdaptiveCompositeElectrostaticPIC{D,T}, species::AbstractVector) where {D,T}
    _ace_acquire(st)
    try
        _ace_storage(st, species; binding = false, counts = false)
        _ace_values(st.mesh, species, st._factors)
        private = _ace_copy(species, Val(D), T)
        corners = _ace_program_corners(st, 0)
        operator = _ace_operator(st, st.mesh; corners)
        state, _ = _ace_physical(st, st.mesh, private; operator)
        z = zero(_CompositeQ)
        phase = (
            time = zero(T),
            step = 0,
            last_dt = zero(T),
            epoch_start_time = zero(T),
            epoch_start_step = 0,
            regrid_count = 0,
            initial_energy = _ace_energy(state),
            field_defect = z,
            kick_defect = z,
            trajectory_defect = z,
            physical_defect = z,
            mesh_work = z,
            last_regrid_report = nothing,
        )
        phase = _ace_with_electrode_phase(st, phase, state.electrode_voltage_energy)
        phase = _ace_with_harmonic_phase(st, phase, z)
        phi = copy(state.phi)
        owners, components, counts = _ElectrostaticHostParticle{D,T}[ps for ps in species],
        Tuple[_sce_particle_arrays(ps) for ps in species],
        Int[length(ps.weight) for ps in species]
        _ace_phase_check(st, state, nothing, phase; corners)
        _ace_prepared(st, state, species, phi, nothing)
        st.electrode_corners = corners
        return _ace_publish!(st, state, phi, owners, components, counts, nothing, phase)
    finally
        _ace_release(st)
    end
end
# Exact sums over half a kick of all particles. For each axis, `momentum` adds up the charge times
# the sum of the velocities before and after it, and `work` the same times the field of the cloud in
# integers.
struct _AceKickSums
    work::NTuple{3,_DyadicSum}
    momentum::NTuple{3,_DyadicSum}
    velocity::BigInt
    term::BigInt
end
_AceKickSums() = _AceKickSums(
    ntuple(_ -> _DyadicSum(), Val(3)),
    ntuple(_ -> _DyadicSum(), Val(3)),
    BigInt(),
    BigInt(),
)

function _ace_add_kick!(sums::_AceKickSums, ps, p, before, after, field::NTuple{D,BigInt}) where {D}
    mpz = Base.GMP.MPZ
    (; work, momentum, velocity, term) = sums
    charge, weight, power = _yee_charge_power(ps, p)
    (iszero(charge) || iszero(weight)) && return nothing
    for c = 1:3
        (a, m), (b, n) = _odd_power(before[c]), _odd_power(after[c])
        shift = iszero(a) ? n : iszero(b) ? m : min(m, n)
        mpz.mul_2exp!(_set_int64!(velocity, a), iszero(a) ? 0 : m - shift)
        mpz.mul_2exp!(_set_int64!(term, b), iszero(b) ? 0 : n - shift)
        mpz.add!(velocity, term)
        _mul_int64!(velocity, velocity, charge)
        _mul_int64!(velocity, velocity, weight)
        c <= D && _dyadic_add!(work[c], mpz.mul!(term, field[c], velocity), power + shift)
        _dyadic_add!(momentum[c], velocity, power + shift)
    end
    return nothing
end

# Half a kick in the mean field of the cloud in `gather` plus a uniform one, rounded once.
@inline function _ace_half_kick(
    gather::_CompositeGather,
    v::NTuple{3,Any},
    factor::_PreparedRational,
    half::_PreparedRational,
    uniform::NTuple{3,_PreparedRational},
    nearest::Bool,
)
    if nearest
        field = map((mean, added) -> mean + added.bounded, _acc_bounded_field(gather), uniform)
        magnetic = ntuple(_ -> _BOUNDED_ZERO, Val(3))
        kicked = _boris_certified_kick(v, field, magnetic, factor.bounded, half.bounded)
        kicked === nothing || return kicked
    end
    exact = map((mean, added) -> mean + added.exact, _acc_exact_field(gather), uniform)
    zeros = ntuple(_ -> zero(_CompositeQ), Val(3))
    return _yee_particle_half_kick(v, exact, zeros, factor.exact, half.exact)
end

@noinline function _ace_kick_population!(
    ps,
    name::String,
    gather::_CompositeGather{D},
    sums::_AceKickSums,
    factor::_PreparedRational,
    half::_PreparedRational,
    uniform::NTuple{3,_PreparedRational},
) where {D}
    nearest = _boris_accuracy_mode()
    for p in eachindex(ps.weight)
        _acc_gather!(gather, ntuple(d -> ps.x[d][p], Val(D)))
        before = ntuple(c -> ps.v[c][p], Val(3))
        after = _ace_half_kick(gather, before, factor, half, uniform, nearest)
        all(isfinite, after) || throw(ArgumentError("adaptive composite $name kick is nonfinite"))
        _ace_add_kick!(sums, ps, p, before, after, gather.field)
        foreach(ps.v, after) do v, value
            v[p] = value
        end
    end
    return nothing
end

# Kick all particles for the time `half` in the mean field of their clouds plus a uniform one.
# Return the exact work: half the charge times the field times the sum of both velocities, times
# `half`.
function _ace_half_kicks!(
    species,
    name,
    mesh::CartesianAMRHierarchy{D},
    potential,
    clouds,
    factors,
    half,
    uniform,
) where {D}
    positions = ntuple(d -> [ps.x[d] for ps in species], Val(D))
    gather = _CompositeGather(mesh, potential, clouds, positions)
    sums, added = _AceKickSums(), map(_PreparedRational, uniform)
    for (ps, factor) in zip(species, factors)
        prepared = _PreparedRational(factor), _PreparedRational(half)
        _ace_kick_population!(ps, name, gather, sums, prepared..., added)
    end
    cloud_work = sum(d -> _exact_rational(sums.work[d]) * gather.scale[d].exact, 1:D)
    return half / 2 * (cloud_work + sum(map(*, map(_exact_rational, sums.momentum), uniform)))
end

# Drift the particles of population `s` for the time `tau`, and note periods and rounding in
# `transport`.
function _ace_drift!(ps, transport, s, mesh::CartesianAMRHierarchy{D}, tau) where {D}
    ideal(x, v) = _exact_rational(x) + _exact_rational(tau) * _exact_rational(v)
    for p in eachindex(ps.weight)
        old, half = ntuple(d -> ps.x[d][p], Val(D)), ntuple(d -> ps.v[d][p], Val(D))
        if transport === nothing
            all(d -> _pacc_stays_inside(old[d], half[d], tau, mesh.L[d]), 1:D) ||
                _camr_locate(mesh, map(ideal, old, half))
            foreach(ps.x, old, half) do x, start, v
                x[p] = _particle_coordinate(start, v, tau)
            end
        else
            for d = 1:D
                represented =
                    _pacc_transport_axis(old[d], half[d], tau, mesh.L[d], mesh.periodic_axes[d])
                ps.x[d][p] = represented.wrapped
                transport.half_velocity[s][d][p] = half[d]
                transport.winding[s][d][p] = represented.winding
                transport.defect[s][d][p] = represented.defect
            end
        end
    end
    return nothing
end

function step!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species::AbstractVector,
    dt::Real,
) where {D,T}
    _ace_acquire(st)
    try
        tau = _validated_nonnegative_dt(T, dt; name = "adaptive composite ES")
        _particle_stored_zero(tau) &&
            !iszero(dt) &&
            throw(ArgumentError("nonzero adaptive composite duration rounds to zero"))
        oldsource = _ace_ready(st, species)
        _particle_stored_zero(tau) && return st
        iszero(st.step) ||
            isequal(tau, st.last_dt) ||
            throw(ArgumentError("adaptive composite duration is fixed after first success"))
        time, count = _validated_step_clock(st.time, st.step, tau)
        old = st._state
        old === nothing && throw(ArgumentError("call init! before adaptive composite stepping"))
        private = _ace_copy(old.species, Val(D), T)
        raw = _acq_raw_potential(old.operator, old.phi)
        half = _exact_rational(tau) / 2
        factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in old.species]
        transport = _ace_carries_transport(st) ? _pacc_transport(old.species, Val(D), T) : nothing
        harmonic = _ace_harmonic_active(st)
        interval = _ace_harmonic_window(st.harmonic_field, st.step, tau)
        first_harmonic = _ace_harmonic_pad(interval.first)
        second_harmonic = _ace_harmonic_pad(interval.second)
        kick!(name, potential, uniform) =
            _ace_half_kicks!(private, name, old.mesh, potential, st.clouds, factors, half, uniform)
        work = kick!("first", raw, first_harmonic)
        for (s, ps) in enumerate(private)
            _ace_drift!(ps, transport, s, old.mesh, tau)
        end
        # The final kick changes only velocity, so the exact endpoint source
        # remains valid for work and the fresh original-operator receipt check.
        endpoint, newsource = _ace_physical(st, old.mesh, private; operator = old.operator)
        rawnew = _acq_raw_potential(endpoint.operator, endpoint.phi)
        work += kick!("final", rawnew, second_harmonic)
        _ace_values(old.mesh, private, st._factors)
        u0, u1 =
            _acq_master_potential(old.mesh, old.phi), _acq_master_potential(old.mesh, endpoint.phi)
        # The fixed Neumann load cancels from residual differences on this mesh.
        sourcework = _ace_source_work(old.operator, u0, u1, oldsource.total, newsource.total)
        U0, U1, K0, K1 = _acq_energy(old.operator, old.phi),
        _acq_energy(old.operator, endpoint.phi),
        _kinetic_energy_rational(old.species),
        _kinetic_energy_rational(private)
        electrode_work = old.electrode_voltage_energy - endpoint.electrode_voltage_energy
        # The represented lift is complete after the drift loop.
        hw =
            harmonic ? _ace_harmonic_path_work(st, private, transport, interval.mean) :
            zero(_CompositeQ)
        external = electrode_work + hw
        df, dk, dx = U1 - U0 + sourcework, K1 - K0 - work, work - sourcework - external
        _, r0 = _acq_residual(old.operator, old.phi, oldsource.total)
        _, r1 = _acq_residual(old.operator, endpoint.phi, newsource.total)
        df == sum(
            i -> (u0[old.mesh.free[i]] + u1[old.mesh.free[i]]) * (r1[i] - r0[i]) / 2,
            eachindex(r0);
            init = zero(_CompositeQ),
        ) || throw(ArgumentError("adaptive composite original-operator field work identity failed"))
        if transport !== nothing
            crossings, before_tiles, after_tiles =
                _pacc_crossings(old.mesh, transport.old_positions, private, transport.winding)
            append!(transport.tiles_before, before_tiles)
            append!(transport.tiles_after, after_tiles)
        else
            crossings = _acc_crossings(old.species, private, old.mesh)
        end
        report = AdaptiveCompositeESStepReport{D,T}(
            tau,
            st.time,
            time,
            st.step,
            count,
            st.epoch_start_time,
            st.epoch_start_step,
            old.mesh.refinements,
            K0,
            K1,
            U0,
            U1,
            sourcework,
            work,
            df,
            dk,
            dx,
            U1 - U0 + K1 - K0 - external,
            endpoint.solve_report.max_residual,
            crossings,
        )
        state = _AdaptiveCompositePhysical{D,T}(
            old.mesh,
            old.operator,
            private,
            endpoint.phi,
            endpoint.bins,
            endpoint.solve_report,
            report,
            transport,
            endpoint.background_density,
            endpoint.electrode_voltage_energy,
            electrode_work,
            _ace_retains_work_field(st) ? copy(old.phi) : nothing,
        )
        corners = _ace_program_corners(st, count)
        changing_voltage = !isequal(corners, st.electrode_corners)
        phase = merge(
            _ace_phase(st; include_transition = !changing_voltage),
            (
                time = time,
                step = count,
                last_dt = tau,
                field_defect = st.field_defect + df,
                kick_defect = st.kick_defect + dk,
                trajectory_defect = st.trajectory_defect + dx,
                physical_defect = st.physical_defect + report.total_defect,
            ),
        )
        phase = _ace_with_harmonic_phase(st, phase, st._harmonic_work + hw)
        _ace_physical_values(st, state, newsource)
        history = series = nothing
        if changing_voltage
            state, newsource, history, series =
                _ace_prepare_program_knot(st, state, newsource, phase, corners)
            phase = merge(
                phase,
                (epoch_start_time = time, epoch_start_step = count, neumann_series = series),
            )
        end
        phi = copy(state.phi)
        _ace_phase_check(
            st,
            state,
            history,
            phase;
            source = newsource,
            prior_source = oldsource,
            corners,
        )
        _ace_prepared(st, state, species, phi, history; series)
        for (public, prepared) in zip(species, private)
            foreach(copyto!, public.x, prepared.x)
            foreach(copyto!, public.v, prepared.v)
        end
        st.electrode_corners = corners
        return _ace_publish!(st, state, phi, st._owners, st._components, st._counts, history, phase)
    finally
        _ace_release(st)
    end
end
function _ace_physical_history(st, state, phase = st)
    return (
        epoch_start_time = phase.epoch_start_time,
        epoch_start_step = phase.epoch_start_step,
        global_time = phase.time,
        global_step = phase.step,
        last_dt = phase.last_dt,
        state = _ace_physical_payload(state, st),
    )
end

function _ace_prepare_program_knot(st, endpoint, endpoint_source, phase, corners)
    flux, before_corners = st.neumann_flux, st.electrode_corners
    operator = _ace_operator(st, endpoint.mesh, flux; corners)
    state, source = _ace_physical(st, endpoint.mesh, endpoint.species; flux, operator)
    source.total == endpoint_source.total ||
        throw(ArgumentError("adaptive composite electrode knot changed its volume source"))
    _ace_physical_values(st, state, source; flux, corners)
    count = _ace_boundary_count(st)
    latest = (
        time = phase.time,
        step = phase.step,
        last_dt = phase.last_dt,
        regrid_count = phase.regrid_count,
        before_flux = deepcopy(flux),
        after_flux = deepcopy(flux),
        before = _ace_physical_payload(endpoint, st; step_receipt = false),
        after_phi = copy(state.phi),
        after_solve_report = deepcopy(state.solve_report),
        report = _ace_boundary_work(endpoint, operator, state.phi, source; composed = true),
        before_corners = before_corners,
        after_corners = corners,
    )
    series = (
        count = Base.checked_add(count, 1),
        prefix = _ace_series_prefix(st),
        latest = latest,
        regrid = _ace_series_regrid(st, count, true),
    )
    history = merge(
        _ace_physical_history(st, endpoint, phase),
        (
            neumann_flux = deepcopy(flux),
            transition_count = count,
            electrode_corners = before_corners,
        ),
    )
    return state, source, history, series
end

function _ace_neumann_change(st, mesh, before, after; corners = st.electrode_corners)
    any(mesh.neumann_axes) && !isequal(before, after) ||
        throw(ArgumentError("adaptive composite transition requires a changed Neumann profile"))
    if _camr_has_gauge(mesh)
        _acq_neumann_total(mesh, before) == _acq_neumann_total(mesh, after) ||
            throw(ArgumentError("gauged Neumann transition changed total outward displacement"))
    end
    return _ace_operator(st, mesh, after; corners)
end

function _ace_boundary_work(
    old,
    new_operator,
    new_phi,
    source;
    voltage::Bool = false,
    composed::Bool = false,
)
    mesh = old.mesh
    before, after = old.operator, new_operator
    u0 = _acq_master_potential(mesh, old.phi)
    u1 = _acq_master_potential(mesh, new_phi)
    before.electrode === nothing || map!(+, u0, u0, before.electrode.master)
    after.electrode === nothing || map!(+, u1, u1, after.electrode.master)
    phi_mean = (u0 + u1) / 2
    r0, _ = _acq_residual(before, old.phi, source.total)
    r1, _ = _acq_residual(after, new_phi, source.total)
    n0, n1 = before.neumann_load, after.neumann_load
    z = zero(_CompositeQ)
    flux_pairing = sum(eachindex(phi_mean); init = z) do i
        previous = n0 === nothing ? z : n0[i]
        next = n1 === nothing ? z : n1[i]
        phi_mean[i] * (next - previous)
    end
    neumann_work = -flux_pairing
    electrode_work = sum(i -> phi_mean[i] * (r1[i] - r0[i]), mesh.boundary; init = z)
    residual_work = sum(i -> phi_mean[i] * (r1[i] - r0[i]), mesh.free; init = z)
    field_before, field_after = _acq_energy(before, old.phi), _acq_energy(after, new_phi)
    field_after - field_before == neumann_work + electrode_work + residual_work ||
        throw(ArgumentError("adaptive composite boundary transition work does not close"))
    electrode_reference_jump =
        old.electrode_voltage_energy - _acq_electrode_energy(after, new_phi, source.total)
    exchange = (;
        field_before,
        field_after,
        neumann_work,
        electrode_work,
        residual_work,
        electrode_reference_jump,
    )
    voltage || composed || return exchange
    if voltage
        isequal(n0, n1) && iszero(neumann_work) ||
            throw(ArgumentError("adaptive composite voltage change altered its Neumann load"))
    end
    source_potential_pairing = sum(eachindex(u0); init = z) do i
        previous = n0 === nothing ? z : n0[i]
        next = n1 === nothing ? z : n1[i]
        (u1[i] - u0[i]) * (source.total[i] - (previous + next) / 2)
    end
    voltage_pairing = sum(i -> (u1[i] - u0[i]) * (r1[i] + r0[i]) / 2, mesh.boundary; init = z)
    residual_pairing = sum(i -> (u1[i] - u0[i]) * (r1[i] + r0[i]) / 2, mesh.free; init = z)
    field_after - field_before == source_potential_pairing + voltage_pairing + residual_pairing ||
        throw(ArgumentError("adaptive composite reciprocal boundary pairing does not close"))
    return (; exchange..., source_potential_pairing, voltage_pairing, residual_pairing)
end

_ace_composed_series(::Nothing) = false
_ace_composed_series(series) = haskey(series.latest, :before_corners)

function _ace_boundary_count(st)
    series = st._boundary_series
    return series === nothing ? Int(st._electrode_transition !== nothing) : series.count
end

function _ace_series_history(
    st,
    old,
    count;
    composed::Bool = _ace_composed_series(st._boundary_series),
)
    history = old.step_report === nothing ? st._history : _ace_physical_history(st, old)
    corners = st.electrode_corners
    if history === nothing
        single = st._electrode_transition
        single !== nothing && 0 < st.step == single.before.global_step || return nothing
        history = single.before
        count = 0
        corners = single.before_corners
    end
    if !haskey(history, :neumann_flux)
        profile = (neumann_flux = deepcopy(st.neumann_flux), transition_count = count)
        history = merge(history, profile)
    end
    if composed && !haskey(history, :electrode_corners)
        history = merge(history, (electrode_corners = corners,))
    end
    return history
end

function _ace_series_prefix(st)
    st._boundary_series === nothing || return _ace_series_totals(st._boundary_series)
    single = st._electrode_transition
    values = map(_ACE_NEUMANN_FOLD) do key
        single === nothing ? zero(_CompositeQ) : getproperty(single.report, key)
    end
    return NamedTuple{_ACE_NEUMANN_FOLD}(values)
end

function _ace_series_regrid(st, count, composed)
    series = st._boundary_series
    witness = st._regrid_witness
    regrid = if series !== nothing
        series.regrid
    elseif witness !== nothing
        fields = composed ? _ACE_BOUNDARY_SERIES_REGRID_FIELDS : _ACE_SERIES_REGRID_FIELDS
        values = map(k -> getproperty(witness, k), fields)
        NamedTuple{fields}(values)
    elseif iszero(st.regrid_count)
        nothing
    else
        # A regrid ran without recording a witness: `_ace_regrid!` writes one only when
        # there is no boundary series, no single electrode transition, and the
        # configuration supports the grounded corner fallback.
        (
            transition_count = count,
            flux = deepcopy(st.neumann_flux),
            before = nothing,
            after_phi = nothing,
            after_solve_report = nothing,
        )
    end
    if composed && regrid !== nothing && !haskey(regrid, :corners)
        return merge(regrid, (corners = st.electrode_corners,))
    end
    return regrid
end

function _ace_series_phase(
    phase,
    series,
    history,
    flux,
    corners,
    material_regions,
    ::Type{T},
) where {T}
    composed = _ace_composed_series(series)
    latest = series.latest
    t, n, h = latest.time, latest.step, latest.last_dt
    n isa Int &&
        t isa T &&
        h isa T &&
        isfinite(t) &&
        isfinite(h) &&
        0 <= n <= phase.epoch_start_step &&
        0 <= t <= phase.epoch_start_time &&
        (n == phase.epoch_start_step) == isequal(t, phase.epoch_start_time) &&
        0 <= latest.regrid_count <= phase.regrid_count &&
        isequal(latest.after_flux, flux) &&
        (!composed || isequal(latest.after_corners, corners)) &&
        (iszero(n) ? isequal(t, zero(T)) && isequal(h, zero(T)) : _stored_positive(h) && h <= t) &&
        (n != phase.step || isequal(h, phase.last_dt)) ||
        throw(ArgumentError("adaptive composite Neumann series chronology differs"))
    regrid = series.regrid
    iszero(phase.regrid_count) == (regrid === nothing) ||
        throw(ArgumentError("adaptive composite Neumann series lost its regrid receipt"))
    if latest.regrid_count == phase.regrid_count
        n == phase.epoch_start_step &&
            isequal(t, phase.epoch_start_time) &&
            (regrid === nothing || regrid.transition_count < series.count) ||
            throw(ArgumentError("adaptive composite Neumann series epoch differs"))
    else
        regrid !== nothing &&
            regrid.transition_count == series.count &&
            isequal(regrid.flux, flux) &&
            (!composed || isequal(regrid.corners, corners)) ||
            throw(ArgumentError("adaptive composite regrid lost its Neumann series epoch"))
    end
    if regrid !== nothing && regrid.transition_count == series.count - 1
        isequal(regrid.flux, latest.before_flux) &&
            (!composed || isequal(regrid.corners, latest.before_corners)) ||
            throw(ArgumentError("regrid profile differs from its boundary epoch"))
    end
    if _ace_material_series(series)
        _ace_material_series_phase(series, history, flux, corners, material_regions)
    end
    if history !== nothing
        count = history.transition_count
        count isa Int &&
            0 <= count <= series.count &&
            (n == phase.step ? count < series.count : count == series.count) ||
            throw(ArgumentError("adaptive composite physical receipt has an invalid profile count"))
        if count == series.count
            isequal(history.neumann_flux, flux) &&
                (!composed || isequal(history.electrode_corners, corners)) ||
                throw(ArgumentError("physical receipt has the wrong active boundary profile"))
        elseif count == series.count - 1
            isequal(history.neumann_flux, latest.before_flux) &&
                (!composed || isequal(history.electrode_corners, latest.before_corners)) ||
                throw(ArgumentError("physical receipt differs from preceding boundary profile"))
        end
    end
    return nothing
end

"""
    set_neumann_flux!(st::AdaptiveCompositeElectrostaticPIC, species, flux)

Change the prescribed outward Neumann displacement at a completed state,
using the constructor's per-axis face profiles. Changes can be repeated
between steps and regrids. An identical canonical profile is a no-op.
A gauged mesh requires the same total outward displacement.
The clock and particles stay fixed, and a fresh solve records signed
Neumann, conductor and free-residual work.
"""
function set_neumann_flux!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species::AbstractVector,
    flux,
) where {D,T}
    _ace_acquire(st)
    try
        oldsource = _ace_ready(st, species)
        profile = _ace_neumann_configuration(st.mesh, flux)
        isequal(profile, st.neumann_flux) && return st
        _ace_check_manual_boundary_change(st)
        return _ace_set_boundary_series!(st, species, oldsource, profile, st.electrode_corners)
    finally
        _ace_release(st)
    end
end

function _ace_set_boundary_series!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species,
    oldsource,
    flux::Union{Nothing,NTuple{D,NTuple{2,_AcqNeumannFaceFlux}}},
    corners::Union{Nothing,NTuple{4,T},NTuple{8,T}},
) where {D,T}
    if _ace_crosses_corner_fallback(st.electrode_corners, corners) || _ace_has_material_history(st)
        return _ace_set_profile_series!(st, species, oldsource, st._material, flux, corners)
    end
    count = _ace_boundary_count(st)
    composed =
        st._electrode_transition !== nothing ||
        _ace_composed_series(st._boundary_series) ||
        !isequal(corners, st.electrode_corners)
    next_count = Base.checked_add(count, 1)
    old = st._state
    old isa _AdaptiveCompositePhysical{D,T} ||
        throw(ArgumentError("call init! before changing adaptive composite boundary profiles"))
    operator = if isequal(flux, st.neumann_flux)
        _ace_operator(st, st.mesh, flux; corners)
    else
        _ace_neumann_change(st, st.mesh, st.neumann_flux, flux; corners)
    end
    private = _ace_copy(old.species, Val(D), T)
    state, source = _ace_physical(st, st.mesh, private; flux, operator)
    source.total == oldsource.total ||
        throw(ArgumentError("adaptive composite boundary change altered the volume source"))
    latest = (
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        regrid_count = st.regrid_count,
        before_flux = deepcopy(st.neumann_flux),
        after_flux = deepcopy(flux),
        before = _ace_physical_payload(old, st; step_receipt = false),
        after_phi = copy(state.phi),
        after_solve_report = deepcopy(state.solve_report),
        report = _ace_boundary_work(old, operator, state.phi, source; composed),
    )
    if composed
        latest = merge(latest, (before_corners = st.electrode_corners, after_corners = corners))
    end
    series = (
        count = next_count,
        prefix = _ace_series_prefix(st),
        latest = latest,
        regrid = _ace_series_regrid(st, count, composed),
    )
    history = _ace_series_history(st, old, count; composed)
    phase = merge(
        _ace_phase(st; include_transition = false),
        (epoch_start_time = st.time, epoch_start_step = st.step, neumann_series = series),
    )
    phi = copy(state.phi)
    configuration = _ace_configuration(st, flux; corners)
    _ace_physical_values(st, state, source; flux)
    _ace_phase_check(st, state, history, phase; source, flux, corners)
    _ace_prepared(st, state, species, phi, history; series)
    st.neumann_flux, st.electrode_corners, st._configuration = flux, corners, configuration
    return _ace_publish!(st, state, phi, st._owners, st._components, st._counts, history, phase)
end

"""
    set_electrode_corners!(st::AdaptiveCompositeElectrostaticPIC, species, corners)

Change a multi-affine conductor profile at a completed state. Pass `nothing`
to select the fixed grounded fallback. The first activation or removal needs
a conducting axis, zero fixed affine gradient and original evidence for any
preceding regrid. The particles, physical time and Neumann condition stay fixed.
The new field records the signed conductor and residual exchange. Reapplying
the same canonical profile leaves the phase intact.
"""
function set_electrode_corners!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species::AbstractVector,
    corners,
) where {D,T}
    _ace_acquire(st)
    try
        oldsource = _ace_ready(st, species)
        previous = st.electrode_corners
        profile = _ace_corner_configuration(st.mesh, corners)
        isequal(profile, previous) && return st
        _ace_check_manual_boundary_change(st)
        if _ace_crosses_corner_fallback(previous, profile) || _ace_has_material_history(st)
            return _ace_set_profile_series!(
                st,
                species,
                oldsource,
                st._material,
                st.neumann_flux,
                profile,
            )
        end
        if !iszero(st.regrid_count) || _ace_boundary_count(st) != 0
            return _ace_set_boundary_series!(st, species, oldsource, st.neumann_flux, profile)
        end
        old = st._state
        operator = _ace_operator(st, st.mesh; corners = profile)
        private = _ace_copy(old.species, Val(D), T)
        state, source = _ace_physical(st, st.mesh, private; operator)
        source.total == oldsource.total ||
            throw(ArgumentError("adaptive composite voltage change altered its volume source"))
        voltage = (
            before_corners = previous,
            before = _ace_physical_history(st, old),
            after_phi = copy(state.phi),
            after_solve_report = deepcopy(state.solve_report),
            report = _ace_boundary_work(old, operator, state.phi, source; voltage = true),
        )
        phase = merge(
            _ace_phase(st),
            (
                epoch_start_time = st.time,
                epoch_start_step = st.step,
                electrode_transition = voltage,
            ),
        )
        phi = copy(state.phi)
        configuration = _ace_configuration(st; corners = profile)
        _ace_physical_values(st, state, source)
        _ace_phase_check(st, state, nothing, phase; source)
        _ace_prepared(st, state, species, phi, nothing; voltage)
        st.electrode_corners, st._configuration = profile, configuration
        return _ace_publish!(st, state, phi, st._owners, st._components, st._counts, nothing, phase)
    finally
        _ace_release(st)
    end
end

"""
    set_electrostatic_boundary_profiles!(st, species, flux, corners; permittivity=nothing)

Change the outward Neumann and conductor corner profiles in one completed-state
transition. Use `permittivity` to change the active dielectric profile in the
same solve. Omitting the keyword keeps the current material. Supply unit
relative permittivity to select the canonical vacuum operator. The corner
argument may select the fixed grounded fallback as in `set_electrode_corners!`.
A single solve at fixed particle positions records the signed exchanges.
"""
function set_electrostatic_boundary_profiles!(
    st::AdaptiveCompositeElectrostaticPIC,
    species::AbstractVector,
    flux,
    corners;
    permittivity = nothing,
)
    _ace_acquire(st)
    try
        oldsource = _ace_ready(st, species)
        next_flux = _ace_neumann_configuration(st.mesh, flux)
        next_corners = _ace_corner_configuration(st.mesh, corners)
        same_flux = isequal(next_flux, st.neumann_flux)
        same_corners = isequal(next_corners, st.electrode_corners)
        material =
            permittivity === nothing ? st._material : _acq_material_regions(st.mesh, permittivity)
        same_material = isequal(material, st._material)
        same_flux && same_corners && same_material && return st
        _ace_check_manual_boundary_change(st)
        if _ace_crosses_corner_fallback(st.electrode_corners, next_corners) ||
           !same_material ||
           _ace_has_material_history(st)
            return _ace_set_profile_series!(
                st,
                species,
                oldsource,
                material,
                next_flux,
                next_corners,
            )
        end
        return _ace_set_boundary_series!(st, species, oldsource, next_flux, next_corners)
    finally
        _ace_release(st)
    end
end

function _ace_check_before_material(st, before, series)
    if series !== nothing && _ace_material_series(series)
        witness = series.regrid
        witness isa NamedTuple ||
            throw(ArgumentError("adaptive composite material regrid lacks its original profile"))
        _ace_material_from_record(
            before,
            witness.material;
            vacuum = _ace_profile_allows_vacuum(series),
        )
    else
        _acq_material_coefficients(before, st._material)
    end
    return nothing
end

function _ace_before_counts(st, r, series, shape)
    mesh = st.mesh
    if r.before_refinements === mesh.refinements
        # A new regrid still owns the validated old mesh until publication.
        before = mesh
    elseif shape !== nothing
        # Only a prospective regrid (above) or restore (shape == nothing)
        # can replace the previous tree, even if the counts would agree.
        shape.nbase === mesh.nbase &&
            shape.L === mesh.L &&
            shape.periodic === mesh.periodic_axes &&
            shape.neumann === mesh.neumann_axes &&
            shape.refinements === r.before_refinements ||
            throw(ArgumentError("adaptive composite regrid topology receipt differs"))
        if st._material !== nothing || _ace_material_series(series)
            cells = _acq_material_cells(shape.nbase, shape.refinements)
            _ace_check_before_material(st, cells, series)
        end
        return shape.leaves, shape.dofs
    else
        # A different incoming topology must pass the complete physical checks.
        before = _camr_rebuild(mesh, r.before_refinements)
        r.before_refinements === before.refinements ||
            throw(ArgumentError("adaptive composite regrid topology receipt differs"))
    end
    _ace_check_before_material(st, before, series)
    return length(before.addresses), length(before.free)
end

function _ace_regrid_report_check(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    state,
    phase,
    flux = st.neumann_flux,
    previous_shape = st._previous_shape,
) where {D,T}
    r = phase.last_regrid_report
    r isa AdaptiveCompositeESRegridReport{D,T} &&
        r.regrid == phase.regrid_count &&
        isequal(r.after_refinements, state.mesh.refinements) ||
        throw(ArgumentError("adaptive composite regrid receipt chronology differs"))
    series = _ace_series(phase)
    active = series === nothing || series.latest.regrid_count < phase.regrid_count
    if active
        r.step == phase.epoch_start_step && isequal(r.time, phase.epoch_start_time) ||
            throw(ArgumentError("adaptive composite regrid receipt has the wrong epoch"))
    else
        latest = series.latest
        0 <= r.step <= latest.step &&
            0 <= r.time <= latest.time &&
            (r.step == latest.step) == isequal(r.time, latest.time) &&
            isequal(r.after_refinements, latest.before.refinements) ||
            throw(ArgumentError("adaptive composite regrid receipt precedes another mesh or clock"))
    end
    regrid_flux = series === nothing ? flux : series.regrid.flux
    leaves, dofs = _ace_before_counts(st, r, series, previous_shape)
    r.before_leaves == leaves &&
        r.after_leaves == length(state.mesh.addresses) &&
        r.before_dofs == dofs &&
        r.after_dofs == length(state.mesh.free) &&
        !isequal(r.before_refinements, r.after_refinements) ||
        throw(ArgumentError("adaptive composite regrid topology receipt differs"))
    all(
            _sce_q_finite,
            (
                r.field_before,
                r.field_after,
                r.kinetic_before,
                r.kinetic_after,
                r.mesh_work,
                r.max_residual,
            ),
        ) &&
        all(
            >=(zero(_CompositeQ)),
            (r.field_before, r.field_after, r.kinetic_before, r.kinetic_after, r.max_residual),
        ) &&
        r.mesh_work == r.field_after - r.field_before &&
        r.kinetic_before == r.kinetic_after ||
        throw(ArgumentError("adaptive composite mesh-work receipt differs"))
    if r.regrid == 1 && r.mesh_work != phase.mesh_work
        throw(ArgumentError("adaptive composite first remesh differs from its signed mesh ledger"))
    end
    _ace_selection_check(r.selection, T)
    if r.selection.kind === :multilevel_curvature
        # The proposal must admit the tree it started on, even if all
        # its finest leaves have since been coarsened.
        old_depth = isempty(r.before_refinements) ? 0 : first(last(r.before_refinements)) + 1
        r.selection.max_level >= max(old_depth, maximum(first, state.mesh.addresses)) &&
            r.selection.refine_tags <= r.before_leaves &&
            r.selection.coarsened <= length(r.before_refinements) &&
            r.selection.balance_refined <= length(r.after_refinements) ||
            throw(ArgumentError("adaptive composite selection/topology bounds differ"))
        _aca_denominators(state.mesh.nbase, r.selection.max_level)
    end
    _ace_inventory_check(r.before_inventory, st, regrid_flux)
    _ace_inventory_check(r.after_inventory, st, regrid_flux)
    # The accepted norm covers every master in a gauged solve and
    # every free master in a grounded solve.
    bounded = if _camr_has_gauge(st.mesh)
        abs(r.after_inventory.gauge_residual) <= r.max_residual
    else
        abs(r.after_inventory.free_residual_sum) <= r.after_dofs * r.max_residual
    end
    bounded || throw(ArgumentError("adaptive composite regrid residual exceeds its recorded bound"))
    preserved =
        _camr_has_gauge(st.mesh) ?
        (:particle, :declared_background, :neutralizing_charge, :background, :source_total) :
        (:particle, :inside, :tail, :strata, :background)
    all(
        name ->
            isequal(getproperty(r.before_inventory, name), getproperty(r.after_inventory, name)),
        preserved,
    ) || throw(ArgumentError("adaptive composite regrid changed physical source inventory"))
    if active && phase.step == phase.epoch_start_step
        source = _ace_source(st, state.mesh, state.species, flux)
        isequal(r.after_inventory, _ace_inventory(state, source)) &&
            r.field_after == _acq_energy(state.operator, state.phi) &&
            r.kinetic_after == _kinetic_energy_rational(state.species) &&
            r.max_residual == state.solve_report.max_residual || throw(
            ArgumentError(
                "adaptive composite regrid ending receipt differs from current physical state",
            ),
        )
    elseif active && r.step == phase.step - 1
        # The first kick on the new mesh starts at the remesh endpoint.
        receipt = state.step_report
        r.field_after == receipt.field_before && r.kinetic_after == receipt.kinetic_before || throw(
            ArgumentError("adaptive composite remesh differs from the next step's starting energy"),
        )
    end
    return nothing
end

function _ace_regrid_witness(st, before, after, count; retain_material, retain_corners)
    witness = (
        transition_count = count,
        flux = deepcopy(st.neumann_flux),
        before = _ace_physical_payload(before, st; step_receipt = false),
        after_phi = copy(after.phi),
        after_solve_report = deepcopy(after.solve_report),
    )
    if retain_material
        witness = merge(
            witness,
            (material = deepcopy(get(st._configuration, :dielectric_regions, nothing)),),
        )
    end
    return retain_corners ? merge(witness, (corners = st.electrode_corners,)) : witness
end

function _ace_regrid!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species,
    mesh,
    selection,
) where {D,T}
    mesh isa CartesianAMRHierarchy{D,T} ||
        throw(ArgumentError("adaptive composite regrid dimension/precision differs"))
    _camr_validate(mesh)
    mesh.periodic_axes == st.mesh.periodic_axes &&
        mesh.neumann_axes == st.mesh.neumann_axes &&
        mesh.nbase == st.mesh.nbase &&
        isequal(mesh.L, st.mesh.L) ||
        throw(ArgumentError("adaptive composite regrid must preserve base/domain and boundaries"))
    isequal(mesh.refinements, st.mesh.refinements) && return st
    count = Base.checked_add(st.regrid_count, 1)
    owned = deepcopy(mesh)
    old = st._state
    old === nothing && throw(ArgumentError("call init! before adaptive composite regrid"))
    operator = _ace_operator(st, owned)
    private = _ace_copy(old.species, Val(D), T)
    state, newsource = _ace_physical(st, owned, private; operator)
    offset = old.electrode_voltage_energy - state.electrode_voltage_energy
    _ace_dielectric_electrode(st) ||
        iszero(offset) ||
        throw(ArgumentError("adaptive composite regrid changed the exact electrode voltage energy"))
    before, after = _ace_inventory(old, _ace_source(st, old.mesh, old.species)),
    _ace_inventory(state, newsource)
    U0, U1, K0, K1 = _acq_energy(old.operator, old.phi),
    _acq_energy(state.operator, state.phi),
    _kinetic_energy_rational(old.species),
    _kinetic_energy_rational(private)
    report = AdaptiveCompositeESRegridReport{D,T}(
        st.time,
        st.step,
        count,
        old.mesh.refinements,
        owned.refinements,
        length(old.mesh.addresses),
        length(owned.addresses),
        length(old.mesh.free),
        length(owned.free),
        U0,
        U1,
        K0,
        K1,
        U1 - U0,
        before,
        after,
        state.solve_report.max_residual,
        selection,
    )
    series = st._material_transition === nothing ? st._boundary_series : _ace_promote_material(st)
    history = if series === nothing
        old.step_report === nothing ? st._history : _ace_physical_history(st, old)
    elseif _ace_profile_series(series)
        _ace_profile_history(st, old, series.count)
    elseif _ace_material_series(series)
        _ace_material_history(st, old, series.count)
    else
        _ace_series_history(st, old, series.count)
    end
    if history !== nothing && !_ace_material_series(series)
        history = deepcopy(history)
    end
    phase = merge(
        _ace_phase(st; include_transition = st._material_transition === nothing),
        (
            epoch_start_time = st.time,
            epoch_start_step = st.step,
            regrid_count = count,
            mesh_work = st.mesh_work + U1 - U0,
            last_regrid_report = report,
        ),
    )
    if _ace_dielectric_electrode(st)
        phase = merge(phase, (electrode_regrid_offset = phase.electrode_regrid_offset + offset,))
    end
    regrid_witness = nothing
    if series !== nothing
        witness = _ace_regrid_witness(
            st,
            old,
            state,
            series.count;
            retain_material = _ace_material_series(series),
            retain_corners = _ace_composed_series(series),
        )
        series = merge(series, (; regrid = witness))
        phase = _ace_with_series(phase, series)
    elseif st._electrode_transition === nothing && _ace_corner_fallback_supported(st)
        regrid_witness =
            _ace_regrid_witness(st, old, state, 0; retain_material = true, retain_corners = true)
        phase = merge(phase, (; regrid_witness))
    end
    phi = copy(state.phi)
    _ace_physical_values(st, state, newsource)
    _ace_phase_check(st, state, history, phase)
    _ace_prepared(st, state, species, phi, history; series, regrid_witness)
    shape = _ace_previous_shape(st.mesh, report)
    return _ace_publish!(
        st,
        state,
        phi,
        st._owners,
        st._components,
        st._counts,
        history,
        phase,
        shape,
    )
end
function regrid!(st::AdaptiveCompositeElectrostaticPIC, species::AbstractVector, mesh)
    _ace_acquire(st)
    try
        _ace_ready(st, species)
        return _ace_regrid!(st, species, mesh, _ace_manual_selection())
    finally
        _ace_release(st)
    end
end
function _ace_inventory_check(
    inventory,
    st::AdaptiveCompositeElectrostaticPIC{D},
    flux = st.neumann_flux,
) where {D}
    mesh = st.mesh
    outward_flux = _acq_neumann_total(mesh, flux)
    if _camr_has_gauge(mesh)
        names = (
            :particle,
            :declared_background,
            :neutralizing_charge,
            :background,
            :source_total,
            :gauge_residual,
            :full_residual_sum,
        )
        flux === nothing || (names = (names..., :prescribed_neumann_flux))
        inventory isa NamedTuple &&
            keys(inventory) == names &&
            all(_sce_q_finite, values(inventory)) &&
            get(inventory, :prescribed_neumann_flux, zero(_CompositeQ)) == outward_flux &&
            inventory.background == inventory.declared_background + inventory.neutralizing_charge &&
            inventory.particle + inventory.background == inventory.source_total == outward_flux &&
            iszero(inventory.full_residual_sum) ||
            throw(ArgumentError("gauged composite inventory schema/closure differs"))
        return nothing
    end
    names = (
        :particle,
        :inside,
        :tail,
        :strata,
        :background,
        :free_conductor,
        :net_wall,
        :free_residual_sum,
    )
    flux === nothing || (names = (names..., :prescribed_neumann_flux))
    inventory isa NamedTuple &&
        keys(inventory) == names &&
        get(inventory, :prescribed_neumann_flux, zero(_CompositeQ)) == outward_flux &&
        inventory.strata isa Tuple &&
        length(inventory.strata) == 3^D ||
        throw(ArgumentError("adaptive composite inventory schema differs"))
    all(
            _sce_q_finite,
            (
                inventory.particle,
                inventory.inside,
                inventory.tail,
                inventory.strata...,
                inventory.background,
                inventory.free_conductor,
                inventory.net_wall,
                inventory.free_residual_sum,
                get(inventory, :prescribed_neumann_flux, zero(_CompositeQ)),
            ),
        ) &&
        inventory.inside == inventory.strata[(3^D+1)÷2] &&
        inventory.particle ==
        inventory.inside + inventory.tail ==
        sum(inventory.strata; init = zero(_CompositeQ)) &&
        inventory.net_wall == inventory.free_conductor + inventory.tail &&
        inventory.particle +
        inventory.background +
        inventory.free_conductor +
        inventory.free_residual_sum == outward_flux ||
        throw(ArgumentError("adaptive composite inventory identities differ"))
    if any(mesh.periodic_axes) || any(mesh.neumann_axes)
        for (sigma, charge) in zip(_acc_strata(Val(D)), inventory.strata)
            if any(d -> !_camr_grounded_axis(mesh, d) && !iszero(sigma[d]), 1:D)
                iszero(charge) || throw(
                    ArgumentError("adaptive composite non-grounded axis has wall-tail charge"),
                )
            end
        end
    end
    return nothing
end

include("adaptive_composite_material_transition.jl")
