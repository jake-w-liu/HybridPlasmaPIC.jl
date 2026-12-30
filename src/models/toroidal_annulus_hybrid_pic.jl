include("toroidal_annulus_contacts.jl")
include("toroidal_annulus_thermal_wall.jl")
include("toroidal_annulus_restitution_wall.jl")
include("toroidal_annulus_material_step.jl")
include("toroidal_annulus_ion_rf.jl")

struct _TAHStage{T}
    species::Vector{_ElectrostaticHostParticle{3,T}}
    beta::NTuple{3,Array{T,3}}
    pe::Array{T,3}
end
struct _TAHParticleRate{T}
    x::NTuple{3,Vector{T}}
    v::NTuple{3,Vector{T}}
end
struct _TAHRate{T}
    particles::Vector{_TAHParticleRate{T}}
    beta::NTuple{3,Array{T,3}}
    pe::Array{T,3}
end
mutable struct _TAHWork{T,F}
    old::_TAHStage{T}
    trial::_TAHStage{T}
    endpoint::_TAHStage{T}
    rates::NTuple{4,_TAHRate{T}}
    endpoint_rate::_TAHRate{T}
    fields::F
    moments::NTuple{4,Array{_CompositeQ,3}}
    Bcov::NTuple{3,Array{T,3}}
    curlB::NTuple{3,Array{T,3}}
    alpha::NTuple{3,Array{T,3}}
    gradient::NTuple{3,Array{T,3}}
    U::NTuple{3,Array{T,3}}
    curlE::NTuple{3,Array{T,3}}
    zero_current::NTuple{3,Array{T,3}}
    divue::Array{T,3}
    divbeta::Array{T,3}
end

struct ToroidalAnnulusStepReport{T}
    time::T
    step::Int
    dt::T
    before::NTuple{3,_CompositeQ}
    after::NTuple{3,_CompositeQ}
    stages::NTuple{4,ToroidalAnnulusStageReport{T}}
    endpoint::ToroidalAnnulusStageReport{T}
    controller_work::_CompositeQ
    stage_defect::_CompositeQ
    rk_defect::_CompositeQ
end

Base.isequal(a::ToroidalAnnulusStepReport, b::ToroidalAnnulusStepReport) =
    typeof(a) === typeof(b) &&
    all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
Base.hash(report::ToroidalAnnulusStepReport, seed::UInt) =
    hash((typeof(report), ntuple(i -> getfield(report, i), fieldcount(typeof(report)))), seed)

"""
    ToroidalAnnulusHybridPIC(mesh, species; closure=EvolvingElectrons{T}(5/3),
        beta0=nothing, axisymmetric_equilibrium=nothing, pe0=nothing,
        pressure_reservoir=(nothing,nothing), div_rtol=sqrt(eps(T)), div_atol=0,
        refresh_rtol=sqrt(eps(T)), rf_heating=nothing, ion_rf_heating=nothing,
        particle_boundary=:reject, max_wall_contacts=4096,
        wall_temperature=nothing, wall_seed=nothing, wall_angular_velocity=nothing,
        wall_restitution=nothing, wall_laws=nothing)

Coupled full-f ions, magnetic flux and adiabatic electron pressure on a
positive-J annulus. The flux starts from `beta0`, or from the table
`axisymmetric_equilibrium=(R=..., Z=..., psi=..., F=...)`, or else from the vacuum
field `1/R`. The table can hold a `pressure` profile in place of `pe0`.
Both walls conduct and keep their magnetic flux, and no electrons cross them.
A wall exchanges heat with the electrons only if it has a pressure reservoir.
This can be a nonnegative scalar, a face matrix, or a finite bath specified by
`(number_density=..., heat_capacity=..., initial_temperature=...)`.
Use `:initial_trace` for the initial pressures on both walls.
The `:specular`, `:thermal` and `:restitution`
particle policies use a full material drift between two frozen-position
collective source halves.
Thermal walls require positive `(inner, outer)` temperatures and a wall seed.
The optional `wall_angular_velocity=(inner, outer)` gives signed rotation about
the Cartesian z axis for the thermal walls. The restitution policy requires
`wall_restitution=(inner, outer)` with coefficients in `(0, 1]`. It dissipates
normal drift kinetic energy at a stationary wall.
The `:mixed` policy takes `wall_laws=(inner=..., outer=...)`. Each face can
be `:specular`, `(law=:restitution, coefficient=e)`, or
`(law=:thermal, temperature=Twall, seed=seed)`. A thermal face can also
supply its own signed `angular_velocity` about the Cartesian z axis.
"""
mutable struct ToroidalAnnulusHybridPIC{T,M,C,F}
    const mesh::M
    const closure::C
    const owners::Vector{_ElectrostaticHostParticle{3,T}}
    const beta::NTuple{3,Array{T,3}}
    const fields::F
    const pressure_reservoir::_TAHReservoirs{T}
    const rf_heating::Union{Nothing,_AnnulusRFSource{T}}
    const ion_rf_heating::Union{Nothing,_TAHIonRFSource{T}}
    const material::Union{Nothing,_TAHMaterialPolicy{T}}
    const div_rtol::T
    const div_atol::T
    const refresh_rtol::T
    const _counts::Vector{Int}
    const _qm::Vector{NTuple{2,T}}
    const _weights::Vector{Vector{T}}
    const _components::Vector{Tuple}
    const _normal_flux::Tuple{Tuple,Tuple}
    const work::_TAHWork{T,F}
    _committed::_TAHStage{T}
    _configuration::NamedTuple
    initialized::Bool
    time::T
    step::Int
    last_dt::T
    _accepted_clock::Tuple{T,Int,T}
    initial_energy::_CompositeQ
    controller_work::_CompositeQ
    stage_defect::_CompositeQ
    rk_defect::_CompositeQ
    rf_elapsed::_CompositeQ
    rf_opening::T
    _committed_rf_clock::Union{Nothing,Tuple{_CompositeQ,T}}
    rf_feedback::Union{Nothing,_TAHRFFeedbackPhase}
    _committed_rf_feedback::Union{Nothing,_TAHRFFeedbackPhase}
    pressure_bath::Union{Nothing,_TAHPressureBathPhase}
    ion_rf_phase::Union{Nothing,_TAHIonRFPhaseState{T}}
    _committed_ion_rf_phase::Union{Nothing,_TAHIonRFPhaseState{T}}
    last_report::Union{Nothing,ToroidalAnnulusStepReport{T},_TAHMaterialReport{T}}
    last_endpoint::Union{Nothing,ToroidalAnnulusStageReport{T}}
    _busy::Threads.Atomic{Bool}

    function ToroidalAnnulusHybridPIC{T,M,C,F}(
        mesh::M,
        closure::C,
        owners::Vector{_ElectrostaticHostParticle{3,T}},
        beta::NTuple{3,Array{T,3}},
        fields::F,
        pressure_reservoir::_TAHReservoirs{T},
        rf_heating::Union{Nothing,_AnnulusRFSource{T}},
        ion_rf_heating::Union{Nothing,_TAHIonRFSource{T}},
        material::Union{Nothing,_TAHMaterialPolicy{T}},
        div_rtol::T,
        div_atol::T,
        refresh_rtol::T,
        counts::Vector{Int},
        qm::Vector{NTuple{2,T}},
        weights::Vector{Vector{T}},
        components::Vector{Tuple},
        normal_flux::Tuple{Tuple,Tuple},
        work::_TAHWork{T,F},
        committed::_TAHStage{T},
        configuration::NamedTuple,
        initialized::Bool,
        time::T,
        step::Int,
        last_dt::T,
        initial_energy::_CompositeQ,
        controller_work::_CompositeQ,
        stage_defect::_CompositeQ,
        rk_defect::_CompositeQ,
        rf_elapsed::_CompositeQ,
        rf_opening::T,
        rf_feedback::Union{Nothing,_TAHRFFeedbackPhase},
        pressure_bath::Union{Nothing,_TAHPressureBathPhase},
        ion_rf_phase::Union{Nothing,_TAHIonRFPhaseState{T}},
        last_report::Union{Nothing,ToroidalAnnulusStepReport{T},_TAHMaterialReport{T}},
        last_endpoint::Union{Nothing,ToroidalAnnulusStageReport{T}},
        busy::Threads.Atomic{Bool},
    ) where {T,M,C,F}
        return new{T,M,C,F}(
            mesh,
            closure,
            owners,
            beta,
            fields,
            pressure_reservoir,
            rf_heating,
            ion_rf_heating,
            material,
            div_rtol,
            div_atol,
            refresh_rtol,
            counts,
            qm,
            weights,
            components,
            normal_flux,
            work,
            committed,
            configuration,
            initialized,
            time,
            step,
            last_dt,
            (time, step, last_dt),
            initial_energy,
            controller_work,
            stage_defect,
            rk_defect,
            rf_elapsed,
            rf_opening,
            rf_heating === nothing ? nothing : (deepcopy(rf_elapsed), rf_opening),
            rf_feedback,
            deepcopy(rf_feedback),
            pressure_bath,
            ion_rf_phase,
            deepcopy(ion_rf_phase),
            last_report,
            last_endpoint,
            busy,
        )
    end
end

function _tah_configuration(st)
    m = st.mesh
    config = (
        precision = eltype(st.beta[1]),
        n = m.n,
        R0 = m.R0,
        r_inner = m.r_inner,
        r_outer = m.r_outer,
        tau = m.tau,
        L = m.L,
        dx = m.dx,
        geometry = :circular_annulus_normalized_turns_sigma_minus_one,
        radii = Tuple(m.r),
        major_coordinates = Tuple(vec(m.R)),
        trigonometry = (Tuple(m.su), Tuple(m.cu), Tuple(m.sv), Tuple(m.cv)),
        sbp_norm = Tuple(m.op.sbp.H),
        transverse_symbols = Tuple(Tuple(work.ky) for work in m.op.transverse),
        metric = :original_tau_radius_major_coordinate_diagonal_v1,
        quadrature = :positive_J_times_stored_SBP_norm,
        coordinates = :logical_positions_cartesian_velocities,
        normalization = :Omega_ci_e1_mu0_1,
        closure = st.closure,
        shape = :complete_CIC_fold_x_periodic_turns,
        moments = :whole_collection_charge_cartesian_current,
        source_policy = :reject_underflowing_ohm_field,
        boundary = :conducting_faces_of_half_cells_v1,
        pressure_reservoir = map(_tah_pressure_reservoir_config, st.pressure_reservoir),
        normal_flux = st._normal_flux,
        sat_coefficient = 1,
        sat_bound = :h_nu_at_most_one_only,
        time_policy = :collective_RK4_all_sources_endpoint_refresh,
        count = Tuple(st._counts),
        charges_masses = Tuple(st._qm),
        weights = Tuple(Tuple(w) for w in st._weights),
        div_rtol = st.div_rtol,
        div_atol = st.div_atol,
        refresh_rtol = st.refresh_rtol,
    )
    if !isone(m.elongation)
        config = merge(
            config,
            (
                geometry = :elliptical_annulus_normalized_turns_sigma_minus_one,
                metric = :reciprocal_elongation_full_gram_v1,
                elongation = m.elongation,
            ),
        )
    end
    if _tah_shifted(m)
        radial = _tah_radially_shifted(m)
        geometry =
            radial ? :radially_shifted_annulus_normalized_turns_sigma_minus_one :
            :vertically_shifted_annulus_normalized_turns_sigma_minus_one
        metric = if radial
            :radial_shell_displacement_full_gram_v1
        elseif iszero(m.vertical_shift)
            config.metric
        else
            :radially_shifted_elongation_full_gram_v1
        end
        config = merge(
            config,
            (
                geometry = geometry,
                metric = metric,
                elongation = m.elongation,
                Z0 = m.Z0,
                vertical_shift = m.vertical_shift,
            ),
        )
        radial && (config = merge(config, (; radial_shift = m.radial_shift)))
    end
    if _tah_triangular(m)
        config = merge(
            config,
            (
                geometry = :triangular_annulus_normalized_turns_sigma_minus_one,
                metric = :triangular_section_full_gram_v1,
                triangularity = m.triangularity,
            ),
        )
    end
    if st.material !== nothing
        config = merge(
            config,
            (
                coordinates = :exact_cartesian_positions_logical_views_cartesian_velocities,
                shape = :exact_complementary_annulus_material_cic,
                time_policy = :collective_frozen_position_rk4_specular_drift_rk4,
                material_policy = :exact_cartesian_anchored_specular_drift,
                max_wall_contacts = st.material.max_wall_contacts,
            ),
        )
    end
    thermal = st.material === nothing ? nothing : st.material.thermal
    if thermal !== nothing
        config = merge(
            config,
            (
                time_policy = :collective_frozen_position_rk4_thermal_drift_rk4,
                material_policy = :anchored_keyed_stationary_diffuse_flux_maxwellian,
                wall_temperature = thermal.temperature,
                wall_seed = thermal.seed,
                wall_runtime = _collisional_runtime(),
            ),
        )
        if _tah_rotating_thermal(st)
            config = merge(
                config,
                (
                    material_policy = :anchored_keyed_rotating_diffuse_flux_maxwellian,
                    wall_angular_velocity = thermal.angular_velocity,
                ),
            )
        end
    end
    restitution = _tah_restitution(st)
    if restitution !== nothing
        config = merge(
            config,
            (
                time_policy = :collective_frozen_position_rk4_restitution_drift_rk4,
                material_policy = :stationary_anchored_normal_restitution,
                wall_restitution = restitution.coefficient,
            ),
        )
    end
    mixed = _tah_mixed_walls(st)
    if mixed !== nothing
        material_policy =
            _tah_mixed_rotating(mixed) ? :independent_rotating_annular_wall_laws :
            :independent_stationary_annular_wall_laws
        config = merge(
            config,
            (
                time_policy = :collective_frozen_position_rk4_mixed_wall_drift_rk4,
                material_policy = material_policy,
                wall_laws = (inner = mixed[1], outer = mixed[2]),
            ),
        )
        if any(face -> face isa _TAHThermalMixedWallFace, mixed)
            config = merge(config, (wall_runtime = _collisional_runtime(),))
        end
    end
    heat = st.rf_heating
    heat === nothing || (config = merge(config, (rf_heating = _tah_rf_config(heat),)))
    ions = st.ion_rf_heating
    return ions === nothing ? config : merge(config, (ion_rf_heating = _tah_ion_rf_config(ions),))
end

function _tah_stage_arrays(stage)
    arrays = Any[stage.species, stage.beta..., stage.pe]
    for p in stage.species
        append!(arrays, _tah_particle_arrays(p))
    end
    return arrays
end
function _tah_rate_arrays(rate)
    arrays = Any[rate.particles, rate.beta..., rate.pe]
    for p in rate.particles
        append!(arrays, (p.x..., p.v...))
    end
    return arrays
end
function _tah_owned_arrays(st)
    arrays = Any[
        st.owners,
        st.beta...,
        _tah_field_arrays(st.fields)...,
        st._counts,
        st._qm,
        st._weights,
        st._components,
    ]
    electrons = st.rf_heating
    if electrons !== nothing
        if electrons isa _AnnulusRFFeedback
            reference_projection = st._configuration.rf_heating.projection
            push!(arrays, electrons.projection, reference_projection)
            append!(arrays, electrons.projection)
            append!(arrays, reference_projection)
            for phase in (st.rf_feedback, st._committed_rf_feedback)
                push!(arrays, phase.samples)
                phase.density === nothing || push!(arrays, phase.density)
            end
        else
            push!(arrays, electrons.density, st._configuration.rf_heating.density)
        end
        envelope = electrons.envelope
        if envelope !== nothing
            reference = st._configuration.rf_heating.envelope
            push!(arrays, _linear_envelope_storage(envelope)..., reference.times, reference.gains)
        end
    end
    ions = st.ion_rf_heating
    if ions !== nothing
        reference = st._configuration.ion_rf_heating
        if ions isa _TAHIonRFTraceSource
            push!(arrays, ions.projection, reference.projection)
            append!(arrays, ions.projection)
            append!(arrays, reference.projection)
            ions isa _TAHJointIonRFHeating && push!(arrays, ions.receivers, reference.receivers)
        else
            push!(arrays, ions.node_power, reference.node_power)
        end
        _tah_ion_rf_phase_arrays!(arrays, st.ion_rf_phase)
        _tah_ion_rf_phase_arrays!(arrays, st._committed_ion_rf_phase)
        if ions.envelope !== nothing
            push!(
                arrays,
                _linear_envelope_storage(ions.envelope)...,
                reference.envelope.times,
                reference.envelope.gains,
            )
        end
    end
    for (profile, reference) in zip(st.pressure_reservoir, st._configuration.pressure_reservoir)
        profile isa Matrix && push!(arrays, profile, reference)
    end
    if st.material !== nothing && st.material.history !== nothing
        positions = st.material.history.phases
        push!(arrays, positions)
        append!(arrays, positions)
        st.last_report isa _TAHMaterialReport && push!(arrays, st.last_report.events)
    end
    append!(arrays, st._weights)
    for p in st.owners
        append!(arrays, _tah_particle_arrays(p))
    end
    for stage in (st._committed, st.work.old, st.work.trial, st.work.endpoint)
        append!(arrays, _tah_stage_arrays(stage))
    end
    for rate in (st.work.rates..., st.work.endpoint_rate)
        append!(arrays, _tah_rate_arrays(rate))
    end
    w = st.work
    append!(
        arrays,
        (
            _tah_field_arrays(w.fields)...,
            w.moments...,
            w.Bcov...,
            w.curlB...,
            w.alpha...,
            w.gradient...,
            w.U...,
            w.curlE...,
            w.zero_current...,
            w.divue,
            w.divbeta,
        ),
    )
    append!(arrays, _tah_mesh_arrays(st.mesh))
    return arrays
end

function _tah_storage(st::ToroidalAnnulusHybridPIC{T}, species; values = true) where {T}
    _tah_geometry(st.mesh)
    _tah_rf_feedback(st) ==
    (st.rf_feedback isa _TAHRFFeedbackPhase) ==
    (st._committed_rf_feedback isa _TAHRFFeedbackPhase) ||
        throw(ArgumentError("annular RF feedback phase differs from its source"))
    _tah_has_pressure_bath(st) == (st.pressure_bath isa _TAHPressureBathPhase) ||
        throw(ArgumentError("annular pressure bath phase differs from its contacts"))
    st.ion_rf_phase isa _tah_ion_rf_phase_type(st.ion_rf_heating, T) &&
        typeof(st.ion_rf_phase) === typeof(st._committed_ion_rf_phase) ||
        throw(ArgumentError("annular ion RF phase differs from its source"))
    species isa AbstractVector || throw(ArgumentError("annular species must be ordered"))
    Base.require_one_based_indexing(species)
    length(species) ==
    length(st.owners) ==
    length(st._counts) ==
    length(st._qm) ==
    length(st._weights) ==
    length(st._components) || throw(DimensionMismatch("annular fixed population layout changed"))
    isequal(st._configuration, _tah_configuration(st)) ||
        throw(ArgumentError("annular fixed configuration changed"))
    st.rf_heating === nothing || _validate_linear_envelope(st.rf_heating.envelope)
    st.ion_rf_heating === nothing || _validate_linear_envelope(st.ion_rf_heating.envelope)
    for (k, p) in enumerate(species)
        _tah_particle_storage(p, T)
        p === st.owners[k] &&
            length(p.weight) == st._counts[k] &&
            length(st._components[k]) == 9 &&
            all(pair -> pair[1] === pair[2], zip(_tah_particle_arrays(p), st._components[k])) ||
            throw(ArgumentError("annular owner/component/count binding changed"))
        if values
            _tah_particle_values(p, st.mesh)
            isequal((p.q, p.m), st._qm[k]) && isequal(p.weight, st._weights[k]) ||
                throw(ArgumentError("annular original particle factors/weights changed"))
        end
    end
    n = st.mesh.n
    for stage in (st._committed, st.work.old, st.work.trial, st.work.endpoint)
        length(stage.species) == length(st.owners) ||
            throw(DimensionMismatch("annular stage population layout changed"))
        all(a -> a isa Array{T,3} && size(a) == n, (stage.beta..., stage.pe)) ||
            throw(DimensionMismatch("annular stage field geometry changed"))
        for (k, p) in enumerate(stage.species)
            _tah_particle_storage(p, T)
            length(p.weight) == st._counts[k] ||
                throw(DimensionMismatch("annular stage count changed"))
        end
    end
    for rate in (st.work.rates..., st.work.endpoint_rate)
        length(rate.particles) == length(st.owners) ||
            throw(DimensionMismatch("annular rate population layout changed"))
        all(a -> a isa Array{T,3} && size(a) == n, (rate.beta..., rate.pe)) ||
            throw(DimensionMismatch("annular rate field geometry changed"))
        for (k, p) in enumerate(rate.particles)
            all(a -> a isa Vector{T} && length(a) == st._counts[k], (p.x..., p.v...)) ||
                throw(DimensionMismatch("annular particle-rate geometry changed"))
        end
    end
    w = st.work
    all(
        a -> a isa Array{T,3} && size(a) == n,
        (
            st.beta...,
            _tah_field_arrays(st.fields)...,
            _tah_field_arrays(w.fields)...,
            w.Bcov...,
            w.curlB...,
            w.alpha...,
            w.gradient...,
            w.U...,
            w.curlE...,
            w.zero_current...,
            w.divue,
            w.divbeta,
        ),
    ) && all(a -> a isa Array{_CompositeQ,3} && size(a) == n, w.moments) ||
        throw(DimensionMismatch("annular work/field geometry changed"))
    all(a -> all(_particle_stored_zero, a), w.zero_current) ||
        throw(ArgumentError("annular inactive transport scratch changed"))
    _tah_independent(_tah_owned_arrays(st))
    return nothing
end

function _tah_make_stage(species, beta, pe, ::Type{T}) where {T}
    return _TAHStage{T}(_tah_clone_species(species, T), map(copy, beta), copy(pe))
end
function _tah_make_rate(counts, n, ::Type{T}) where {T}
    particles = [
        _TAHParticleRate{T}(ntuple(_ -> zeros(T, count), 3), ntuple(_ -> zeros(T, count), 3))
        for count in counts
    ]
    return _TAHRate{T}(particles, ntuple(_ -> zeros(T, n), 3), zeros(T, n))
end

function _tah_reservoir_pressure(value::Real, ::Type{T}) where {T}
    stored = _require_finite_nonnegative_real("annular pressure reservoir", value, T)
    (iszero(value) || !iszero(stored)) ||
        throw(ArgumentError("nonzero pressure reservoir disappears on conversion"))
    return stored
end

function _tah_reservoir_face(value, dims, ::Type{T}) where {T}
    value === nothing && return nothing
    value isa Real && return _tah_reservoir_pressure(value, T)
    value isa NamedTuple && return _tah_pressure_bath(value, T)
    value isa AbstractMatrix || throw(
        ArgumentError("annular pressure reservoir requires a scalar, face matrix or finite bath"),
    )
    size(value) == dims || throw(
        DimensionMismatch("annular pressure reservoir matrix must match the transverse nodes"),
    )
    Base.require_one_based_indexing(value)
    result = Matrix{T}(undef, dims)
    for I in CartesianIndices(result)
        sample = value[I]
        sample isa Real || throw(ArgumentError("annular pressure reservoir values must be real"))
        result[I] = _tah_reservoir_pressure(sample, T)
    end
    return result
end

function _tah_reservoirs_at_initialization(
    setting,
    pressure,
    mesh::ToroidalAnnulusGrid{T},
) where {T}
    if setting === :initial_trace
        return (copy(view(pressure, 1, :, :)), copy(view(pressure, mesh.n[1], :, :)))
    end
    setting isa Union{Tuple,AbstractVector} && length(setting) == 2 ||
        throw(DimensionMismatch("annular pressure reservoirs require two faces"))
    setting isa AbstractVector && Base.require_one_based_indexing(setting)
    dims = Base.tail(mesh.n)
    return ntuple(side -> _tah_reservoir_face(setting[side], dims, T), Val(2))
end

_tah_profiled_pressure(st) = any(value -> value isa Matrix, st.pressure_reservoir)

function ToroidalAnnulusHybridPIC(
    mesh::ToroidalAnnulusGrid{T},
    species::AbstractVector;
    closure = EvolvingElectrons{T}(T(5) / T(3)),
    beta0 = nothing,
    axisymmetric_equilibrium = nothing,
    pe0 = nothing,
    pressure_reservoir = (nothing, nothing),
    div_rtol = sqrt(eps(T)),
    div_atol = zero(T),
    refresh_rtol = sqrt(eps(T)),
    rf_heating = nothing,
    ion_rf_heating = nothing,
    particle_boundary::Symbol = :reject,
    max_wall_contacts::Integer = 4096,
    wall_temperature = nothing,
    wall_seed = nothing,
    wall_angular_velocity = nothing,
    wall_restitution = nothing,
    wall_laws = nothing,
) where {T}
    _tah_geometry(mesh)
    heat = _tah_rf_bind(mesh, rf_heating)
    material = _tah_material_policy(
        T,
        particle_boundary,
        max_wall_contacts,
        wall_temperature,
        wall_seed,
        wall_angular_velocity,
        wall_restitution,
        wall_laws,
    )
    closure isa EvolvingElectrons{T} ||
        throw(ArgumentError("annular hybrid requires grid-precision EvolvingElectrons"))
    closure.γ > one(T) && isfinite(closure.γ) ||
        throw(ArgumentError("annular gamma must exceed one"))
    Base.require_one_based_indexing(species)
    isempty(species) && throw(ArgumentError("annular hybrid requires at least one population"))
    for p in species
        _tah_particle_storage(p, T)
        _tah_particle_values(p, mesh)
    end
    ion_heat = _tah_ion_rf_bind(mesh, ion_rf_heating, species)
    if heat isa _AnnulusRFFeedback && ion_heat isa _TAHIonRFTraceSource
        # Both launches convert the same normalized plasma to SI profiles.
        # Equal inertial lengths alone do not fix the temperature scale.
        isequal(heat.ray.units, ion_heat.ray.units) ||
            throw(ArgumentError("live annular electron and ion RF require common reference units"))
    end
    equilibrium_seed = if axisymmetric_equilibrium === nothing
        nothing
    else
        beta0 === nothing || throw(ArgumentError("supply beta0 or axisymmetric_equilibrium"))
        pe0 === nothing ||
            !hasproperty(axisymmetric_equilibrium, :pressure) ||
            throw(ArgumentError("supply pe0 or the equilibrium electron pressure profile"))
        _tah_axisymmetric_equilibrium_seed(mesh, axisymmetric_equilibrium)
    end
    initial_beta = if equilibrium_seed !== nothing
        equilibrium_seed.beta
    elseif beta0 === nothing
        toroidal_annulus_vacuum_flux(mesh; strength = one(T))
    else
        beta0
    end
    initial_beta isa NTuple{3,Array{T,3}} &&
        all(a -> size(a) == mesh.n && all(isfinite, a), initial_beta) ||
        throw(ArgumentError("annular beta0 requires matching finite ordinary arrays"))
    imported_pressure = equilibrium_seed === nothing ? nothing : equilibrium_seed.pressure
    pressure = if imported_pressure !== nothing
        imported_pressure
    elseif pe0 === nothing
        zeros(T, mesh.n)
    elseif pe0 isa Real
        p = _require_finite_nonnegative_real("annular initial pressure", pe0, T)
        (iszero(pe0) || !iszero(p)) ||
            throw(ArgumentError("nonzero annular pressure disappears on conversion"))
        fill(p, mesh.n)
    else
        pe0 isa Array{T,3} && size(pe0) == mesh.n && all(p -> isfinite(p) && p >= 0, pe0) ||
            throw(ArgumentError("annular pe0 requires matching nonnegative finite pressure"))
        pe0
    end
    reservoirs = _tah_reservoirs_at_initialization(pressure_reservoir, pressure, mesh)
    r = _require_finite_nonnegative_real("annular div_rtol", div_rtol, T)
    a = _require_finite_nonnegative_real("annular div_atol", div_atol, T)
    refresh = _require_finite_positive_real("annular refresh_rtol", refresh_rtol, T)
    r < 1 && (r > 0 || a > 0) && refresh < 1 || throw(
        ArgumentError("annular relative tolerances must be below one with positive allowance"),
    )
    original = Any[initial_beta..., pressure, _tah_mesh_arrays(mesh)...]
    for p in species
        append!(original, _tah_particle_arrays(p))
    end
    _tah_independent(original)
    owned = ToroidalAnnulusGrid(
        mesh.n;
        R0 = mesh.R0,
        r_inner = mesh.r_inner,
        r_outer = mesh.r_outer,
        elongation = mesh.elongation,
        Z0 = mesh.Z0,
        vertical_shift = mesh.vertical_shift,
        radial_shift = mesh.radial_shift,
        triangularity = mesh.triangularity,
        T = T,
    )
    beta = map(copy, initial_beta)
    fields = _tah_fields(T, owned.n)
    copyto!(fields.pe, pressure)
    counts = Int[length(p.weight) for p in species]
    stage() = _tah_make_stage(species, beta, fields.pe, T)
    vector() = ntuple(_ -> zeros(T, owned.n), 3)
    work = _TAHWork{T,typeof(fields)}(
        stage(),
        stage(),
        stage(),
        ntuple(_ -> _tah_make_rate(counts, owned.n, T), 4),
        _tah_make_rate(counts, owned.n, T),
        _tah_fields(T, owned.n),
        ntuple(_ -> fill(zero(_CompositeQ), owned.n), 4),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        zeros(T, owned.n),
        zeros(T, owned.n),
    )
    normal = ntuple(2) do side
        radial = side == 1 ? 1 : owned.n[1]
        Tuple(beta[1][radial, j, k] for k = 1:owned.n[3] for j = 1:owned.n[2])
    end
    z = zero(_CompositeQ)
    st = ToroidalAnnulusHybridPIC{T,typeof(owned),typeof(closure),typeof(fields)}(
        owned,
        closure,
        _ElectrostaticHostParticle{3,T}[p::_ElectrostaticHostParticle{3,T} for p in species],
        beta,
        fields,
        reservoirs,
        heat,
        ion_heat,
        material,
        r,
        a,
        refresh,
        counts,
        NTuple{2,T}[(p.q, p.m) for p in species],
        Vector{T}[copy(p.weight) for p in species],
        Tuple[_tah_particle_arrays(p) for p in species],
        normal,
        work,
        stage(),
        NamedTuple(),
        false,
        zero(T),
        0,
        zero(T),
        z,
        z,
        z,
        z,
        z,
        zero(T),
        _tah_rf_initial_feedback(heat),
        _tah_initial_pressure_bath(reservoirs),
        _tah_ion_rf_initial(owned, ion_heat),
        nothing,
        nothing,
        Threads.Atomic{Bool}(false),
    )
    config = _tah_configuration(st)
    mutable_configuration = heat !== nothing || ion_heat !== nothing || _tah_profiled_pressure(st)
    st._configuration = mutable_configuration ? deepcopy(config) : config
    _tah_storage(st, species)
    return st
end

function _tah_acquire(st)
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("annular hybrid already has an active operation"))
    return nothing
end
_tah_release(st) = (Threads.atomic_xchg!(st._busy, false); nothing)

function _tah_copy!(destination, species, beta, pe)
    _pic_prepare_species_stages!(destination.species, species)
    foreach(copyto!, destination.beta, beta)
    copyto!(destination.pe, pe)
    return nothing
end

function _tah_rhs!(
    rate,
    st::ToroidalAnnulusHybridPIC{T},
    stage,
    h::T,
    rf_gain,
    metric,
    bath_energy = _tah_bath_energy(st.pressure_bath);
    stored_E = nothing,
) where {T}
    data = _tah_prepare_fields!(st, stage, rate, h, rf_gain, bath_energy, metric, stored_E)
    kinetic = particle = zero(_CompositeQ)
    Q = _exact_rational
    fields = st.work.fields
    field_free = st.material !== nothing && all(a -> all(iszero, a), (fields.E..., fields.B...))
    zeros3 = ntuple(_ -> zero(T), 3)
    for (p, output) in zip(stage.species, rate.particles)
        # Exact sums of weight * velocity * acceleration (or electric field) products.
        powers, works = _ExactTripleSum(), _ExactTripleSum()
        for marker in eachindex(p.weight)
            E, B = if field_free
                # A zero-charge marker skipped deposition, so still check its stencil.
                if iszero(p.weight[marker]) || iszero(p.q)
                    _tah_material_cic(st.mesh, ntuple(d -> p.x[d][marker], 3))
                end
                zeros3, zeros3
            else
                _tah_gather(st, p, marker)
            end
            velocity = ntuple(c -> p.v[c][marker], 3)
            acceleration = _sheared_lorentz_rate(p.q, p.m, E, velocity, B)
            rates =
                st.material === nothing ?
                _tah_position_rate(st.mesh, ntuple(c -> p.x[c][marker], 3), velocity) : nothing
            for c = 1:3
                output.x[c][marker] = rates === nothing ? zero(T) : rates[c]
                output.v[c][marker] = acceleration[c]
                _add_product!(powers, p.weight[marker], velocity[c], acceleration[c])
                _add_product!(works, p.weight[marker], velocity[c], E[c])
            end
        end
        kinetic += Q(p.m) * _exact_rational(powers)
        particle += Q(p.q) * _exact_rational(works)
    end
    return _tah_stage_report(T, h, data, kinetic, particle)
end

function _tah_affine!(destination, original, rates, affine, components)
    _tah_copy!(destination, original.species, original.beta, original.pe)
    for k in eachindex(destination.species), c = 1:3, name in components
        _rk4_affine_array!(
            getproperty(destination.species[k], name)[c],
            getproperty(original.species[k], name)[c],
            map(r -> getproperty(r.particles[k], name)[c], rates),
            affine,
            isfinite,
            "annular RK particle stage is not representable",
        )
    end
    for c = 1:3
        _rk4_affine_array!(
            destination.beta[c],
            original.beta[c],
            map(r -> r.beta[c], rates),
            affine,
            isfinite,
            "annular RK magnetic stage is not representable",
        )
    end
    _rk4_affine_array!(
        destination.pe,
        original.pe,
        map(r -> r.pe, rates),
        affine,
        x -> isfinite(x) && x >= 0,
        "annular RK pressure must remain nonnegative",
    )
    return nothing
end

# All four stages use the same prescribed gain or prepared feedback load.
function _tah_copy_rate!(destination, source)
    foreach(copyto!, destination.beta, source.beta)
    copyto!(destination.pe, source.pe)
    for (to, from) in zip(destination.particles, source.particles)
        foreach(copyto!, to.x, from.x)
        foreach(copyto!, to.v, from.v)
    end
    return destination
end

# In a material kick _tah_affine! copies the positions and inventory unchanged.
# Compare every other stage input, including the sign of stored zeros.
function _tah_same_kick(w)
    return isequal(w.trial.beta, w.old.beta) &&
           isequal(w.trial.pe, w.old.pe) &&
           all(i -> isequal(w.trial.species[i].v, w.old.species[i].v), eachindex(w.old.species))
end

# Apply the first-half RF exposure only to the trial midpoint. Recompute
# the complete pressure rate from the current stage fields to avoid
# subtracting the source from an already rounded rate. The endpoint
# buffer is scratch until the final refresh.
function _tah_midpoint_rate!(st, rate, heating, metric, bath)
    heating === nothing && return rate
    w = st.work
    targets = _tah_pressure_targets(st, bath)
    _tah_pressure_rate!(w.endpoint_rate.pe, st, w.fields, targets, heating, metric)
    return _TAHRate(rate.particles, rate.beta, w.endpoint_rate.pe)
end

# `opening`, when given, is the readiness evaluation of this state with the same
# interval, gain and bath; it then stands for the first stage, whose rates are in
# `endpoint_rate`.
function _tah_rk4_stages!(
    st,
    h,
    rf_gain,
    metric,
    bath_opening,
    opening = nothing,
    midpoint = nothing,
)
    w = st.work
    components = st.material === nothing ? (:x, :v) : (:v,)
    p1 = if opening === nothing
        _tah_rhs!(w.rates[1], st, w.old, h, rf_gain, metric, bath_opening)
    else
        _tah_copy_rate!(w.rates[1], w.endpoint_rate)
        opening
    end
    first_rate = _tah_midpoint_rate!(st, w.rates[1], midpoint, metric, bath_opening)
    _tah_affine!(w.trial, w.old, (first_rate,), _RK4Affine(h, 2), components)
    repeat = st.material !== nothing && bath_opening === nothing && _tah_same_kick(w)
    if repeat
        # Both midpoint evaluations have the same inputs as the opening.
        _tah_copy_rate!(w.rates[2], w.rates[1])
        _tah_copy_rate!(w.rates[3], w.rates[1])
        p2 = p3 = p1
    else
        bath2 = _tah_bath_stage_energy(st, bath_opening, p1, h, 2)
        p2 = _tah_rhs!(w.rates[2], st, w.trial, h, rf_gain, metric, bath2)
        second_rate = _tah_midpoint_rate!(st, w.rates[2], midpoint, metric, bath2)
        _tah_affine!(w.trial, w.old, (second_rate,), _RK4Affine(h, 2), components)
        bath3 = _tah_bath_stage_energy(st, bath_opening, p2, h, 2)
        p3 = _tah_rhs!(w.rates[3], st, w.trial, h, rf_gain, metric, bath3)
    end
    _tah_affine!(w.trial, w.old, (w.rates[3],), _RK4Affine(h, 1), components)
    # A full increment can round differently from the half increment.
    p4 = if repeat && _tah_same_kick(w)
        _tah_copy_rate!(w.rates[4], w.rates[1])
        p1
    else
        bath4 = _tah_bath_stage_energy(st, bath_opening, p3, h, 1)
        _tah_rhs!(w.rates[4], st, w.trial, h, rf_gain, metric, bath4)
    end
    _tah_affine!(w.endpoint, w.old, w.rates, _RK4Affine(h, 6), components)
    stages = (p1, p2, p3, p4)
    return stages, _tah_bath_rk_energy(st, bath_opening, h, stages)
end

function _tah_wrap!(stage)
    for p in stage.species, d = 2:3, marker in eachindex(p.weight)
        p.x[d][marker] = _periodic_coordinate(
            p.x[d][marker],
            zero(eltype(p.weight)),
            one(eltype(p.weight)),
            one(eltype(p.weight)),
        )
    end
    return nothing
end

function _tah_reservoirs(st, species, beta, pe, metric)
    magnetic = thermal = zero(_CompositeQ)
    gamma = _exact_rational(st.closure.γ)
    squares, pressures = ntuple(_ -> _ExactProductSum(), 4), _ExactProductSum()
    for ring in CartesianIndices(metric.volumes)
        foreach(_reset_product_sum!, (squares..., pressures))
        for k in axes(pe, 3)
            I = CartesianIndex(ring, k)
            flux = _tah_stored(beta, I)
            # The order of the metric tensor (g11, g12, g22, g33).
            _add_product!(squares[1], flux[1], flux[1])
            _add_product!(squares[2], flux[1], flux[2])
            _add_product!(squares[2], flux[1], flux[2])
            _add_product!(squares[3], flux[2], flux[2])
            _add_product!(squares[4], flux[3], flux[3])
            _add_product!(pressures, pe[I], one(eltype(pe)))
        end
        (; J, tensor), volume = metric.exact[ring], metric.volumes[ring]
        magnetic += volume * _tah_dot(tensor, map(_exact_rational, squares)) / (2 * J^2)
        thermal += volume * _exact_rational(pressures) / (gamma - 1)
    end
    return (_kinetic_energy_rational(species), magnetic, thermal)
end

function _tah_report_valid(report::ToroidalAnnulusStageReport{T}) where {T}
    all(
            _sce_q_finite,
            (
                report.divergence,
                report.divergence_tolerance,
                report.nu...,
                report.kinetic_power,
                report.particle_work,
                report.grid_work,
                report.current_work,
                report.magnetic_power,
                report.thermal_power,
                report.pressure_work,
                report.thermal_controller...,
                report.lorentz_defect,
                report.shape_defect,
                report.ohm_defect,
                report.magnetic_defect,
                report.thermal_defect,
                report.balance_defect,
                report.logical_curl_defect,
                report.pressure_assembly_defect,
            ),
        ) &&
        isfinite(report.dt) &&
        report.dt >= 0 &&
        0 <= report.divergence <= report.divergence_tolerance &&
        all(>=(0), report.nu) &&
        all(f -> _exact_rational(report.dt) * f <= 1, report.nu) &&
        report.lorentz_defect == report.kinetic_power - report.particle_work &&
        report.shape_defect == report.particle_work - report.grid_work &&
        report.ohm_defect == report.grid_work - report.current_work + report.pressure_work &&
        report.magnetic_defect == report.magnetic_power + report.current_work &&
        report.thermal_defect ==
        report.thermal_power - sum(report.thermal_controller) - report.pressure_work &&
        report.balance_defect ==
        report.lorentz_defect +
        report.shape_defect +
        report.ohm_defect +
        report.magnetic_defect +
        report.thermal_defect ||
        throw(ArgumentError("annular stage receipt has inconsistent source/work/admission values"))
    return nothing
end

function _tah_integral(stages, h, value)
    Q = _exact_rational
    return Q(h) * sum(
        (weight * value(stage) for (weight, stage) in zip((1, 2, 2, 1), stages));
        init = zero(_CompositeQ),
    ) / 6
end

function _tah_step_report(
    time,
    count,
    h,
    before,
    after,
    stages,
    endpoint,
    ion_work = zero(_CompositeQ),
)
    controller = _tah_integral(stages, h, r -> sum(r.thermal_controller))
    defect = _tah_integral(stages, h, r -> r.balance_defect)
    rk =
        sum(after) - sum(before) - ion_work -
        _tah_integral(stages, h, r -> r.kinetic_power + r.magnetic_power + r.thermal_power)
    return ToroidalAnnulusStepReport(
        time,
        count,
        h,
        before,
        after,
        stages,
        endpoint,
        controller,
        defect,
        rk,
    )
end

function _tah_step_valid(
    report::ToroidalAnnulusStepReport,
    time,
    count,
    h,
    ion_work = zero(_CompositeQ),
)
    isequal(report.time, time) &&
        report.step == count &&
        isequal(report.dt, h) &&
        isfinite(h) &&
        h > 0 &&
        all(x -> _sce_q_finite(x) && x >= 0, (report.before..., report.after...)) ||
        throw(ArgumentError("annular physical step report has invalid phase/reservoirs"))
    foreach(_tah_report_valid, (report.stages..., report.endpoint))
    all(r -> isequal(r.dt, h), (report.stages..., report.endpoint)) ||
        throw(ArgumentError("annular stage durations differ"))
    expected = _tah_step_report(
        time,
        count,
        h,
        report.before,
        report.after,
        report.stages,
        report.endpoint,
        ion_work,
    )
    all(
        name -> getfield(report, name) == getfield(expected, name),
        (:controller_work, :stage_defect, :rk_defect),
    ) &&
        sum(report.after) - sum(report.before) - report.controller_work - ion_work ==
        report.stage_defect + report.rk_defect ||
        throw(ArgumentError("annular complete step energy ledger is inconsistent"))
    return nothing
end

# A material step has two exactly representable halves. Below the
# second normal binade this requires an even number of subnormal ticks.
_tah_even_ticks(h::T) where {T} = h >= 2floatmin(T) || iseven(_fixed_clock_bits(h))

# Every material duration has an exact half, so the accumulated clock does too.
# Below 2floatmin, sums on this even lattice are exact. Above it, halving
# preserves nearest rounding. Count the reachable clocks on that same lattice.
function _tah_clock_interval(st, time, count, h)
    st.material === nothing && return _step_clock_interval(time, count, h)
    return _tah_even_ticks(time) &&
           _tah_even_ticks(h) &&
           _step_clock_interval(time / 2, count, h / 2)
end

_tah_ion_rf_clock(::Nothing) = nothing
_tah_ion_rf_clock(phase::_TAHJointIonRFPhase) = first(phase.receivers)
_tah_ion_rf_clock(phase) = _tah_ion_rf_receiver(phase)

function _tah_phase(
    st,
    metric,
    reservoirs,
    initialized,
    time,
    count,
    h,
    initial,
    controller,
    defect,
    rk,
    report,
    endpoint,
    rf_elapsed;
    rf_opening,
    rf_feedback = st.rf_feedback,
    pressure_bath = st.pressure_bath,
    ion_rf_phase = st.ion_rf_phase,
    material_history = nothing,
)
    T = eltype(st.beta[1])
    reservoirs isa NTuple{3,_CompositeQ} && all(x -> _sce_q_finite(x) && x >= 0, reservoirs) ||
        throw(ArgumentError("annular current physical reservoirs are invalid"))
    energy = sum(reservoirs)
    history_type = st.material === nothing ? Nothing : _tah_material_history_type(st, T)
    material_history isa history_type ||
        throw(ArgumentError("annular physical phase and material owner differ"))
    initialized === true &&
        time isa T &&
        count isa Int &&
        h isa T &&
        count >= 0 &&
        isfinite(time) &&
        time >= 0 &&
        isfinite(h) &&
        h >= 0 &&
        all(_sce_q_finite, (initial, controller, defect, rk)) &&
        initial >= 0 &&
        endpoint isa ToroidalAnnulusStageReport{T} ||
        throw(ArgumentError("annular synchronous phase/accounting is invalid"))
    _tah_ion_rf_validate(st, ion_rf_phase, time, count, h)
    energy - initial - controller - _tah_material_energy(material_history) -
    _tah_ion_rf_stored(ion_rf_phase) == defect + rk ||
        throw(ArgumentError("annular synchronous energy ledger is inconsistent"))
    receiver = _tah_ion_rf_clock(ion_rf_phase)
    if st.rf_heating !== nothing && receiver !== nothing
        # Both sources accumulate the same accepted intervals even when
        # their envelopes or launch reservoirs deliver different work.
        isequal(rf_elapsed, receiver.elapsed) &&
            (_tah_rf_schedule(st) === nothing || isequal(rf_opening, receiver.opening)) ||
            throw(ArgumentError("annular electron and ion RF clocks differ"))
    end
    _tah_rf_phase(st, time, count, h, rf_elapsed, rf_opening)
    if st.material !== nothing && count > 1 && (st.rf_heating !== nothing || receiver !== nothing)
        elapsed = receiver === nothing ? rf_elapsed : receiver.elapsed
        opening = receiver === nothing ? rf_opening : receiver.opening
        limit = _step_time_denominator(T) >> 1
        _tah_even_ticks(time) &&
            _tah_even_ticks(opening) &&
            # A material duration is a multiple of two subnormal ticks.
            # Until the clock spacing exceeds two ticks the sum stays exact.
            (time >= 4floatmin(T) || elapsed == _exact_rational(time)) &&
            (
                iszero(opening) ||
                opening >= 4floatmin(T) ||
                elapsed - _exact_rational(h) == _exact_rational(opening)
            ) &&
            _step_time_on_grid(elapsed, limit) &&
            elapsed - _exact_rational(h) >= (count - 1) // limit ||
            throw(ArgumentError("annular RF exposure differs from the material half steps"))
    end
    _tah_rf_feedback_validate(st, rf_feedback, time, count, h, rf_elapsed, rf_opening)
    _tah_report_valid(endpoint)
    isequal(endpoint.dt, h) ||
        throw(ArgumentError("annular endpoint duration differs from completed interval"))
    if count == 0
        _particle_stored_zero(time) &&
            _particle_stored_zero(h) &&
            report === nothing &&
            all(iszero, (controller, defect, rk)) ||
            throw(ArgumentError("unadvanced annular phase carries completed-step history"))
    else
        report_type = _tah_material_report_type(st, T)
        time > 0 && 0 < h <= time && report isa report_type ||
            throw(ArgumentError("advanced annular phase lacks a real positive completed interval"))
        _tah_step_valid(report, time, count, h, _tah_ion_rf_last_stored(ion_rf_phase))
        report.after == reservoirs && isequal(report.endpoint, endpoint) || throw(
            ArgumentError(
                "annular preceding report differs from its current primary energy/endpoint",
            ),
        )
        if count == 1
            isequal(time, h) &&
                sum(report.before) == initial &&
                controller == report.controller_work &&
                defect == report.stage_defect &&
                rk == report.rk_defect ||
                throw(ArgumentError("annular first completed interval/history is inconsistent"))
        elseif !_tah_clock_interval(st, time, count, h)
            throw(ArgumentError("annular last interval cannot advance the recorded clock"))
        end
    end
    _tah_pressure_bath_validate(st, metric, pressure_bath, count, h, report, controller)
    _tah_material_history_valid(st, material_history, report, count, h)
    return nothing
end

function _tah_same_primary(st, species)
    current = st._committed
    # The opening plasma is no longer available. Compare the trace with
    # the accepted receipt before diagnostics, saving or another advance.
    phase, accepted = st.rf_feedback, st._committed_rf_feedback
    if phase !== nothing
        accepted isa _TAHRFFeedbackPhase &&
            isequal(phase.samples, accepted.samples) &&
            isequal(phase.density, accepted.density) &&
            isequal(phase.power, accepted.power) &&
            isequal(phase.opening, accepted.opening) &&
            isequal(phase.total, accepted.total) ||
            throw(ArgumentError("annular RF feedback differs from the accepted trace"))
    end
    _tah_same_ion_receipt(st.ion_rf_phase, st._committed_ion_rf_phase) ||
        throw(ArgumentError("annular ion RF history differs from the accepted receipt"))
    all(pair -> isequal(pair[1], pair[2]), zip(st.beta, current.beta)) &&
        isequal(st.fields.pe, current.pe) ||
        throw(ArgumentError("annular primary fields changed; call init!"))
    for (p, saved) in zip(species, current.species)
        isequal((p.q, p.m), (saved.q, saved.m)) && all(
            pair -> isequal(pair[1], pair[2]),
            zip(_tah_particle_arrays(p), _tah_particle_arrays(saved)),
        ) || throw(ArgumentError("annular physical particle values/provenance changed; call init!"))
        all(d -> all(x -> 0 <= x < 1, p.x[d]), 2:3) ||
            throw(ArgumentError("annular completed turns must be half-open representatives"))
    end
    return nothing
end

function _tah_refresh(saved, prepared, tolerance)
    for name in keys(saved)
        left, right = getproperty(saved, name), getproperty(prepared, name)
        if name in (:n, :Ji, :pe)
            isequal(left, right) || throw(
                ArgumentError(
                    "annular source/pressure field differs from actual complete populations",
                ),
            )
        else
            _sh_relative_block(left, right, tolerance)
        end
    end
    return nothing
end

# Check the live bindings, primary state, receipts and accounting before
# rebuilding a field endpoint or detaching the state for a writer.
function _tah_live_phase(st, species)
    _tah_storage(st, species)
    species = st.owners
    st.initialized || throw(ArgumentError("initialize the annular hybrid before evolution or save"))
    _tah_same_primary(st, species)
    material_history = st.material === nothing ? nothing : st.material.history
    _tah_material_positions(st, material_history, species)
    metric = _tah_metric(st.mesh)
    reservoirs = _tah_reservoirs(st, species, st.beta, st.fields.pe, metric)
    _tah_phase(
        st,
        metric,
        reservoirs,
        true,
        st.time,
        st.step,
        st.last_dt,
        st.initial_energy,
        st.controller_work,
        st.stage_defect,
        st.rk_defect,
        st.last_report,
        st.last_endpoint,
        st.rf_elapsed;
        rf_opening = st.rf_opening,
        material_history,
    )
    # Different exact sums can round to the same time. Only the accepted
    # sum and opening determine the remaining launch energy and last dose.
    st.rf_heating === nothing ||
        isequal((st.rf_elapsed, st.rf_opening), st._committed_rf_clock) ||
        throw(ArgumentError("annular RF clock differs from the accepted interval"))
    isequal((st.time, st.step, st.last_dt), st._accepted_clock) ||
        throw(ArgumentError("mapped hybrid clock changed since publication"))
    return metric, reservoirs
end

function _tah_ready(st, species)
    metric, reservoirs = _tah_live_phase(st, species)
    observed = _tah_rhs!(
        st.work.endpoint_rate,
        st,
        st._committed,
        st.last_dt,
        _tah_rf_instant_gain(st, st.time, st.rf_elapsed),
        metric;
        stored_E = st.fields.E,
    )
    _tah_refresh(st.fields, st.work.fields, st.refresh_rtol)
    _tah_endpoint_receipt(st.last_endpoint, observed, st.fields, st, metric)
    return observed, metric, reservoirs
end

function _tah_publish!(
    st,
    stage,
    fields,
    time,
    count,
    h,
    initial,
    controller,
    defect,
    rk,
    report,
    endpoint,
    rf_elapsed;
    rf_opening,
    rf_feedback = st.rf_feedback,
    pressure_bath = st.pressure_bath,
    ion_rf_phase = st.ion_rf_phase,
    provenance = false,
    material_history = nothing,
)
    committed_rf_clock = st.rf_heating === nothing ? nothing : (deepcopy(rf_elapsed), rf_opening)
    committed_rf_feedback = deepcopy(rf_feedback)
    committed_ion_rf_phase = deepcopy(ion_rf_phase)
    # All graph/range/source/boundary/ledger checks and allocations precede these stores.
    for (destination, prepared) in zip(st.owners, stage.species)
        foreach(copyto!, destination.x, prepared.x)
        foreach(copyto!, destination.v, prepared.v)
        if provenance
            copyto!(destination.weight, prepared.weight)
            copyto!(destination.id, prepared.id)
            copyto!(destination.tag, prepared.tag)
            destination.q, destination.m = prepared.q, prepared.m
        end
    end
    foreach(copyto!, st.beta, stage.beta)
    foreach(copyto!, _tah_field_arrays(st.fields), _tah_field_arrays(fields))
    old = st._committed
    st._committed = stage
    st.work.endpoint = old
    st.time, st.step, st.last_dt = time, count, h
    st._accepted_clock = (time, count, h)
    st.initial_energy, st.controller_work = initial, controller
    st.stage_defect, st.rk_defect = defect, rk
    st.rf_elapsed, st.rf_opening = rf_elapsed, rf_opening
    st._committed_rf_clock = committed_rf_clock
    st.rf_feedback = rf_feedback
    st._committed_rf_feedback = committed_rf_feedback
    st.pressure_bath = pressure_bath
    st.ion_rf_phase = ion_rf_phase
    st._committed_ion_rf_phase = committed_ion_rf_phase
    st.material === nothing || (st.material.history = material_history)
    st.last_report, st.last_endpoint = report, endpoint
    st.initialized = true
    return st
end

function init!(st::ToroidalAnnulusHybridPIC{T}, species::AbstractVector = st.owners) where {T}
    _tah_acquire(st)
    try
        _tah_storage(st, species)
        _tah_copy!(st.work.endpoint, species, st.beta, st.fields.pe)
        _tah_wrap!(st.work.endpoint)
        material_history = _tah_material_start!(st, st.work.endpoint)
        z = zero(_CompositeQ)
        rf_feedback = _tah_rf_initial_feedback(st.rf_heating)
        pressure_bath = _tah_initial_pressure_bath(st.pressure_reservoir)
        ion_rf_phase = _tah_ion_rf_initial(st.mesh, st.ion_rf_heating)
        metric = _tah_metric(st.mesh)
        endpoint = _tah_rhs!(
            st.work.endpoint_rate,
            st,
            st.work.endpoint,
            zero(T),
            _tah_rf_instant_gain(st, zero(T), z),
            metric,
            _tah_bath_energy(pressure_bath),
        )
        reservoirs = _tah_reservoirs(
            st,
            st.work.endpoint.species,
            st.work.endpoint.beta,
            st.work.endpoint.pe,
            metric,
        )
        initial = sum(reservoirs)
        _tah_phase(
            st,
            metric,
            reservoirs,
            true,
            zero(T),
            0,
            zero(T),
            initial,
            z,
            z,
            z,
            nothing,
            endpoint,
            z;
            rf_opening = zero(T),
            rf_feedback,
            pressure_bath,
            ion_rf_phase,
            material_history,
        )
        _tah_storage(st, species)
        return _tah_publish!(
            st,
            st.work.endpoint,
            st.work.fields,
            zero(T),
            0,
            zero(T),
            initial,
            z,
            z,
            z,
            nothing,
            endpoint,
            z;
            rf_opening = zero(T),
            rf_feedback,
            pressure_bath,
            ion_rf_phase,
            material_history,
        )
    finally
        _tah_release(st)
    end
end

"""
    raycon_annulus_timestep(st::ToroidalAnnulusHybridPIC, dt)

Limit a proposed step to the next power knot or finite launch exhaustion
of either annular heating source. Call again after each accepted step.
The result uses the simulation precision. Between adjacent clock values,
the first advancing step crosses the event and the work integral retains
the exact delivered dose. Material boundaries require two representable
half steps. The plasma and source clocks remain unchanged.
Choose `dt` to resolve the plasma dynamics and any smooth power ramps.
"""
function raycon_annulus_timestep(st::ToroidalAnnulusHybridPIC{T}, dt::Real) where {T}
    _tah_acquire(st)
    try
        _tah_live_phase(st, st.owners)
        proposal = _require_finite_real("annular dt", dt, T)
        proposal > zero(T) ||
            throw(ArgumentError("annular proposal must be positive in model precision"))
        _validated_step_clock(st.time, st.step, proposal)
        h = _tah_rf_step_bound(st.rf_heating, st.time, st.rf_elapsed, proposal)
        receiver = _tah_ion_rf_clock(st.ion_rf_phase)
        if receiver !== nothing
            h = _tah_rf_step_bound(st.ion_rf_heating, st.time, receiver.elapsed, h)
        end
        (st.material === nothing || _tah_even_ticks(h)) && return h
        # The two neighbours both split exactly. Stay before the event
        # if possible, otherwise cross it on the first admissible step.
        earlier = prevfloat(h)
        st.time + earlier > st.time && return earlier
        later = nextfloat(h)
        later <= proposal ||
            throw(ArgumentError("annular proposal cannot advance with two material half steps"))
        return later
    finally
        _tah_release(st)
    end
end

function step!(st::ToroidalAnnulusHybridPIC{T}, species::AbstractVector, dt::Real) where {T}
    _tah_acquire(st)
    try
        observed, metric, before = _tah_ready(st, species)
        species = st.owners
        h = _require_finite_real("annular dt", dt, T)
        h >= 0 && (iszero(dt) || !iszero(h)) || throw(
            ArgumentError(
                "annular dt must be nonnegative and nonzero inputs must survive conversion",
            ),
        )
        iszero(h) && return st
        time, count = _validated_step_clock(st.time, st.step, h)
        st.material === nothing ||
            return _tah_material_advance!(st, species, h, time, count, metric, before)
        w = st.work
        rf_opening = _tah_rf_next_opening(st, st.time)
        rf_elapsed = _tah_rf_next_elapsed(st, h)
        rf_gain, rf_feedback = _tah_rf_step_control(st, time, h, rf_elapsed, rf_opening)
        _tah_copy!(w.old, species, st.beta, st.fields.pe)
        bath_opening = _tah_bath_energy(st.pressure_bath)
        # The readiness check evaluated this very state with `last_dt`, the gain at
        # `st.time` and this bath energy. With the same interval and gain it is the
        # first stage, bit for bit.
        opening =
            isequal(h, st.last_dt) &&
            isequal(rf_gain, _tah_rf_instant_gain(st, st.time, st.rf_elapsed)) ? observed : nothing
        midpoint = _tah_rf_midpoint_heating(st, time, h, rf_gain)
        stages, bath_end = _tah_rk4_stages!(st, h, rf_gain, metric, bath_opening, opening, midpoint)
        pressure_bath = _tah_pressure_bath_close(bath_opening, bath_end)
        _tah_wrap!(w.endpoint)
        ion_rf_phase = _tah_ion_rf_step!(st, w.endpoint, time, h)
        endpoint = _tah_rhs!(
            w.endpoint_rate,
            st,
            w.endpoint,
            h,
            _tah_rf_instant_gain(st, time, rf_elapsed),
            metric,
            bath_end,
        )
        after = _tah_reservoirs(st, w.endpoint.species, w.endpoint.beta, w.endpoint.pe, metric)
        report = _tah_step_report(
            time,
            count,
            h,
            before,
            after,
            stages,
            endpoint,
            _tah_ion_rf_last_stored(ion_rf_phase),
        )
        controller = st.controller_work + report.controller_work
        defect, rk = st.stage_defect + report.stage_defect, st.rk_defect + report.rk_defect
        _tah_phase(
            st,
            metric,
            after,
            true,
            time,
            count,
            h,
            st.initial_energy,
            controller,
            defect,
            rk,
            report,
            endpoint,
            rf_elapsed;
            rf_opening,
            rf_feedback,
            pressure_bath,
            ion_rf_phase,
        )
        _tah_storage(st, species)
        return _tah_publish!(
            st,
            w.endpoint,
            w.fields,
            time,
            count,
            h,
            st.initial_energy,
            controller,
            defect,
            rk,
            report,
            endpoint,
            rf_elapsed;
            rf_opening,
            rf_feedback,
            pressure_bath,
            ion_rf_phase,
        )
    finally
        _tah_release(st)
    end
end
