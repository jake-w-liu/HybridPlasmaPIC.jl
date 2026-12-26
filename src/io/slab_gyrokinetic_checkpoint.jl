# Distinct physical-phase persistence; no ParticleSet/half-time surrogate.
const _SG_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :initialized,
    :populations,
    :rho_gc,
    :phi,
    :time,
    :step,
    :last_dt,
    :last_report,
)
const _SG_WEIGHT_CHECKPOINT_KEYS = (_SG_CHECKPOINT_KEYS..., :weight_history)
const _SG_EM_CHECKPOINT_KEYS = (_SG_CHECKPOINT_KEYS..., :electromagnetic)
const _SG_EM_STATE_KEYS = (:apar, :canonical, :ampere, :energy)
const _SG_PITCH_CHECKPOINT_KEYS =
    (_SG_CHECKPOINT_KEYS..., :pitch_runtime, :pitch_rng, :last_pitch_collision)
const _SG_PAIR_CHECKPOINT_KEYS =
    (_SG_CHECKPOINT_KEYS..., :pair_runtime, :pair_rng, :last_pair_collision)
const _SG_EM_PAIR_CHECKPOINT_KEYS = (_SG_PAIR_CHECKPOINT_KEYS..., :electromagnetic, :pair_opening)
const _SG_EM_PAIR_OPENING_KEYS = (:X, :mu, :rng)
const _SG_EM_PARALLEL_PAIR_OPENING_KEYS = (:canonical, :rng)
const _SG_POPULATION_KEYS = (:X, :vpar, :mu, :weight, :id, :tag, :q, :m)

function _sg_checkpoint_schema(st)
    if st.electromagnetic !== nothing && st.electromagnetic.free !== nothing
        return _sg_parallel_em_pairs(st.pair) ? 34 : 28
    end
    st.weight_bath === nothing || return 27
    st.mirror isa _SlabGyroSpatialMirror && return 26
    _sg_signed_adiabatic(st) && return 22
    st.flr === nothing || return 21
    _sg_custom_mirror(st.mirror) && return 20
    em = st.electromagnetic
    pair = st.pair
    if _sg_coupled_em_pairs(pair)
        !isempty(pair.channels) && return 33
        return pair.populations === nothing ? 31 : 32
    end
    if pair !== nothing && _sg_parallel_em_pairs(pair)
        return pair.weighted ? 30 : 17
    end
    if em !== nothing && em.zero_larmor
        return st.pair === nothing ? 15 : 16
    end
    if st.pair !== nothing
        st.pair.thermal && return 19
        if st.pair.populations !== nothing
            return st.mirror === nothing ? 12 : 14
        end
        if st.pair.weighted
            return st.mirror === nothing ? 11 : 13
        end
        return st.mirror === nothing ? 9 : 10
    end
    st.electromagnetic === nothing || return 8
    st.mirror isa _SlabGyroVectorMirror && return 7
    _sg_kinetic_electrons(st) && return 6
    st.pitch !== nothing && (st.mirror !== nothing || st.polarization !== nothing) && return 5
    st.polarization !== nothing && return 4
    st.mirror !== nothing && return 3
    return st.pitch === nothing ? 1 : 2
end

function _sg_weight_configuration(row::_SlabGyroWeightRow)
    return (
        rate = row.rate,
        temperature = row.temperature,
        drift = row.drift,
        quantum = row.quantum,
        total_quanta = row.quanta,
        phase_volumes = copy(row.volume),
        ids = copy(row.ids),
    )
end
_sg_weight_configuration(::Nothing) = nothing

# The tag describes the draw that produced the saved boundary. A legacy
# witness must still replay after a restore followed immediately by a save.
# The next accepted step always uses the refined law.
const _SG_PAIR_SINGLE = :xoshiro_single_v1
const _SG_PAIR_REFINED = :xoshiro_refined_v1
_sg_legacy_pair_draw(s) =
    get(s.configuration, :pair_draw_policy, _SG_PAIR_SINGLE) === _SG_PAIR_SINGLE

function _sg_configuration(
    st;
    pair_draw_policy = st._accepted.legacy_pair_draw ? _SG_PAIR_SINGLE : _SG_PAIR_REFINED,
    tag_proposal = true,
)
    baseline = (
        dimension = 3,
        precision = eltype(st.phi),
        n = st.g.n,
        L = st.g.L,
        dx = st.g.dx,
        B0 = st.B0,
        Te = st.Te,
        e = st.e,
        chi = st.chi,
        alpha = st.alpha,
        ne0_display = st.ne0_display,
        counts = Tuple(st._counts),
        charges_masses = Tuple(st._qm),
        nring = st.nring,
        phases = copy(st._phases),
        shape = :tsc,
        background_policy = :exact_inventory,
        coefficient_policy = :rounded_equilibrium_susceptibilities,
        electron_policy = :linear_modified_adiabatic_yz_average,
        polarization_policy = :equilibrium_long_wavelength_full_k_perpendicular,
        normalization = :coherent_si_form_Te_energy,
        integrator_policy = :collective_rk4_four_stages_endpoint_refresh,
        field_rtol = st.field_rtol,
        field_atol = st.field_atol,
        field_norm = :normalized_modal_component_max,
        fixed_invariants = :particle_counts_charge_mass_mu_fullf_weight,
    )
    if st.pair !== nothing && pair_draw_policy !== nothing
        baseline = merge(baseline, (; pair_draw_policy))
    end
    if st.weight_bath !== nothing
        baseline = merge(
            baseline,
            (
                fixed_invariants = :particle_counts_charge_mass_mu_species_number,
                integrator_policy = :collective_rk4_then_full_f_weight_relaxation,
                weight_policy = :normalized_maxwellian_quadrature_exact_prefix_quantum_v1,
                weight_bath = map(_sg_weight_configuration, st.weight_bath.rows),
            ),
        )
    end
    if st.mirror isa _SlabGyroSpatialMirror
        baseline = merge(
            baseline,
            (
                magnetic_geometry = :periodic_full_vector_transverse_shear,
                mirror_amplitude = st.mirror.amplitude,
                mirror_y_amplitude = st.mirror.y_amplitude,
                mirror_x_shear = deepcopy(st.mirror.shear),
                characteristic_policy = :full_vector_guiding_center_positive_parallel_Bstar_v1,
                ring_policy = :local_B_two_axis_perpendicular_frame_xz_center_derivatives,
            ),
        )
    elseif st.mirror isa _SlabGyroVectorMirror
        baseline = merge(
            baseline,
            (
                magnetic_geometry = :periodic_full_vector_quadrature_tilt,
                mirror_amplitude = st.mirror.amplitude,
                mirror_y_amplitude = st.mirror.y_amplitude,
                characteristic_policy = :full_vector_guiding_center_positive_parallel_Bstar_v1,
                ring_policy = :local_B_two_axis_perpendicular_frame_center_derivative,
                polarization_policy = :homogeneous_reference_full_k_perpendicular,
            ),
        )
    elseif st.mirror !== nothing
        baseline = merge(
            baseline,
            (
                magnetic_geometry = :periodic_planar_sine_tilt,
                mirror_amplitude = st.mirror.amplitude,
                characteristic_policy = :planar_guiding_center_Bstar,
                ring_policy = :local_B_smooth_perpendicular_frame_center_derivative,
                polarization_policy = :homogeneous_reference_full_k_perpendicular,
            ),
        )
    end
    if _sg_custom_mirror(st.mirror)
        baseline = merge(baseline, _sg_mirror_harmonic_configuration(st.mirror))
    end
    if st.polarization !== nothing
        baseline = merge(
            baseline,
            (
                polarization_policy = :local_perpendicular_paired_periodic_differences,
                coefficient_policy = :stored_reference_chi_times_original_inverse_B_squared,
                field_solver = :normalized_cold_CG_augmented_mean,
                field_norm = :exact_original_mean_absolute_bound_of_normalized_modes,
            ),
        )
    end
    if _sg_kinetic_electrons(st)
        vacuum_operator =
            st.polarization === nothing ? :full_k_vacuum_laplacian :
            :paired_periodic_vacuum_differences
        baseline = merge(
            baseline,
            (
                background_policy = :exact_neutral_signed_inventory,
                coefficient_policy = :reference_mass_polarization_and_vacuum_permittivity,
                electron_policy = :kinetic_full_f_ring_tsc,
                normalization = :coherent_si_form_permittivity,
                permittivity = st.permittivity,
                vacuum_operator = vacuum_operator,
            ),
        )
    end
    if _sg_signed_adiabatic(st)
        baseline = merge(
            baseline,
            (
                background_policy = :exact_positive_net_signed_inventory,
                deposition_policy = :signed_original_tsc_factors_single_nodal_rounding,
            ),
        )
    end
    if st.flr !== nothing
        baseline = merge(
            baseline,
            (
                coefficient_policy = :maxwellian_bessel_complement_float64_reference_v1,
                polarization_policy = :maxwellian_flr_full_k_perpendicular,
                polarization_temperatures = st.flr.temperatures,
            ),
        )
    end
    em = st.electromagnetic
    if em !== nothing
        configuration = merge(
            baseline,
            (
                permeability = em.permeability,
                ampere_atol = em.atol,
                shape = :exact_polynomial_ring_tsc,
                normalization = :coherent_si_form_permittivity_permeability,
                integrator_policy = :canonical_parallel_rk4_apar_endpoint_refresh,
                magnetic_policy = :perpendicular_paired_edges_zero_plane_mean,
                current_policy = :projected_ring_adjoint_kinetic_current,
            ),
        )
        em.free === nothing ||
            (configuration = merge(configuration, (free_energy = _sg_free_configuration(em.free),)))
        pair = st.pair
        if _sg_coupled_em_pairs(pair)
            if !isempty(pair.channels)
                return merge(
                    configuration,
                    (
                        integrator_policy = :canonical_rk4_coupled_ring_parallel_endpoint_exchange,
                        pair_policy = :reciprocal_projected_ampere_disjoint_channels_v1,
                        pair_weighting = pair.weighted ? :weighted : :equal,
                        pair_collision_rate = pair.rate,
                        pair_rng_type = Random.Xoshiro,
                        pair_channels = pair.channels,
                    ),
                )
            end
            if pair.populations !== nothing
                return merge(
                    configuration,
                    (
                        integrator_policy = :canonical_rk4_coupled_ring_parallel_endpoint_exchange,
                        pair_policy = :reciprocal_projected_ampere_interspecies_exchange_v1,
                        pair_weighting = :weighted,
                        pair_collision_rate = pair.rate,
                        pair_rng_type = Random.Xoshiro,
                        pair_populations = pair.populations,
                    ),
                )
            end
            return merge(
                configuration,
                (
                    integrator_policy = :canonical_rk4_coupled_ring_parallel_endpoint_exchange,
                    pair_policy = :reciprocal_projected_ampere_parallel_exchange_v1,
                    pair_weighting = pair.weighted ? :weighted : :equal,
                    pair_collision_rate = pair.rate,
                    pair_rng_type = Random.Xoshiro,
                ),
            )
        end
        if pair !== nothing && _sg_parallel_em_pairs(pair)
            return merge(
                configuration,
                (
                    integrator_policy = :canonical_rk4_fixed_ring_parallel_endpoint_exchange,
                    pair_policy = pair.weighted ?
                                  :weighted_finite_larmor_exact_ring_parallel_exchange :
                                  :equal_weight_finite_larmor_exact_ring_parallel_exchange,
                    pair_collision_rate = pair.rate,
                    pair_rng_type = Random.Xoshiro,
                ),
            )
        end
        em.zero_larmor || return configuration
        configuration = merge(configuration, (electromagnetic_gyroaverage = :zero_larmor,))
        pair === nothing && return configuration
        return merge(
            configuration,
            (
                integrator_policy = :perpendicular_pair_half_canonical_rk4_pair_half,
                pair_policy = :zero_larmor_fixed_canonical_perpendicular_exchange,
                pair_collision_rate = pair.rate,
                pair_rng_type = Random.Xoshiro,
                pair_weighting = pair.populations !== nothing || pair.weighted ? :weighted : :equal,
                pair_populations = pair.populations,
            ),
        )
    end
    if st.pair !== nothing
        populations = st.pair.populations
        thermal = st.pair.thermal
        pair_policy = if thermal && st.mirror isa _SlabGyroVectorMirror
            :cell_local_full_vector_mirror_parallel_Bstar_jacobian_microcanonical_relative_parallel
        elseif thermal
            :cell_local_planar_mirror_local_B_microcanonical_relative_parallel
        elseif populations !== nothing && st.mirror !== nothing
            :cell_local_two_population_weighted_fixed_parallel_perpendicular_exchange
        elseif populations !== nothing
            :cell_local_two_population_weighted_microcanonical_relative_parallel
        elseif st.pair.weighted && st.mirror !== nothing
            :cell_local_same_population_weighted_fixed_parallel_perpendicular_exchange
        elseif st.pair.weighted
            :cell_local_same_population_weighted_microcanonical_relative_parallel
        elseif st.mirror === nothing
            :cell_local_same_population_microcanonical_relative_parallel
        else
            :cell_local_same_population_fixed_parallel_perpendicular_exchange
        end
        configuration = merge(
            baseline,
            (
                fixed_invariants = :particle_counts_charge_mass_fullf_weight,
                integrator_policy = :pair_half_full_collective_rk4_pair_half_endpoint_refresh,
                pair_policy = pair_policy,
                pair_collision_rate = st.pair.rate,
                pair_rng_type = Random.Xoshiro,
            ),
        )
        if thermal
            # Interspecies thermal pairs always use each marker's own weight.
            weighting = populations !== nothing || st.pair.weighted ? :weighted : :equal
            configuration = merge(configuration, (pair_weighting = weighting,))
            if tag_proposal && st.mirror isa _SlabGyroVectorMirror
                configuration = merge(configuration, (next_pair_proposal = :bounded_shell_v1,))
            end
        end
        populations === nothing && return configuration
        return merge(configuration, (pair_populations = populations,))
    end
    st.pitch === nothing && return baseline
    pitch_policy =
        st.mirror === nothing ? :fixed_X_lorentz_test_particle_two_moments :
        :fixed_X_local_B_lorentz_test_particle_two_moments
    return merge(
        baseline,
        (
            fixed_invariants = :particle_counts_charge_mass_fullf_weight,
            integrator_policy = :pitch_half_full_collective_rk4_pitch_half_endpoint_refresh,
            pitch_policy = pitch_policy,
            pitch_collision_rate = st.pitch.rate,
            pitch_rng_type = Random.Xoshiro,
        ),
    )
end
# A saved state has a type of its own for each set of options. Without @nospecialize, each of
# these types would compile the checks and the restart again.
function _sg_checkpoint_keys(@nospecialize(s), @nospecialize(expected))
    s isa NamedTuple && keys(s) == expected ||
        throw(ArgumentError("gyrokinetic checkpoint fields/schema do not match"))
    return nothing
end
function _sg_checkpoint_weights(st, weights::Vector, k)
    bath = st.weight_bath
    row = bath === nothing ? nothing : bath.rows[k]
    if row === nothing
        isequal(weights, st._weight[k]) ||
            throw(ArgumentError("gyrokinetic checkpoint fixed marker weights differ"))
    else
        length(weights) == st._counts[k] && all(isfinite, weights) ||
            throw(ArgumentError("gyrokinetic checkpoint weight row is invalid"))
        unit = _exact_rational(row.quantum)
        remaining = row.quanta
        for w in weights
            quanta = _sg_weight_quanta(w, unit)
            quanta <= remaining ||
                throw(ArgumentError("gyrokinetic checkpoint exceeds its exact species number"))
            remaining -= quanta
        end
        iszero(remaining) ||
            throw(ArgumentError("gyrokinetic checkpoint exact species number differs"))
    end
    return nothing
end

function _sg_checkpoint_population(s, st::SlabGyrokineticPIC{T}, k) where {T}
    _sg_checkpoint_keys(s, _SG_POPULATION_KEYS)
    s.X isa NTuple{3,Vector{T}} &&
        s.vpar isa Vector{T} &&
        s.mu isa Vector{T} &&
        s.weight isa Vector{T} &&
        s.id isa Vector{UInt64} &&
        s.tag isa Vector{UInt32} &&
        s.q isa T &&
        s.m isa T ||
        throw(ArgumentError("gyrokinetic checkpoint population storage/precision differs"))
    p = GyrocentreSet{T}(s.X, s.vpar, s.mu, s.weight, s.id, s.tag, s.q, s.m)
    _sg_population(p)
    nparticles(p) == st._counts[k] &&
        isequal((p.q, p.m), st._qm[k]) &&
        (
            (_sg_collision(st) !== nothing && !_sg_parallel_em_pairs(st.pair)) ||
            isequal(p.mu, st._mu[k])
        ) || throw(ArgumentError("gyrokinetic checkpoint fixed population inventory/mu differs"))
    _sg_checkpoint_weights(st, p.weight, k)
    if st.weight_bath !== nothing && st.weight_bath.rows[k] !== nothing
        isequal(p.id, st.weight_bath.rows[k].ids) || throw(
            ArgumentError("gyrokinetic checkpoint marker IDs differ from its bath quadrature"),
        )
    end
    for d = 1:3, x in p.X[d]
        0 <= x < st.g.L[d] || throw(
            ArgumentError(
                "gyrokinetic saved coordinates must be published periodic representatives",
            ),
        )
    end
    return p
end
function _sg_checkpoint_report(report::SlabGyrokineticFieldReport{T}) where {T}
    values = (
        report.residual,
        report.tolerance,
        report.source_norm,
        report.gauge,
        report.gauge_tolerance,
        report.ion_dc_mean,
        report.ion_dc_imaginary,
        report.ion_dc_inventory_defect,
        report.charge_defect,
        report.electron_response_amplitude,
    )
    any(isnan, values) && throw(ArgumentError("gyrokinetic checkpoint receipt contains NaN"))
    all(
        >=(zero(T)),
        (
            report.residual,
            report.tolerance,
            report.source_norm,
            report.gauge,
            report.gauge_tolerance,
            report.electron_response_amplitude,
        ),
    ) || throw(ArgumentError("gyrokinetic checkpoint receipt norm is negative"))
    report.range_resolved === all(isfinite, values) || throw(
        ArgumentError(
            "gyrokinetic checkpoint receipt range flag disagrees with its displayed scalars",
        ),
    )
    # Rounding the two sides of a successful gate to the same precision
    # can produce equality but cannot reverse the inequality.
    report.residual <= report.tolerance && report.gauge <= report.gauge_tolerance ||
        throw(ArgumentError("gyrokinetic checkpoint receipt exceeds its field or gauge tolerance"))
    return nothing
end
# The generic graph validator registers payload arrays as owned. Configuration
# itself must remain the independent graph being checked, so register only the
# physical payload (plus the complete destination/scratch/FFT graph it visits).
function _sg_checkpoint_configuration(@nospecialize(s), st)
    physical =
        (populations = s.populations, rho_gc = s.rho_gc, phi = s.phi, last_report = s.last_report)
    if st.electromagnetic !== nothing
        physical = merge(physical, (electromagnetic = s.electromagnetic,))
    end
    if haskey(s, :pair_opening)
        physical = merge(physical, (pair_opening = s.pair_opening,))
    end
    if haskey(s, :weight_history)
        physical = merge(physical, (weight_history = s.weight_history,))
    end
    if haskey(s, :free_energy)
        physical = merge(physical, (free_energy = s.free_energy,))
    end
    return _validate_checkpoint_configuration(physical, st, s.configuration)
end
_sg_checkpoint_collision_data(@nospecialize(s), ::_SlabPitchDiffusion) =
    (s.pitch_runtime, s.pitch_rng, s.last_pitch_collision)

_sg_checkpoint_collision_data(@nospecialize(s), ::_SlabPairRelaxation) =
    (s.pair_runtime, s.pair_rng, s.last_pair_collision)

function _sg_checkpoint_collision_receipt(st, ::_SlabPitchDiffusion, receipt, step)
    receipt isa _SlabPitchReport ||
        throw(ArgumentError("gyrokinetic checkpoint requires its pitch collision receipt"))
    all(n -> 0 <= n <= sum(st._counts), receipt.scattered) &&
        (step != 0 || all(iszero, receipt.scattered)) ||
        throw(ArgumentError("gyrokinetic checkpoint pitch collision counts are invalid"))
    ledger = (receipt.kinetic_rounding, receipt.field_energy_change, receipt.parallel_impulse)
    all(q -> denominator(q) > 0, ledger) &&
        (!all(iszero, receipt.scattered) || all(iszero, ledger)) ||
        throw(ArgumentError("gyrokinetic checkpoint pitch collision receipt is invalid"))
    return nothing
end

function _sg_checkpoint_collision_receipt(
    st,
    collision::_SlabPairRelaxation{T,R},
    receipt,
    step,
) where {T,R}
    receipt isa R ||
        throw(ArgumentError("gyrokinetic checkpoint requires its pair collision receipt"))
    if receipt isa _SlabCoupledRingChannelReport
        return _sg_checkpoint_ring_channel_report(st, collision, receipt, step)
    end
    populations = collision.populations
    bound = if populations === nothing
        sum(weights -> count(!iszero, weights) ÷ 2, st._weight)
    else
        a, b = populations
        min(count(!iszero, st._weight[a]), count(!iszero, st._weight[b]))
    end
    all(n -> 0 <= n <= bound, receipt.relaxed_pairs) &&
        (step != 0 || all(iszero, receipt.relaxed_pairs)) ||
        throw(ArgumentError("gyrokinetic checkpoint pair collision counts are invalid"))
    if receipt isa _SlabCoupledRingParallelPairReport
        kinetic, magnetic = receipt.kinetic_energy_change, receipt.field_energy_change
        ledger = (
            kinetic,
            magnetic,
            receipt.mechanical_parallel_impulse,
            receipt.energy_work_bound,
            receipt.canonical_momentum_rounding,
        )
        accepted = last(receipt.relaxed_pairs)
        iszero(first(receipt.relaxed_pairs)) &&
            accepted <= receipt.sampled_pairs <= bound &&
            receipt.rejected_pairs == receipt.sampled_pairs - accepted &&
            (step != 0 || iszero(receipt.sampled_pairs)) &&
            all(q -> denominator(q) > 0, ledger) &&
            (accepted > 0 || all(iszero, ledger)) &&
            abs(kinetic + magnetic) <= receipt.energy_work_bound ||
            throw(ArgumentError("coupled-ring pair checkpoint counts or work bounds differ"))
        return nothing
    end
    ledger = (receipt.kinetic_rounding, receipt.field_energy_change, receipt.parallel_rounding)
    if _sg_parallel_em_pairs(collision)
        iszero(first(receipt.relaxed_pairs)) &&
            iszero(receipt.field_energy_change) &&
            (collision.weighted || iszero(receipt.parallel_rounding)) || throw(
            ArgumentError("fixed-ring parallel pair checkpoint has nonzero field work or impulse"),
        )
        if receipt isa _SlabWeightedParallelPairReport
            accepted = last(receipt.relaxed_pairs)
            accepted <= receipt.sampled_pairs <= bound &&
                0 <= receipt.representation_rejected_pairs <= receipt.sampled_pairs - accepted &&
                (step != 0 || iszero(receipt.sampled_pairs)) ||
                throw(ArgumentError("weighted fixed-ring pair checkpoint counts differ"))
        else
            iszero(receipt.kinetic_rounding) || throw(
                ArgumentError("equal-weight fixed-ring pair checkpoint has nonzero source work"),
            )
        end
    elseif collision.opening !== nothing
        iszero(receipt.field_energy_change) ||
            throw(ArgumentError("zero-Larmor pair checkpoint cannot contain source field work"))
    end
    if receipt isa _SlabMirrorPairReport
        iszero(receipt.parallel_rounding) && receipt.perpendicular_energy_transfer >= 0 ||
            throw(ArgumentError("gyrokinetic checkpoint mirror pair transfer is invalid"))
        ledger = (ledger..., receipt.perpendicular_energy_transfer)
    end
    all(q -> denominator(q) > 0, ledger) &&
        (!all(iszero, receipt.relaxed_pairs) || all(iszero, ledger)) ||
        throw(ArgumentError("gyrokinetic checkpoint pair collision receipt is invalid"))
    return nothing
end

function _sg_checkpoint_ring_channel_work(work, bound, step)
    kinetic, magnetic = work.kinetic_energy_change, work.field_energy_change
    ledger = (
        kinetic,
        magnetic,
        work.mechanical_parallel_impulse,
        work.energy_work_bound,
        work.canonical_momentum_rounding,
    )
    0 <= work.accepted <= work.sampled <= bound &&
        work.rejected == work.sampled - work.accepted &&
        (step != 0 || iszero(work.sampled)) &&
        all(q -> denominator(q) > 0, ledger) &&
        (work.accepted > 0 || all(iszero, ledger)) &&
        abs(kinetic + magnetic) <= work.energy_work_bound ||
        throw(ArgumentError("gyrokinetic ring channel checkpoint counts or work differ"))
    return nothing
end

function _sg_checkpoint_ring_channel_report(st, collision, receipt, step)
    channels, cross = collision.channels, receipt.cross_population
    map(r -> r.populations, cross) == map(c -> c.populations, channels) ||
        throw(ArgumentError("gyrokinetic ring channel checkpoint order or populations differ"))
    positive = map(w -> count(!iszero, w), st._weight)
    same_bound = 0
    if _stored_positive(collision.rate)
        for k in eachindex(positive)
            _sg_ring_listed(channels, k) && continue
            same_bound = Base.checked_add(same_bound, positive[k] ÷ 2)
        end
    end
    _sg_checkpoint_ring_channel_work(receipt.same_population, same_bound, step)
    for record in cross
        a, b = record.populations
        _sg_checkpoint_ring_channel_work(record.work, min(positive[a], positive[b]), step)
    end
    expected =
        _sg_ring_channel_report(channels, (receipt.same_population, map(r -> r.work, cross)...))
    isequal(receipt.total, expected.total) ||
        throw(ArgumentError("gyrokinetic ring channel checkpoint totals do not reconcile"))
    return nothing
end

function _sg_checkpoint_ring_inputs!(
    st::SlabGyrokineticPIC{T},
    @nospecialize(s),
    populations,
) where {T}
    collision = _sg_collision(st)
    collision === nothing && return (st._radius, st._mu)
    runtime, rng, receipt = _sg_checkpoint_collision_data(s, collision)
    isequal(runtime, _collisional_runtime()) || throw(
        ArgumentError(
            "gyrokinetic collision checkpoint requires its original Julia runtime and platform",
        ),
    )
    rng isa Random.Xoshiro && rng !== collision.rng && rng !== collision.trial_rng ||
        throw(ArgumentError("gyrokinetic checkpoint requires a detached Xoshiro stream"))
    _validate_collisional_rng(rng)
    _sg_checkpoint_collision_receipt(st, collision, receipt, s.step)
    _sg_parallel_em_pairs(st.pair) && return (st._radius, st._mu)
    for (k, pop) in enumerate(populations)
        copyto!(collision.mu[k], pop.mu)
        for i in eachindex(pop.mu)
            collision.radius[k][i] = _sg_radius(T, pop.q, pop.m, st.B0, pop.mu[i])
        end
    end
    return collision.radius, collision.mu
end

function _sg_em_checkpoint_arrays(st, saved)
    _sg_checkpoint_keys(saved, _SG_EM_STATE_KEYS)
    T = eltype(st.phi)
    saved.apar isa Array{T,3} &&
        size(saved.apar) == st.g.n &&
        all(isfinite, saved.apar) &&
        saved.canonical isa Vector{Vector{T}} &&
        length(saved.canonical) == length(st._counts) &&
        all(
            k -> length(saved.canonical[k]) == st._counts[k] && all(isfinite, saved.canonical[k]),
            eachindex(st._counts),
        ) &&
        saved.ampere isa _SlabEMReport &&
        saved.energy isa _SlabEMEnergy ||
        throw(ArgumentError("gyrokinetic checkpoint electromagnetic storage or receipt differs"))
    return (saved.apar, saved.canonical, saved.canonical...)
end

function _sg_em_checkpoint_replay!(st, @nospecialize(s), populations)
    saved = s.electromagnetic
    receipt = _sg_em_replay!(st, populations, saved.apar, saved.canonical; redeposit = false)
    isequal(receipt, saved.ampere) ||
        throw(ArgumentError("gyrokinetic checkpoint current receipt differs"))
    total = _sg_em_endpoint_energy(st, receipt, map(p -> p.mu, populations))
    energy = saved.energy
    energy.after == total &&
        all(x -> isfinite(x) && x >= 0, energy) &&
        (s.step != 0 || energy.initial == energy.before == total) &&
        (s.step != 1 || energy.before == energy.initial) ||
        throw(ArgumentError("gyrokinetic checkpoint electromagnetic energy phase differs"))
    return nothing
end

function _sg_em_pair_checkpoint_arrays(st::SlabGyrokineticPIC{T}, pair, @nospecialize(s)) where {T}
    saved = s.pair_opening
    if iszero(s.step)
        saved === nothing ||
            throw(ArgumentError("initial electromagnetic pair state has opening operands"))
        return ()
    end
    opening = pair.opening
    if opening isa _SlabEMParallelPairInputs
        _sg_checkpoint_keys(saved, _SG_EM_PARALLEL_PAIR_OPENING_KEYS)
        saved.canonical isa Vector{Vector{T}} &&
            length(saved.canonical) == length(st._counts) &&
            all(
                k ->
                    length(saved.canonical[k]) == st._counts[k] &&
                        all(isfinite, saved.canonical[k]),
                eachindex(st._counts),
            ) &&
            saved.rng isa Random.Xoshiro ||
            throw(ArgumentError("parallel ring pair checkpoint lacks its canonical source rows"))
        _validate_collisional_rng_pair(saved.rng, opening.rng, "fixed-ring pair restart")
        _validate_collisional_rng_pair(saved.rng, pair.rng, "fixed-ring pair restart")
        _validate_collisional_rng_pair(saved.rng, pair.trial_rng, "fixed-ring pair restart")
        return Any[saved.canonical, saved.canonical...]
    end
    _sg_checkpoint_keys(saved, _SG_EM_PAIR_OPENING_KEYS)
    saved.X isa Vector{NTuple{3,Vector{T}}} &&
        saved.mu isa Vector{Vector{T}} &&
        length(saved.X) == length(saved.mu) == length(st._counts) &&
        saved.rng isa Random.Xoshiro || throw(
        ArgumentError("electromagnetic pair opening requires typed coordinates, moments and RNG"),
    )
    opening isa _SlabEMPairInputs ||
        throw(ArgumentError("missing electromagnetic pair opening storage"))
    _validate_collisional_rng_pair(saved.rng, opening.rng, "electromagnetic pair restart")
    _validate_collisional_rng_pair(saved.rng, pair.rng, "electromagnetic pair restart")
    _validate_collisional_rng_pair(saved.rng, pair.trial_rng, "electromagnetic pair restart")
    for k in eachindex(st._counts)
        count = st._counts[k]
        length(saved.mu[k]) == count &&
            all(a -> length(a) == count, saved.X[k]) &&
            all(mu -> isfinite(mu) && mu >= 0, saved.mu[k]) ||
            throw(ArgumentError("electromagnetic pair opening moments or marker counts differ"))
        for d = 1:3
            all(x -> isfinite(x) && 0 <= x < st.g.L[d], saved.X[k][d]) || throw(
                ArgumentError(
                    "electromagnetic pair opening position is outside the periodic chart",
                ),
            )
        end
    end
    return _sg_em_pair_source_arrays(saved)
end

function _sg_em_parallel_pair_replay!(
    st::SlabGyrokineticPIC{T},
    pair::_SlabPairRelaxation{T},
    @nospecialize(s),
    populations;
    initial = nothing,
) where {T}
    iszero(s.step) && return nothing
    opening = s.pair_opening
    _validate_collisional_rng_pair(opening.rng, s.pair_rng, "parallel ring pair endpoints")
    copy!(pair.trial_rng, opening.rng)
    stage = st.work.old
    _sg_copy!(stage, populations)
    for k in eachindex(stage)
        copyto!(stage[k].vpar, opening.canonical[k])
    end
    em = st.electromagnetic::_SlabGyroEM{T}
    legacy = _sg_legacy_pair_draw(s)
    expected = if _sg_coupled_em_pairs(pair)
        receipt = _sg_em_coupled_ring_step!(st, stage, pair, s.last_dt::T; initial, legacy)
        isequal(em.trial_apar, s.electromagnetic.apar) ||
            throw(ArgumentError("coupled-ring pair checkpoint endpoint potential differs"))
        receipt
    else
        probability = _sg_collision_law(T, pair, s.last_dt::T)
        pair.weighted && initial === nothing && _sg_em_parallel_pair_opening!(em, st, stage)
        if pair.weighted || initial !== nothing
            isequal(em.trial_apar, s.electromagnetic.apar) || throw(
                ArgumentError("fixed-ring pair checkpoint pre-exchange potential differs"),
            )
        end
        _sg_parallel_ring_pairs!(em, st.owners, st._mu, stage, pair, probability, legacy)
    end
    receipt = s.last_pair_collision
    all(k -> isequal(stage[k].vpar, s.electromagnetic.canonical[k]), eachindex(stage)) &&
        all(
            k -> isequal(getfield(expected, k), getfield(receipt, k)),
            fieldnames(typeof(expected)),
        ) &&
        all(
            k -> isequal(getfield(pair.trial_rng, k), getfield(s.pair_rng, k)),
            fieldnames(Random.Xoshiro),
        ) ||
        throw(ArgumentError("parallel ring pair canonical endpoints or RNG differ from replay"))
    return nothing
end

function _sg_em_pair_replay!(
    st::SlabGyrokineticPIC{T},
    pair::_SlabPairRelaxation{T},
    @nospecialize(s),
    populations,
) where {T}
    iszero(s.step) && return nothing
    opening = s.pair_opening
    _validate_collisional_rng_pair(opening.rng, s.pair_rng, "electromagnetic pair endpoints")
    copy!(pair.trial_rng, opening.rng)
    stage = st.work.old
    _sg_copy!(stage, populations)
    for k in eachindex(stage)
        foreach(copyto!, stage[k].X, opening.X[k])
        copyto!(pair.mu[k], opening.mu[k])
        p = populations[k]
        for i in eachindex(p.mu)
            pair.radius[k][i] = _sg_radius(T, p.q, p.m, st.B0, pair.mu[k][i])
        end
    end
    probability = _sg_collision_law(T, pair, s.last_dt)
    legacy = _sg_legacy_pair_draw(s)
    first = _sg_stage_collision!(st, stage, pair, probability, legacy)
    opening_moments = st.electromagnetic.free === nothing ? nothing : map(copy, pair.mu)
    # The zero-Larmor mover leaves the opening collision's represented moments
    # unchanged. Only its accepted ending positions enter the closing pair draw.
    _sg_copy!(stage, populations)
    second = _sg_stage_collision!(st, stage, pair, probability, legacy)
    expected = _sg_collision_receipt(pair, first, second, zero(_SlabPitchQ))
    receipt = s.last_pair_collision
    all(k -> isequal(pair.mu[k], populations[k].mu), eachindex(populations)) &&
        all(
            k -> isequal(getfield(expected, k), getfield(receipt, k)),
            fieldnames(typeof(expected)),
        ) &&
        all(
            k -> isequal(getfield(pair.trial_rng, k), getfield(s.pair_rng, k)),
            fieldnames(Random.Xoshiro),
        ) || throw(
        ArgumentError("electromagnetic pair endpoint moments, work or RNG differ from replay"),
    )
    return opening_moments === nothing ? nothing :
           (moments = opening_moments, work = (first.energy, second.energy))
end

function _sg_weight_checkpoint_arrays(st::SlabGyrokineticPIC{T}, history, step) where {T}
    _sg_checkpoint_keys(history, (:opening, :prior, :last, :total))
    for transfer in (history.prior, history.last, history.total)
        transfer isa _SlabGyroWeightTransfer && all(q -> denominator(q) > 0, transfer) ||
            throw(ArgumentError("gyrokinetic checkpoint weight bath transfer is invalid"))
    end
    isequal(_sg_add_weight_transfer(history.prior, history.last), history.total) ||
        throw(ArgumentError("gyrokinetic checkpoint weight bath transfer does not reconcile"))
    zero_transfer = _sg_zero_weight_transfer()
    if iszero(step)
        history.opening === nothing &&
            isequal(history.prior, zero_transfer) &&
            isequal(history.last, zero_transfer) ||
            throw(ArgumentError("gyrokinetic initial weight bath cannot contain completed work"))
        return ()
    end
    step == 1 &&
        !isequal(history.prior, zero_transfer) &&
        throw(ArgumentError("gyrokinetic first weight bath step cannot contain prior work"))
    opening = history.opening
    _sg_checkpoint_keys(opening, (:weights, :phi))
    opening.weights isa Vector{Vector{T}} &&
        length(opening.weights) == length(st.owners) &&
        opening.phi isa Array{T,3} &&
        size(opening.phi) == st.g.n &&
        all(isfinite, opening.phi) ||
        throw(ArgumentError("gyrokinetic checkpoint weight bath opening layout differs"))
    for (k, weights) in enumerate(opening.weights)
        _sg_checkpoint_weights(st, weights, k)
    end
    return (opening.weights, opening.weights..., opening.phi)
end

function _sg_checkpoint_admission(@nospecialize(s), st::SlabGyrokineticPIC{T}) where {T}
    _sg_bind(st, st.owners; values = false)
    active = st.pitch !== nothing
    em = st.electromagnetic
    pair = st.pair
    keys = if st.weight_bath !== nothing
        _SG_WEIGHT_CHECKPOINT_KEYS
    elseif pair !== nothing
        pair.opening === nothing ? _SG_PAIR_CHECKPOINT_KEYS : _SG_EM_PAIR_CHECKPOINT_KEYS
    elseif em !== nothing
        _SG_EM_CHECKPOINT_KEYS
    else
        active ? _SG_PITCH_CHECKPOINT_KEYS : _SG_CHECKPOINT_KEYS
    end
    if em !== nothing && em.free !== nothing
        keys = (keys..., :free_energy)
    end
    _sg_checkpoint_keys(s, keys)
    s.integrator === :slab_gyrokinetic_fullf &&
        s.schema === _sg_checkpoint_schema(st) &&
        s.phase === :synchronous_integer &&
        s.initialized === true ||
        throw(ArgumentError("unsupported gyrokinetic checkpoint family/schema/phase"))
    # Earlier configurations omit the tag. A tagged record must name a
    # known law and match the complete, independently constructed policy.
    pair_draw_policy = _SG_PAIR_REFINED
    if pair !== nothing && s.configuration isa NamedTuple
        if !haskey(s.configuration, :pair_draw_policy)
            pair_draw_policy = nothing
        elseif s.configuration.pair_draw_policy === _SG_PAIR_SINGLE && s.step isa Int && s.step > 0
            pair_draw_policy = _SG_PAIR_SINGLE
        end
    end
    # Electrostatic mirror pairs store a completed boundary. Earlier files
    # can resume from it with the bounded proposal on the next interval.
    tag_proposal = !(s.configuration isa NamedTuple) || haskey(s.configuration, :next_pair_proposal)
    configuration = _sg_configuration(st; pair_draw_policy, tag_proposal)
    typeof(s.configuration) === typeof(configuration) && isequal(s.configuration, configuration) ||
        throw(ArgumentError("gyrokinetic checkpoint fixed physics/quadrature/field policy differs"))
    s.time isa T &&
        s.step isa Int &&
        s.last_dt isa T &&
        s.last_report isa SlabGyrokineticFieldReport{T} ||
        throw(ArgumentError("gyrokinetic checkpoint clock/receipt types differ"))
    _sg_phase(true, s.time, s.step, s.last_dt, s.last_report)
    _sg_checkpoint_report(s.last_report)
    _sg_kinetic_electrons(st) &&
        !iszero(s.last_report.electron_response_amplitude) &&
        throw(ArgumentError("kinetic gyrokinetic checkpoint cannot contain an adiabatic response"))
    s.populations isa Vector && length(s.populations) == length(st.owners) ||
        throw(ArgumentError("gyrokinetic checkpoint ordered population count differs"))
    populations =
        GyrocentreSet{T}[_sg_checkpoint_population(p, st, k) for (k, p) in enumerate(s.populations)]
    s.rho_gc isa Array{T,3} &&
        s.phi isa Array{T,3} &&
        size(s.rho_gc) == st.g.n &&
        size(s.phi) == st.g.n &&
        all(isfinite, s.rho_gc) &&
        all(isfinite, s.phi) || throw(
        ArgumentError("gyrokinetic checkpoint fields must be finite matching ordinary Arrays"),
    )
    arrays = Any[s.populations, s.rho_gc, s.phi, s.configuration.phases]
    if st.weight_bath !== nothing
        append!(arrays, _sg_weight_checkpoint_arrays(st, s.weight_history, s.step))
    end
    em === nothing || append!(arrays, _sg_em_checkpoint_arrays(st, s.electromagnetic))
    if em !== nothing && em.free !== nothing
        append!(arrays, _sg_free_checkpoint_arrays(st, s, populations))
    end
    if pair !== nothing && pair.opening !== nothing
        append!(arrays, _sg_em_pair_checkpoint_arrays(st, pair, s))
    end
    for p in populations
        append!(arrays, _sg_arrays(p))
    end
    live = _sg_storage_arrays(st)
    push!(live, st.owners, st._components)
    _visit_checkpoint_objects((st.g.plan, st.g.iplan)) do value
        value isa AbstractArray && !any(a -> a === value, live) && push!(live, value)
    end
    _particle_arrays_overlap(arrays) && throw(
        ArgumentError("gyrokinetic incoming physical/configuration roles must be independent"),
    )
    # _sg_bind has found that the live arrays share nothing with each other.
    _particle_arrays_overlap(append!(live, arrays)) && throw(
        ArgumentError(
            "gyrokinetic checkpoint must be detached from live public/private/metadata storage",
        ),
    )
    _sg_checkpoint_configuration(s, st)
    return populations
end

function _sg_weight_checkpoint_replay!(
    st::SlabGyrokineticPIC{T},
    @nospecialize(s),
    populations,
) where {T}
    iszero(s.step) && return nothing
    w, history = st.work, s.weight_history
    opening = history.opening
    transfer, changed = _sg_weight_candidate!(st, w.endpoint, opening.weights, s.last_dt)
    all(k -> isequal(st.weight_bath.candidate[k], populations[k].weight), eachindex(populations)) ||
        throw(ArgumentError("gyrokinetic checkpoint weights differ from latest bath replay"))
    if changed
        after = sum(_sg_field_energy(st, one(T)))
        _sg_deposit_exact!(st, w.endpoint, st._radius, st._mu, false, opening.weights)
        copyto!(w.phi, opening.phi)
        source_scale = _sg_fft!(w.source, w.rho, st.g, st._gain)
        phi_scale = _sg_fft!(w.phihat, w.phi, st.g, one(T))
        _sg_field_receipt(st, source_scale, phi_scale)
        before = sum(_sg_field_energy(st, one(T)))
        transfer = merge(transfer, (field_energy = after - before,))
        copyto!(w.rho, s.rho_gc)
        copyto!(w.phi, s.phi)
    else
        isequal(opening.phi, s.phi) ||
            throw(ArgumentError("gyrokinetic unchanged weight bath must retain its opening field"))
    end
    isequal(transfer, history.last) ||
        throw(ArgumentError("gyrokinetic checkpoint latest weight bath work differs from replay"))
    return nothing
end

function _sg_checkpoint_data(@nospecialize(s), st::SlabGyrokineticPIC{T}) where {T}
    populations = _sg_checkpoint_admission(s, st)
    em, pair = st.electromagnetic, st.pair
    # Check the stored fields against the original equations.
    radii, moments = _sg_checkpoint_ring_inputs!(st, s, populations)
    free_pair = nothing
    if pair !== nothing && pair.opening isa _SlabEMPairInputs
        free_pair = _sg_em_pair_replay!(st, pair, s, populations)
    end
    first_moments = free_pair === nothing ? nothing : free_pair.moments
    free = em === nothing ? nothing : em.free
    opening_budget =
        free === nothing ? nothing : _sg_free_checkpoint_opening!(st, s, radii, first_moments)
    parallel_pairs = _sg_parallel_em_pairs(pair)
    parallel_before = if free !== nothing && parallel_pairs && !iszero(s.step)
        _sg_free_checkpoint_mover!(st, s, populations, radii, moments)
    else
        nothing
    end
    _sg_copy!(st.work.endpoint, populations)
    if st.weight_bath !== nothing
        weights = map(p -> p.weight, populations)
        _sg_deposit_exact!(st, st.work.endpoint, radii, moments, false, weights)
    elseif parallel_before === nothing
        _sg_deposit!(st, st.work.endpoint, radii, moments)
    end
    if parallel_pairs
        initial = parallel_before === nothing ? nothing : parallel_before.ampere
        _sg_em_parallel_pair_replay!(st, pair, s, populations; initial)
    end
    isequal(st.work.rho, s.rho_gc) || throw(
        ArgumentError("gyrokinetic saved density differs from its full-f populations/quadrature"),
    )
    copyto!(st.work.phi, s.phi)
    source_scale = _sg_fft!(st.work.source, s.rho_gc, st.g, st._gain)
    phi_scale = _sg_fft!(st.work.phihat, s.phi, st.g, one(T))
    field = _sg_field_receipt(st, source_scale, phi_scale)
    # These displays use exact sums over the admitted nodes and are
    # independent of which FFT plan exists in the destination process.
    saved = s.last_report
    isequal(field.charge_defect, saved.charge_defect) &&
        isequal(field.electron_response_amplitude, saved.electron_response_amplitude) ||
        throw(ArgumentError("gyrokinetic nodal charge or electron response differs from replay"))
    if st.polarization !== nothing
        isequal((field.residual, field.gauge), (saved.residual, saved.gauge)) ||
            throw(ArgumentError("gyrokinetic local field receipt differs from replay"))
    end
    em === nothing || _sg_em_checkpoint_replay!(st, s, populations)
    free === nothing || _sg_free_checkpoint_endpoint!(
        st,
        s,
        populations,
        opening_budget,
        free_pair,
        parallel_before,
    )
    st.weight_bath === nothing || _sg_weight_checkpoint_replay!(st, s, populations)
    return populations
end
function _validate_checkpoint_state(@nospecialize(s), st::SlabGyrokineticPIC)
    _sg_checkpoint_data(s, st)
    return nothing
end
function _checkpoint_state(st::SlabGyrokineticPIC, populations::AbstractVector)
    _sg_bind(st, populations)
    _sg_boundary(st)
    saved = (
        integrator = :slab_gyrokinetic_fullf,
        schema = _sg_checkpoint_schema(st),
        configuration = _sg_configuration(st),
        phase = :synchronous_integer,
        initialized = true,
        populations = [
            (
                X = map(copy, p.X),
                vpar = copy(p.vpar),
                mu = copy(p.mu),
                weight = copy(p.weight),
                id = copy(p.id),
                tag = copy(p.tag),
                q = p.q,
                m = p.m,
            ) for p in populations
        ],
        rho_gc = copy(st.rho_gc),
        phi = copy(st.phi),
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        last_report = st.last_report,
    )
    if st.weight_bath !== nothing
        bath = st.weight_bath
        opening = if iszero(st.step)
            nothing
        else
            (weights = map(copy, bath.previous), phi = copy(bath.previous_phi))
        end
        history = (
            opening = opening,
            prior = deepcopy(bath.prior),
            last = deepcopy(bath.last),
            total = _sg_add_weight_transfer(bath.prior, bath.last),
        )
        saved = merge(saved, (weight_history = history,))
    end
    if st.pair !== nothing
        saved = merge(
            saved,
            (
                pair_runtime = _collisional_runtime(),
                pair_rng = deepcopy(st.pair.rng),
                last_pair_collision = deepcopy(st.pair.report[]),
            ),
        )
    elseif st.pitch !== nothing
        saved = merge(
            saved,
            (
                pitch_runtime = _collisional_runtime(),
                pitch_rng = deepcopy(st.pitch.rng),
                last_pitch_collision = deepcopy(st.pitch.report[]),
            ),
        )
    end
    em = st.electromagnetic
    if em !== nothing
        saved = merge(
            saved,
            (
                electromagnetic = (
                    apar = copy(em.apar),
                    canonical = map(copy, em.canonical),
                    ampere = deepcopy(em.report[]),
                    energy = deepcopy(em.energy[]),
                ),
            ),
        )
    end
    pair = st.pair
    if pair !== nothing && pair.opening !== nothing
        opening = pair.opening
        operands = if iszero(st.step)
            nothing
        elseif opening isa _SlabEMParallelPairInputs
            (canonical = map(copy, opening.canonical), rng = deepcopy(opening.rng))
        else
            (X = deepcopy(opening.X), mu = deepcopy(opening.mu), rng = deepcopy(opening.rng))
        end
        saved = merge(saved, (pair_opening = operands,))
    end
    if em !== nothing && em.free !== nothing
        saved = merge(saved, (free_energy = deepcopy(em.free.history[]),))
    end
    _sg_checkpoint_configuration(saved, st)
    return saved
end
function _restore_checkpoint_state!(
    st::SlabGyrokineticPIC{T},
    populations::AbstractVector,
    @nospecialize(s),
) where {T}
    _sg_bind(st, populations; values = false)
    # Check the incoming graph before detachment can hide storage overlap.
    _sg_checkpoint_admission(s, st)
    saved = deepcopy(s)
    incoming = _sg_checkpoint_data(saved, st)
    weight_candidate = if st.weight_bath === nothing
        nothing
    else
        history = saved.weight_history
        opening = history.opening
        (
            weights = map(p -> p.weight, incoming),
            previous = opening === nothing ? nothing : opening.weights,
            previous_phi = opening === nothing ? nothing : opening.phi,
            prior = history.prior,
            last = history.last,
        )
    end
    em = st.electromagnetic
    if em === nothing
        # Electrostatic field replay leaves the admitted endpoint intact.
        em_report = em_energy = nothing
    else
        # The second detached validation already loaded the canonical stage
        # and rebuilt the matching private mechanical velocities and A∥.
        em_report, em_energy = saved.electromagnetic.ampere, saved.electromagnetic.energy
    end
    # All storage, values, graphs, scalar conversions and private computations
    # are complete. Fixed-length ordinary stores are the sole remaining action.
    collision = _sg_collision(st)
    if collision !== nothing
        _, rng, receipt = _sg_checkpoint_collision_data(saved, collision)
        if collision isa _SlabPairRelaxation && collision.opening !== nothing && saved.step > 0
            opening = saved.pair_opening
            target = collision.opening
            if target isa _SlabEMParallelPairInputs
                _sg_em_parallel_publish_opening!(target, opening.canonical, opening.rng)
            else
                _sg_em_pair_publish_opening!(target, opening.X, opening.mu, opening.rng)
            end
        end
        _sg_publish_collision!(st, collision, rng, receipt)
    end
    for k in eachindex(st.owners), i in eachindex(st.owners[k].weight)
        @inbounds st.owners[k].mu[i] = incoming[k].mu[i]
        if st.weight_bath === nothing
            @inbounds st.owners[k].weight[i] = incoming[k].weight[i]
        end
        @inbounds st.owners[k].id[i] = incoming[k].id[i]
        @inbounds st.owners[k].tag[i] = incoming[k].tag[i]
    end
    return _sg_publish!(
        st,
        st.work.endpoint,
        saved.rho_gc,
        saved.phi,
        saved.time,
        saved.step,
        saved.last_dt,
        saved.last_report;
        em_report,
        em_energy,
        em_free = get(saved, :free_energy, nothing),
        weight_candidate,
        legacy_pair_draw = st.pair !== nothing && saved.step > 0 && _sg_legacy_pair_draw(saved),
    )
end

"""Atomically save completed gyrocentre fields, marker phase and any active collision RNG."""
function save_checkpoint(
    path::AbstractString,
    st::SlabGyrokineticPIC,
    populations::AbstractVector = st.owners,
)
    _sg_acquire(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, populations))
    finally
        _sg_release(st)
    end
end
"""Validate/detach the complete incoming phase, then restore stored physical fields verbatim."""
function load_checkpoint!(st::SlabGyrokineticPIC, populations::AbstractVector, path::AbstractString)
    _sg_acquire(st)
    try
        return _restore_checkpoint_state!(st, populations, deserialize(path))
    finally
        _sg_release(st)
    end
end
function load_checkpoint!(st::SlabGyrokineticPIC, path::AbstractString)
    return load_checkpoint!(st, st.owners, path)
end
function archive_run(
    path::AbstractString,
    st::SlabGyrokineticPIC,
    populations::AbstractVector = st.owners;
    normalization::AbstractString = st.electromagnetic !== nothing ?
                                    "coherent SI-form slab gyrokinetic (vacuum permittivity and permeability)" :
                                    _sg_kinetic_electrons(st) ?
                                    "coherent SI-form slab gyrokinetic (vacuum permittivity)" :
                                    "coherent SI-form slab gyrokinetic (Te energy)",
    kwargs...,
)
    _sg_acquire(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, populations); normalization, kwargs...)
    finally
        _sg_release(st)
    end
end

"""Verify the archive checksum, then validate/detach and restore its complete physical phase."""
function load_archive!(st::SlabGyrokineticPIC, populations::AbstractVector, path::AbstractString)
    _sg_acquire(st)
    try
        loaded = load_run(path)
        return _restore_checkpoint_state!(st, populations, loaded.state)
    finally
        _sg_release(st)
    end
end
function load_archive!(st::SlabGyrokineticPIC, path::AbstractString)
    return load_archive!(st, st.owners, path)
end

include("slab_gyrokinetic_em_free_checkpoint.jl")
