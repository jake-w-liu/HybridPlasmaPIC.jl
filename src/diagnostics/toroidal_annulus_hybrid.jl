# A circular section uses the exact R0 + r cos(theta), even when this
# differs from the stored major radius. Expand each transverse term of
# w (x vy - y vx) into two products of stored binary values. The sums
# and the two temporary integers live only for this observation.
function _tah_axial_product!(total, term, scratch, factors)
    _set_int64!(term, Int64(1))
    power = 0
    for value in factors
        m, e = _dyadic_parts(value)
        iszero(m) && return nothing
        _mul_int64!(term, term, m, scratch)
        power += e
    end
    _dyadic_add!(total, term, power)
    return nothing
end

function _tah_circular_axial(mesh, p)
    total, term, scratch = _DyadicSum(), BigInt(0), BigInt(0)
    for i in eachindex(p.weight)
        r, _, (_, cu), (sv, cv) = _tah_point_radii(mesh, ntuple(c -> p.x[c][i], 3))
        for (v, direction) in ((p.v[2][i], cv), (p.v[1][i], -sv))
            factors = (p.weight[i], v, direction)
            _tah_axial_product!(total, term, scratch, (factors..., mesh.R0))
            _tah_axial_product!(total, term, scratch, (factors..., r, cu))
        end
    end
    return _exact_rational(p.m) * _exact_rational(total)
end

function _tah_axial_momentum(mesh, species, material)
    if material === nothing && _tah_orthogonal(mesh)
        return sum(p -> _tah_circular_axial(mesh, p), species; init = zero(_CompositeQ))
    end
    # The shaped map uses the represented major coordinate and exact
    # unit directions. Wall trajectories already have Cartesian positions.
    Q, terms = _exact_rational, _TAHPartialSums()
    for (k, p) in enumerate(species), marker in eachindex(p.weight)
        x, y = if material === nothing
            _, R, _, turn = _tah_point_radii(mesh, ntuple(c -> p.x[c][marker], 3))
            sv, cv = _exact_unit_circle(turn...)
            Q(R) * cv, Q(R) * sv
        else
            position = material.phases[k][marker].position
            position[1], position[2]
        end
        moment = Q(p.m) * Q(p.weight[marker]) * (x * Q(p.v[2][marker]) - y * Q(p.v[1][marker]))
        _tah_add_term!(terms, moment)
    end
    return _tah_sum_terms(terms)
end

# Sum density and Cartesian field squares before applying the common
# ring volume. Keep all three flux sums exact until the angular measures
# are applied. The detached volume array still contains one entry per node.
function _tah_snapshot_integrals(mesh, f, beta, metric)
    volume = grid_charge = snapshot_magnetic = zero(_CompositeQ)
    volumes = Array{_CompositeQ}(undef, mesh.n)
    density, squares = _ExactProductSum(), _ExactProductSum()
    radial, poloidal, toroidal = map(n -> [_ExactProductSum() for _ = 1:n], mesh.n)
    for ring in CartesianIndices(metric.volumes)
        _reset_product_sum!(density)
        _reset_product_sum!(squares)
        V = metric.volumes[ring]
        i, j = Tuple(ring)
        h = mesh.op.sbp.H[i]
        for k in axes(f.n, 3)
            I = CartesianIndex(ring, k)
            volumes[I] = V
            _add_product!(density, f.n[I], one(eltype(f.n)))
            for field in f.B
                _add_product!(squares, field[I], field[I])
            end
            _add_product!(radial[i], beta[1][I], one(eltype(f.n)))
            _add_product!(poloidal[j], beta[2][I], h)
            _add_product!(toroidal[k], beta[3][I], h)
        end
        volume += V * mesh.n[3]
        grid_charge += V * _exact_rational(density)
        snapshot_magnetic += V * _exact_rational(squares) / 2
    end
    du, dv = _exact_rational(mesh.dx[2]), _exact_rational(mesh.dx[3])
    flux = (
        radial = [du * dv * _exact_rational(x) for x in radial],
        poloidal = [dv * _exact_rational(x) for x in poloidal],
        toroidal = [du * _exact_rational(x) for x in toroidal],
    )
    return volume, grid_charge, snapshot_magnetic, volumes, flux
end

"""
    toroidal_annulus_diagnostics(state, species=state.owners)

Detached physical reservoirs, source/flux/metric observations and the signed
ledgers of the pressure reservoirs. Source review is not boundary stability,
axis convergence, finite-step conservation or resource acceptance.
"""
function toroidal_annulus_diagnostics(
    st::ToroidalAnnulusHybridPIC{T},
    species = st.owners,
) where {T}
    _tah_acquire(st)
    try
        observed, metric, reservoirs = _tah_ready(st, species)
        species = st.owners
        Q, mesh, f = _exact_rational, st.mesh, st.fields
        number = [_exact_float_sum(p.weight) for p in species]
        charge = [Q(p.q) * n for (p, n) in zip(species, number)]
        momentum = _momentum_rational(species)
        material = st.material === nothing ? nothing : st.material.history
        axial_momentum = _tah_axial_momentum(mesh, species, material)
        volume, grid_charge, snapshot_magnetic, volumes, flux =
            _tah_snapshot_integrals(mesh, f, st.beta, metric)
        ion_trace, current_trace, electron_trace =
            ntuple(_ -> [zero(_CompositeQ), zero(_CompositeQ)], 3)
        face_measure = _tah_face_measure(mesh)
        for (face, side) in enumerate((1, mesh.n[1])), index in CartesianIndices(Base.tail(mesh.n))
            I = CartesianIndex((side, Tuple(index)...))
            normal = face == 1 ? -1 : 1
            section, turn = _tah_node(metric, _ExactNumber(), I)
            area = _tah_area_vector(section, turn, face_measure)
            ion_trace[face] += normal * _tah_dot(_tah_row(f.Ji, I), area)
            current_trace[face] += normal * _tah_dot(_tah_row(f.J, I), area)
            electron_trace[face] += normal * Q(f.n[I]) * _tah_dot(_tah_row(f.ue, I), area)
        end
        fields = NamedTuple{keys(f)}(map(values(f)) do value
            value isa Tuple ? map(copy, value) : copy(value)
        end)
        geometry = (
            n = mesh.n,
            R0 = mesh.R0,
            r_inner = mesh.r_inner,
            r_outer = mesh.r_outer,
            tau = mesh.tau,
            orientation = -1,
            coordinates = map(copy, mesh.op.coordinates),
            r = copy(mesh.r),
            R = copy(mesh.R),
            volume = volumes,
        )
        if !isone(mesh.elongation)
            geometry = merge(geometry, (; elongation = mesh.elongation))
        end
        if _tah_shifted(mesh)
            geometry = merge(
                geometry,
                (;
                    elongation = mesh.elongation,
                    Z0 = mesh.Z0,
                    vertical_shift = mesh.vertical_shift,
                ),
            )
        end
        if _tah_radially_shifted(mesh)
            geometry = merge(geometry, (; radial_shift = mesh.radial_shift))
        end
        if _tah_triangular(mesh)
            geometry = merge(geometry, (; triangularity = mesh.triangularity))
        end
        # Volume of the two nested tori from each cross-sectional
        # area and its centroid's circumference.
        inner, outer = Q(mesh.r_inner), Q(mesh.r_outer)
        ring = Q(mesh.R0) * (outer^2 - inner^2)
        if _tah_radially_shifted(mesh)
            ring += Q(mesh.radial_shift) * (outer^3 - inner^3)
        end
        if _tah_triangular(mesh)
            ring += Q(mesh.triangularity) * (outer^3 - inner^3) / 4
        end
        nominal = Q(mesh.elongation) * Q(mesh.tau)^2 * ring / 2
        energy = sum(reservoirs)
        result = (
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            phase = :synchronous_integer,
            velocity_time_offset = zero(T),
            number = number,
            charge = charge,
            momentum = momentum,
            mechanical_axial_angular_momentum = axial_momentum,
            energy = (
                kinetic = reservoirs[1],
                magnetic = reservoirs[2],
                electron = reservoirs[3],
                total = energy,
            ),
            snapshot_magnetic_energy = snapshot_magnetic,
            snapshot_metric_energy_defect = snapshot_magnetic - reservoirs[2],
            initial_energy = deepcopy(st.initial_energy),
            cumulative_controller_work = deepcopy(st.controller_work),
            cumulative_stage_defect = deepcopy(st.stage_defect),
            cumulative_rk_defect = deepcopy(st.rk_defect),
            accounting_defect = energy - st.initial_energy - st.controller_work -
                                _tah_material_energy(material) -
                                _tah_ion_rf_stored(st.ion_rf_phase) - st.stage_defect -
                                st.rk_defect,
            physical_volume = volume,
            represented_nominal_volume = nominal,
            quadrature_volume_defect = volume - nominal,
            deposited_charge = grid_charge,
            deposited_charge_defect = grid_charge - sum(charge),
            minimum_density = minimum(f.n),
            geometry = geometry,
            fields = fields,
            beta = map(copy, st.beta),
            cross_section_flux = flux,
            grid_boundary_trace = (
                ion_charge = Tuple(ion_trace),
                total_current = Tuple(current_trace),
                electron_number = Tuple(electron_trace),
                current_closure_defect = ntuple(
                    i -> ion_trace[i] - current_trace[i] - electron_trace[i],
                    2,
                ),
            ),
            pressure_reservoir = deepcopy(
                map(_tah_pressure_reservoir_config, st.pressure_reservoir),
            ),
            normal_flux_data = deepcopy(st._normal_flux),
            last_report = deepcopy(st.last_report),
            last_endpoint = deepcopy(st.last_endpoint),
            observed_endpoint = observed,
        )
        if material !== nothing
            last_wall =
                st.last_report === nothing ? _tah_material_zero_wall(st) : st.last_report.wall
            material_observation = (
                phases = material.phases,
                last_wall = last_wall,
                cumulative_wall = material.wall,
                wall_heat = -sum(_tah_material_heat(material.wall)),
                charge_before_density_rounding = sum(st.work.moments[1]),
            )
            if material isa _TAHRotatingMixedMaterialHistory
                axial = (
                    last_axial_wall_impulse = map(
                        -,
                        material.axial_impulse,
                        material.opening_axial_impulse,
                    ),
                    cumulative_axial_wall_impulse = material.axial_impulse,
                )
                material_observation = merge(material_observation, axial)
            end
            result = merge(result, (; material = deepcopy(material_observation)))
        end
        if st.pressure_bath !== nothing
            bath = _tah_pressure_bath_diagnostics(st, energy, material)
            result = merge(result, (pressure_bath = deepcopy(bath),))
        end
        if st.ion_rf_heating !== nothing
            ion_rf = _tah_rf_projection_record(_tah_ion_rf_diagnostics(st), st.ion_rf_heating)
            result = merge(result, (ion_rf_heating = deepcopy(ion_rf),))
        end
        heat = st.rf_heating
        heat === nothing && return result
        if heat isa _AnnulusRFFeedback
            feedback = _tah_rf_projection_record(_tah_rf_feedback_diagnostics(st), heat)
            return merge(result, (rf_heating = deepcopy(feedback),))
        end
        outside = heat.electron_power - heat.annulus_power
        envelope = heat.envelope
        limit = heat.exposure_limit
        exposure = _tah_rf_delivered_exposure(heat, st.time, st.rf_elapsed)
        last_exposure = if envelope === nothing && limit === nothing
            Q(st.last_dt)
        else
            opening_elapsed = envelope === nothing ? st.rf_elapsed - Q(st.last_dt) : st.rf_elapsed
            exposure - _tah_rf_delivered_exposure(heat, st.rf_opening, opening_elapsed)
        end
        work = exposure * heat.annulus_power
        last_work = last_exposure * heat.annulus_power
        rf = (
            electron_species = heat.electron_species,
            power_density = heat.density,
            total_electron_power = heat.electron_power,
            annulus_power = heat.annulus_power,
            outside_power = outside,
            last_work = last_work,
            cumulative_work = work,
            cumulative_outside_energy = exposure * outside,
            last_stage_defect = st.last_report === nothing ? zero(_CompositeQ) :
                                st.last_report.stage_defect - last_work,
            cumulative_stage_defect = st.stage_defect - work,
        )
        if envelope !== nothing
            rf = merge(rf, (envelope = (times = envelope.times, gains = envelope.gains),))
        end
        if envelope !== nothing || limit !== nothing
            gain = _tah_rf_instant_gain(st, st.time, st.rf_elapsed)
            rf = merge(
                rf,
                (
                    power_gain = gain === nothing ? one(_CompositeQ) : gain,
                    last_exposure = last_exposure,
                    cumulative_exposure = exposure,
                ),
            )
        end
        if limit !== nothing
            reservoir = (
                initial_energy = limit * heat.electron_power,
                remaining_energy = (limit - exposure) * heat.electron_power,
                last_debit = last_exposure * heat.electron_power,
                cumulative_debit = exposure * heat.electron_power,
            )
            rf = merge(
                rf,
                (launch_reservoir = reservoir, last_outside_energy = last_exposure * outside),
            )
        end
        return merge(result, (rf_heating = deepcopy(_tah_rf_projection_record(rf, heat)),))
    finally
        _tah_release(st)
    end
end

function _tah_pressure_bath_diagnostics(st, plasma_energy, material)
    phase = st.pressure_bath
    initial = map(_tah_initial_face_energy, st.pressure_reservoir)
    recent = map(-, phase.opening, phase.energy)
    cumulative = map(-, initial, phase.energy)
    combined_energy = plasma_energy + sum(phase.energy)
    combined_initial = st.initial_energy + sum(initial)
    external_controller = st.controller_work - sum(cumulative)
    defect =
        combined_energy - combined_initial - external_controller - _tah_material_energy(material) -
        _tah_ion_rf_stored(st.ion_rf_phase) - st.stage_defect - st.rk_defect
    return (
        initial_energy = initial,
        remaining_energy = phase.energy,
        temperature = map(_tah_bath_temperature, st.pressure_reservoir, phase.energy),
        last_work_to_plasma = recent,
        cumulative_work_to_plasma = cumulative,
        combined_energy = combined_energy,
        combined_initial_energy = combined_initial,
        cumulative_external_controller_work = external_controller,
        combined_accounting_defect = defect,
    )
end

_tah_ion_rf_work_record(work) = (
    ideal = work.ideal,
    stored = work.stored,
    storage_residual = work.stored - work.ideal,
    cartesian_momentum_residual = work.momentum,
)

function _tah_ion_rf_diagnostics(st)
    heat, history = st.ion_rf_heating, st.ion_rf_phase
    heat isa _TAHJointIonRFHeating && return _tah_joint_ion_rf_diagnostics(st, heat, history)
    phase = _tah_ion_rf_receiver(history)
    exposure = _tah_rf_delivered_exposure(heat, st.time, phase.elapsed)
    increment = _tah_rf_interval_exposure(heat, st.time, st.last_dt, phase.elapsed, phase.opening)
    last, total = phase.last_work, _tah_ion_rf_total(phase)
    partition(amount, shares) = (
        launched = amount * heat.launch_power,
        mapped_absorption = shares[1],
        outside_absorption = shares[2],
        unabsorbed_residual = shares[3],
    )
    node_power, recent, cumulative = if history isa _TAHIonRFLivePhase
        (history.node_power, map(-, history.total, history.opening), history.total)
    else
        heat isa _TAHIonRFHeating ||
            throw(ArgumentError("annular feedback requires live ion history"))
        unabsorbed = heat.launch_power - heat.annulus_power - heat.outside_power
        power = (heat.annulus_power, heat.outside_power, unabsorbed)
        (heat.node_power, map(q -> increment * q, power), map(q -> exposure * q, power))
    end
    limit = heat.exposure_limit
    result = (
        population = heat.population,
        ray_species = heat.ray_species,
        deposition_scale = heat.calibration,
        gain_one_launch_power = heat.launch_power,
        gain_one_node_power = node_power,
        pending_energy = phase.pending,
        total_pending = sum(phase.pending),
        last_exposure = increment,
        cumulative_exposure = exposure,
        last_partition = partition(increment, recent),
        cumulative_partition = partition(exposure, cumulative),
        last_work = _tah_ion_rf_work_record(last),
        cumulative_work = _tah_ion_rf_work_record(total),
        launch_reservoir = limit === nothing ? nothing :
                           (
            initial_energy = limit * heat.launch_power,
            remaining_energy = (limit - exposure) * heat.launch_power,
        ),
    )
    history isa _TAHIonRFLivePhase || return result
    heat isa _TAHIonRFFeedback || throw(ArgumentError("live history requires ion feedback"))
    if history isa _TAHMultiIonRFFeedbackPhase
        last_other = history.total_other - history.opening_other
        return merge(
            result,
            (
                electron_ray_species = heat.ray.electron_species,
                ion_populations = heat.ray.ion_populations,
                flux_surfaces = heat.ray.labels,
                opening_density_and_temperatures = _tah_ion_rf_si_samples(heat, history.moments),
                last_other_species_absorption = last_other,
                cumulative_other_species_absorption = history.total_other,
                last_unallocated_launch = recent[3] - last_other,
                cumulative_unallocated_launch = cumulative[3] - history.total_other,
            ),
        )
    end
    samples = map(_tah_ion_rf_si_samples(heat, history.moments)) do (n, ti, te)
        (number_density_m3 = n, ion_temperature_kev = ti, electron_temperature_kev = te)
    end
    return merge(
        result,
        (
            electron_ray_species = heat.ray.electron_species,
            flux_surfaces = heat.ray.labels,
            opening_density_and_temperatures = samples,
        ),
    )
end

function _tah_joint_ion_rf_diagnostics(st, heat, history::_TAHJointIonRFPhase)
    clock_phase = first(history.receivers)
    exposure = _tah_rf_delivered_exposure(heat, st.time, clock_phase.elapsed)
    increment = _tah_rf_interval_exposure(
        heat,
        st.time,
        st.last_dt,
        clock_phase.elapsed,
        clock_phase.opening,
    )
    total, opening = history.total, history.opening
    maps = history.node_power
    receivers = map(eachindex(heat.receivers)) do i
        binding, receiver_phase = heat.receivers[i], history.receivers[i]
        mapped, outside = total.receivers[i]
        recent_mapped, recent_outside = map(-, total.receivers[i], opening.receivers[i])
        return (;
            binding.ray_species,
            binding.population,
            gain_one_node_power = maps === nothing ? nothing : maps[i],
            pending_energy = receiver_phase.pending,
            total_pending = sum(receiver_phase.pending),
            last_absorption = (mapped = recent_mapped, outside = recent_outside),
            cumulative_absorption = (; mapped, outside),
            last_work = _tah_ion_rf_work_record(receiver_phase.last_work),
            cumulative_work = _tah_ion_rf_work_record(_tah_ion_rf_total(receiver_phase)),
        )
    end
    limit = heat.exposure_limit
    return (;
        receivers,
        gain_one_launch_power = heat.launch_power,
        deposition_scale = heat.calibration,
        electron_ray_species = heat.ray.electron_species,
        ion_populations = heat.ray.ion_populations,
        flux_surfaces = heat.ray.labels,
        opening_density_and_temperatures = _tah_ion_rf_si_samples(heat, history.moments),
        last_exposure = increment,
        cumulative_exposure = exposure,
        last_debit = increment * heat.launch_power,
        cumulative_debit = exposure * heat.launch_power,
        last_other_species_absorption = total.other - opening.other,
        cumulative_other_species_absorption = total.other,
        last_unallocated_launch = total.unallocated - opening.unallocated,
        cumulative_unallocated_launch = total.unallocated,
        launch_reservoir = limit === nothing ? nothing :
                           (
            initial_energy = limit * heat.launch_power,
            remaining_energy = (limit - exposure) * heat.launch_power,
        ),
    )
end

function _tah_rf_feedback_diagnostics(st)
    heat, phase = st.rf_heating, st.rf_feedback
    recent = map(-, phase.total, phase.opening)
    cumulative_debit = sum(phase.total)
    report = (
        electron_species = heat.electron_species,
        gain_one_launch_power = heat.electron_power,
        flux_surfaces = heat.ray.labels,
        opening_density_and_temperature = phase.samples,
        gain_one_power_density = phase.density,
        last_work = recent[1],
        cumulative_work = phase.total[1],
        last_outside_absorbed_energy = recent[2],
        cumulative_outside_absorbed_energy = phase.total[2],
        last_unabsorbed_residual = recent[3],
        cumulative_unabsorbed_residual = phase.total[3],
        last_launch_energy = sum(recent),
        cumulative_launch_energy = cumulative_debit,
        last_stage_defect = st.last_report === nothing ? zero(_CompositeQ) :
                            st.last_report.stage_defect - recent[1],
        cumulative_stage_defect = st.stage_defect - phase.total[1],
    )
    envelope = heat.envelope
    envelope === nothing ||
        (report = merge(report, (envelope = (times = envelope.times, gains = envelope.gains),)))
    limit = heat.exposure_limit
    limit === nothing && return report
    initial = limit * heat.electron_power
    reservoir = (
        initial_energy = initial,
        remaining_energy = initial - cumulative_debit,
        last_debit = sum(recent),
        cumulative_debit = cumulative_debit,
    )
    return merge(report, (launch_reservoir = reservoir,))
end
