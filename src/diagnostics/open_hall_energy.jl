include("open_hall_donor_entropy.jl")

# Fixed-bit rational intervals for actual SBP quadrature. No local rounded
# reservoir totals or same-odd-sign theorem is used on signed differences.
function _open_hall_electron_terms(st::OpenHallHybrid{D,T}, f) where {D,T}
    terms = Dict{UInt64,_OpenHallQ}()
    temperature = _exact_rational(st.model.closure.Te)
    iszero(temperature) && return terms
    # Interior densities fill the front and x-face densities the back. Sorting each part
    # makes every run of equal values one term.
    nx = st.op.n[1]
    values = Vector{T}(undef, length(f.n))
    front, back = 0, length(values) + 1
    for I in CartesianIndices(f.n)
        if _open_hall_end_node(I[1], nx)
            back -= 1
            values[back] = f.n[I]
        else
            front += 1
            values[front] = f.n[I]
        end
    end
    # Stored temperatures and volumes are dyadic, so each scale is num / 2^k. A density
    # odd * 2^e then has the coefficient num * count * odd * 2^(e - k) for log(odd) and
    # that times e for log(2), and dyadic sums add them without rational arithmetic.
    # Each addition overwrites its term, so two integers serve every run.
    face, interior = map(v -> temperature * v, _open_hall_cell_volumes(st.op))
    sums, two = Dict{UInt64,_DyadicSum}(), _DyadicSum()
    coefficient, product = BigInt(), BigInt()
    for (range, scale) in ((1:front, interior), (back:length(values), face))
        region = sort!(view(values, range))
        k = ndigits(denominator(scale); base = 2) - 1
        i = firstindex(region)
        while i <= lastindex(region)
            value, j = region[i], i
            while j < lastindex(region) && region[j+1] == value
                j += 1
            end
            count, i = j - i + 1, j + 1
            isfinite(value) && value > zero(T) ||
                throw(ArgumentError("density logarithms require positive represented density"))
            significand, power, _ = Base.decompose(value)
            trailing = trailing_zeros(significand)
            odd, e = significand >> trailing, power + trailing
            _mul_int64!(coefficient, numerator(scale), Int64(odd))
            isone(count) || _mul_int64!(coefficient, coefficient, Int64(count))
            iszero(e) || _dyadic_add!(two, _mul_int64!(product, coefficient, Int64(e)), e - k)
            isone(odd) || _dyadic_add!(get!(_DyadicSum, sums, UInt64(odd)), coefficient, e - k)
        end
    end
    for (base, total) in sums
        terms[base] = _exact_rational(total)
    end
    iszero(two.integer) || (terms[UInt64(2)] = _exact_rational(two))
    return terms
end

# The exact energy of one state apart from isothermal logarithms: their density terms, or nothing
# with other electrons, whose energy pe/(γ - 1) is in `offset`.
# A step forms these once for each state, for both energies and their change. `terms`,
# if given, are those of `f.n`.
function _open_hall_energy_parts(st, f, kinetic::_OpenHallQ, terms = nothing)
    offset = kinetic + _open_hall_weighted_field_energy(st, f.B)
    if !(st.model.closure isa IsothermalElectrons)
        return (; terms = nothing, offset = offset + _open_hall_electron_internal(st, f.pe))
    end
    return (; terms = terms === nothing ? _open_hall_electron_terms(st, f) : terms, offset)
end

# `logs` keeps logarithm bounds between the intervals of one step.
function _open_hall_energy_interval(st, f, species, logs = nothing)
    parts = _open_hall_energy_parts(st, f, _kinetic_energy_rational(species))
    return _open_hall_parts_energy(st, parts, logs)
end

_open_hall_parts_energy(st, parts, logs) = first(_open_hall_parts_energy_logs(st, parts, logs))

# The energy interval, and that of the logarithm sum alone or nothing without one.
function _open_hall_parts_energy_logs(st, parts, logs)
    parts.terms === nothing && return (parts.offset, parts.offset), nothing
    lower, upper = _isothermal_log_bounds(parts.terms, st.controls.log_bits, logs)
    return (lower + parts.offset, upper + parts.offset), (lower, upper)
end

# The parts and energy interval of a state, taking the terms and logarithm interval the
# previous step kept for its endpoint when the densities are identical.
function _open_hall_opening_energy(st, f, kinetic, cache)
    reuse = cache.valid && isequal(cache.density, f.n)
    parts = _open_hall_energy_parts(st, f, kinetic, reuse ? cache.terms : nothing)
    parts.terms === nothing && return parts, (parts.offset, parts.offset)
    lower, upper = if reuse
        cache.logs_interval
    else
        _isothermal_log_bounds(parts.terms, st.controls.log_bits, cache.logs)
    end
    return parts, (lower + parts.offset, upper + parts.offset)
end

# Keeps an endpoint's terms for the next step, and only the logarithm bounds they use.
function _open_hall_keep_energy!(cache, f, parts, logs_interval)
    cache.valid = false
    if parts.terms === nothing
        empty!(cache.logs)
        return cache
    end
    copyto!(cache.density, f.n)
    cache.terms = parts.terms
    cache.logs_interval = logs_interval
    filter!(entry -> haskey(parts.terms, entry.first), cache.logs)
    cache.valid = true
    return cache
end

# Merge signed density coefficients before enclosure, so identical endpoint
# logarithms cancel exactly rather than leaving two independent interval widths.
function _open_hall_parts_energy_change(st, old, endpoint, logs)
    offset = endpoint.offset - old.offset
    endpoint.terms === nothing && return offset, offset
    none = zero(_OpenHallQ)
    items = Tuple{UInt64,_OpenHallQ,_OpenHallQ}[]
    for (base, coefficient) in endpoint.terms
        push!(items, (base, coefficient, get(old.terms, base, none)))
    end
    for (base, coefficient) in old.terms
        haskey(endpoint.terms, base) || push!(items, (base, none, coefficient))
    end
    lower, upper = _isothermal_signed_log_bounds(items, st.controls.log_bits, logs)
    return lower + offset, upper + offset
end

# Endpoint electron enthalpy estimate, using the declared represented reciprocal
# velocity expression ui_x-J_x*ninv as a complete rational diagnostic source.
# This does not introduce a second Ohm or particle-force kernel. The enthalpy density is
# Te*n*log(n) + pe with isothermal electrons and γ*pe/(γ - 1) with polytropic ones.
function _open_hall_enthalpy_terms(st, f)
    terms = Dict{UInt64,_OpenHallQ}()
    offset = zero(_OpenHallQ)
    Q = _exact_rational
    area = prod(Q, Base.tail(st.op.dx))
    closure = st.model.closure
    isothermal = closure isa IsothermalElectrons
    pressure_part = isothermal ? one(_OpenHallQ) : Q(closure.γ) / (Q(closure.γ) - 1)
    walls = _open_hall_specular_faces(st.ion_boundary)
    for side = 1:2, I in CartesianIndices(Base.tail(st.op.n))
        ix = side == 1 ? 1 : st.op.n[1]
        K = CartesianIndex((ix, Tuple(I)...))
        normal = side == 1 ? -1 : 1
        ion_velocity = walls[side] ? zero(_OpenHallQ) : Q(f.ui[1][K])
        electron_velocity = ion_velocity - Q(f.J[1][K]) * Q(f.ninv[K])
        flow = normal * area * electron_velocity
        if isothermal
            density = Q(f.n[K])
            _isothermal_add_density_terms!(terms, density, flow * Q(closure.Te) * density)
        end
        offset += flow * pressure_part * Q(f.pe[K])
    end
    return terms, offset
end
function _open_hall_enthalpy_interval(st, old, endpoint, h, logs = nothing)
    first, a = _open_hall_enthalpy_terms(st, old)
    last, b = _open_hall_enthalpy_terms(st, endpoint)
    terms = Dict{UInt64,_OpenHallQ}()
    half = _exact_rational(h) / 2
    for group in (first, last), (base, coefficient) in group
        _isothermal_add_log!(terms, BigInt(base), half * coefficient)
    end
    lower, upper = _isothermal_log_bounds(terms, st.controls.log_bits, logs)
    offset = half * (a + b)
    return lower + offset, upper + offset
end

function _open_hall_interval_value(::Type{T}, interval) where {T}
    lower, upper = map(x -> _from_exact(T, x), interval)
    return isfinite(lower) && isequal(lower, upper) ? lower : nothing
end

function _open_hall_heat_link_offset(face::Tuple{Int,Int,Int,_OpenHallQ}, ::Val{D}) where {D}
    axis = face[3]
    1 <= axis <= D || throw(ArgumentError("open Hall axial heat link has an invalid axis"))
    return ntuple(d -> Int(d == axis), Val(D))
end

function _open_hall_heat_link_offset(
    face::Tuple{Int,Int,Int,Int,Int,_OpenHallQ},
    ::Val{D},
) where {D}
    _, _, major, minor, direction, _ = face
    valid = iszero(minor) ? iszero(direction) : major < minor <= D && direction in (-1, 1)
    1 <= major <= D && valid ||
        throw(ArgumentError("open Hall tensor heat link has an invalid offset"))
    return ntuple(d -> d == major ? 1 : d == minor ? direction : 0, Val(D))
end

function _open_hall_heat_links(faces, shape::NTuple{D,Int}) where {D}
    indices = CartesianIndices(shape)
    return map(faces) do face
        i, j = face[1], face[2]
        1 <= i <= length(indices) && 1 <= j <= length(indices) && i != j ||
            throw(ArgumentError("open Hall heat link has invalid grid endpoints"))
        offset = _open_hall_heat_link_offset(face, Val(D))
        origin, destination = indices[i], indices[j]
        all(d -> iszero(offset[d]) || shape[d] > 1, 1:D) ||
            throw(ArgumentError("open Hall heat link crosses a singleton axis"))
        expected = ntuple(Val(D)) do d
            neighbor = origin[d] + offset[d]
            d == 1 ? neighbor : mod1(neighbor, shape[d])
        end
        Tuple(destination) == expected ||
            throw(ArgumentError("open Hall heat link direction disagrees with its grid endpoints"))
        return (; origin, destination, offset)
    end
end

function _open_hall_heat_summary(ledger::_OpenHallPlanarHeatLedger, endpoints, shape)
    count = length(endpoints)
    length(ledger.forward) == count == length(ledger.backward) ||
        throw(DimensionMismatch("open Hall oriented heat receipt differs from its link table"))
    heating = zeros(_OpenHallQ, shape)
    cooling = zeros(_OpenHallQ, shape)
    transfer = Vector{_OpenHallQ}(undef, count)
    for (edge, (i, j)) in enumerate(endpoints)
        forward, backward = ledger.forward[edge], ledger.backward[edge]
        heating[i] += backward
        heating[j] += forward
        cooling[i] += forward
        cooling[j] += backward
        transfer[edge] = forward - backward
    end
    return (
        face_transfer = transfer,
        nodal_heating = heating,
        nodal_cooling = cooling,
        nodal_net_heat = map(-, heating, cooling),
    )
end

function _open_hall_planar_heat_summary(ledger::_OpenHallPlanarHeatLedger)
    count = length(ledger.forward)
    return _open_hall_heat_summary(ledger, zip(1:count, 2:(count+1)), (count + 1,))
end

"""
    open_hall_diagnostics(model, species=model.owners; donor_entropy=false)

Detached exact particle/source/work scalars and energy intervals. The enthalpy of
isothermal and polytropic electrons is an endpoint trapezoid estimate. Evolving electrons report
the accepted stage quadrature by face and exact represented internal energy.
Axial Ohmic induction reports the integrated Joule sink separately from
ideal current work and electromagnetic and inertia fluxes.
An active thermal face reports Robin or prescribed heat. Joint entropy
accounts for the Robin faces. Multidimensional donor conduction reports
oriented link endpoints and accumulates heat on the corresponding grid nodes.
With `donor_entropy=true`, replay the latest accepted donor stages and
report conductive and finite-bath entropy production under
`electron_pressure.donor_entropy`. A positive transfer into a cold node
has a divergent reciprocal-temperature limit. No temperature floor is applied.
The total residual includes coupling, spatial, time and reservoir contributions.
Stored-norm and declared geometry are separate.
Private transforms may change while direct B constraints are checked.
"""
function open_hall_diagnostics(
    st::OpenHallHybrid{D,T},
    species = st.owners;
    donor_entropy::Bool = false,
) where {D,T}
    _acquire_open_hall!(st)
    try
        totals = _open_hall_boundary(st, species)
        donor_entropy &&
            _open_hall_pressure_policy(st) === nothing &&
            throw(ArgumentError("donor_entropy requires planar or multidimensional donor pressure"))
        cache = st.work.electron_energy
        energy = _open_hall_opening_energy(st, st.fields, totals.kinetic, cache)[2]
        grid_charge = _open_hall_grid_charge(st, st.fields)
        physical_volume = prod(_exact_rational, st.op.L)
        physical_face = prod(_exact_rational, Base.tail(st.op.L))
        quadrature_face = prod(BigInt(st.op.n[d]) * _exact_rational(st.op.dx[d]) for d = 2:D)
        norm_volume = sum(_exact_rational, st.op.sbp.H) * quadrature_face
        result = (
            time = st.time[],
            step = st.step[],
            phase = :synchronous_integer,
            kinetic = totals.kinetic,
            magnetic = _open_hall_magnetic(
                st.fields.B,
                st.op,
                st.work.projection.exact_sums[1],
                st.work.projection.exact_sums[2],
            ),
            total_energy_interval = energy,
            certified_total = _open_hall_interval_value(T, energy),
            particle_totals = totals,
            represented_grid_charge = grid_charge,
            physical_particle_charge = totals.charge,
            grid_charge_defect = grid_charge - totals.charge,
            declared_volume = physical_volume,
            stored_norm_volume = norm_volume,
            declared_face_area = physical_face,
            quadrature_face_area = quadrature_face,
            volume_discrepancy = norm_volume - physical_volume,
            face_area_discrepancy = quadrature_face - physical_face,
            last_kick_defect = st.last_report === nothing ? zero(_OpenHallQ) :
                               st.last_report.kick_energy - st.last_report.kick_work,
            cumulative_kick_defect = st.cumulative.kick_energy - st.cumulative.kick_work,
            source = deepcopy(_open_hall_source_state(st)),
            last_report = deepcopy(st.last_report),
            log_bits = st.controls.log_bits,
            scope = :qualified_perpendicular_numerical_reservoir,
        )
        if st.work.hall.pressure_force === :enthalpy_gradient
            result = merge(result, (pressure_force = st._configuration.pressure_force,))
        end
        inertia = _open_hall_inertia(st)
        if inertia !== nothing && !iszero(inertia.coefficient)
            witness = _open_hall_inertia_witness(st)
            current_energy = _open_hall_current_energy(st, st.fields.B)
            work = if witness === nothing
                nothing
            else
                (
                    current_energy_change = current_energy - _open_hall_current_energy(
                        st,
                        witness.opening_magnetic,
                    ),
                    outward_boundary = witness.work.outward,
                    electromagnetic_poynting = st.last_report.field.outward_poynting -
                                               sum(witness.work.outward),
                    equation_residual = witness.work.equation_residual,
                )
            end
            electron_inertia = (
                policy = _OPEN_HALL_INERTIA_POLICY,
                coefficient = inertia.coefficient,
                current_energy = current_energy,
                last = work,
            )
            result = merge(
                result,
                (; electron_inertia, scope = :axial_current_inertia_numerical_reservoir),
            )
        end
        if inertia !== nothing && !iszero(inertia.resistivity)
            witness = _open_hall_inertia_witness(st)
            total = _open_hall_total_joule(witness)
            ion_total = _open_hall_total_ion_friction(witness)
            current_work = st.cumulative.field.current_work
            several = inertia.friction !== nothing
            last = if witness === nothing
                nothing
            else
                work = witness.work
                loss = work.joule + _open_hall_ion_friction(work)
                parts = (
                    joule_heat_outward = work.joule,
                    magnetic_joule_work = -loss,
                    ideal_current_work = st.last_report.field.current_work - loss,
                    equation_residual = work.equation_residual,
                )
                several ? merge(parts, (ion_friction_work = _open_hall_ion_friction(work),)) : parts
            end
            policy = inertia.projected ? _OPEN_HALL_MIXED_OHMIC_POLICY : _OPEN_HALL_OHMIC_POLICY
            ohmic = (
                policy = policy,
                resistivity = inertia.resistivity,
                diffusion_rate_bound = inertia.diffusion_bound,
                last = last,
                cumulative_joule_heat_outward = total,
                cumulative_ideal_current_work = current_work - total - ion_total,
            )
            several && (ohmic = merge(ohmic, (cumulative_ion_friction_work = ion_total,)))
            scope = inertia.projected ? :mixed_ohmic_reservoir : :axial_isothermal_ohmic_reservoir
            result = merge(result, (; ohmic, scope))
        end
        st.thermal === nothing && return result
        pressure = (
            internal_energy = _open_hall_electron_internal(st, st.fields.pe),
            inflow_pressure = st.thermal.faces,
            history = deepcopy(st.thermal.history[]),
        )
        if donor_entropy
            pressure = merge(pressure, (donor_entropy = _open_hall_donor_entropy(st),))
        end
        bath = _open_hall_electron_bath(st)
        bath_history = deepcopy(_open_hall_bath_history(bath))
        last_bath = _open_hall_bath_last(bath_history)
        cumulative_bath = _open_hall_bath_cumulative(bath_history)
        last_bath_defect = _open_hall_bath_storage_defect(last_bath)
        cumulative_bath_defect = _open_hall_bath_storage_defect(cumulative_bath)
        if bath !== nothing
            heat = (
                faces = bath.faces,
                history = bath_history,
                last_net_outward = _open_hall_bath_outward(last_bath),
                cumulative_net_outward = _open_hall_bath_outward(cumulative_bath),
                last_storage_defect = last_bath_defect,
                cumulative_storage_defect = cumulative_bath_defect,
            )
            if _open_hall_donor_bath(bath)
                policy = _open_hall_donor_bath_policy(_open_hall_pressure_policy(st))
                heat = merge(heat, (policy = policy,))
            elseif _open_hall_has_prescribed_heat(bath)
                heat = merge(heat, (joint_entropy_scope = :robin_faces,))
            end
            energies = _open_hall_finite_bath_energies(bath, cumulative_bath)
            if energies !== nothing
                reservoirs = ntuple(Val(2)) do side
                    stored = energies[side]
                    stored === nothing && return nothing
                    face = bath.faces[side]
                    Q = _exact_rational
                    capacity = Q(face.heat_capacity)
                    return (
                        temperature = stored / capacity,
                        energy = stored,
                        initial_energy = capacity * Q(face.temperature),
                        last_energy_change = _open_hall_bath_face_work(last_bath, side),
                    )
                end
                total = sum(r.energy for r in reservoirs if r !== nothing)
                heat = merge(
                    heat,
                    (finite_reservoirs = reservoirs, energy_with_plasma = first(energy) + total),
                )
            end
            pressure = merge(pressure, (bath = heat,))
        end
        thermostat = _open_hall_thermostat(st)
        last_thermostat_defect = cumulative_thermostat_defect = zero(_OpenHallQ)
        if thermostat !== nothing
            history = deepcopy(thermostat.history[])
            last_thermostat_defect = _open_hall_thermostat_defect(history.last)
            cumulative_thermostat_defect = _open_hall_thermostat_defect(history.cumulative)
            volume_source = (;
                rate = deepcopy(thermostat.rate),
                temperature = deepcopy(thermostat.temperature),
                history,
                last_net_work = _open_hall_thermostat_net(history.last),
                cumulative_net_work = _open_hall_thermostat_net(history.cumulative),
                last_storage_defect = last_thermostat_defect,
                cumulative_storage_defect = cumulative_thermostat_defect,
            )
            pressure = merge(pressure, (thermostat = volume_source,))
        end
        if _open_hall_multidim_donor(st) !== nothing
            witness = _open_hall_donor_witness(st)
            work = witness === nothing ? nothing : deepcopy(witness.pressure_work)
            pressure = merge(pressure, (donor_pressure_work = work,))
        end
        work = _open_hall_conduction(st)
        work === nothing && return merge(result, (electron_pressure = pressure,))
        receipt = deepcopy(work.history[])
        if work isa _OpenHallDonorConduction
            z = zero(_OpenHallQ)
            conduction = (
                policy = _open_hall_conductive_policy(work),
                coefficient = work.coefficient,
                outward_conductive_heat = (z, z),
                history = receipt,
            )
            if work isa _OpenHallPlanarConduction
                conduction = merge(
                    conduction,
                    (
                        last = _open_hall_planar_heat_summary(receipt.last),
                        cumulative = _open_hall_planar_heat_summary(receipt.cumulative),
                    ),
                )
            else
                shape = st.op.n
                links = _open_hall_heat_links(work.faces, shape)
                endpoints = ((link.origin, link.destination) for link in links)
                conduction = merge(
                    conduction,
                    (
                        links = links,
                        last = _open_hall_heat_summary(receipt.last, endpoints, shape),
                        cumulative = _open_hall_heat_summary(receipt.cumulative, endpoints, shape),
                    ),
                )
            end
            saturation = _open_hall_donor_saturation(work)
            saturation === nothing || (conduction = merge(conduction, (; saturation)))
            return merge(result, (electron_pressure = merge(pressure, (; conduction)),))
        end
        conduction = (
            coefficient = work.coefficient,
            outward_conductive_heat = (zero(_OpenHallQ), zero(_OpenHallQ)),
            history = receipt,
            last_entropy_roundoff = receipt.last.represented_entropy - receipt.last.ideal_entropy,
            cumulative_entropy_roundoff = receipt.cumulative.represented_entropy -
                                          receipt.cumulative.ideal_entropy,
            last_advective_spatial_defect = pressure.history.last.spatial_defect -
                                            receipt.last.energy_defect - last_bath_defect -
                                            last_thermostat_defect,
            cumulative_advective_spatial_defect = pressure.history.cumulative.spatial_defect -
                                                  receipt.cumulative.energy_defect -
                                                  cumulative_bath_defect -
                                                  cumulative_thermostat_defect,
        )
        return merge(result, (electron_pressure = merge(pressure, (conduction = conduction,)),))
    finally
        st.busy = false
    end
end
